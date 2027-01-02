"""CALF (Critic Monotone Envelope) on top of TD3, as a phased reactive system.

The learner is the TD3 system of ``td3.py`` (the same critic, actor, target
networks and delayed updates; see that module for the derivation and the
CleanRL reference).  On top of it, three nodes implement the decision rule of
the Critic Monotone Envelope paper (Algorithm 1 of aidagroup/calf-envelope,
``code/calf_envelope/agents/calf_td3_ar.py``, ``kappa.py`` and
``presets.py``):

* ``NominalPolicy`` computes the nominal (fallback) action ``pi_0(x)``, the
  CALF goal distance ``d(x)`` and the indicator of the fallback set ``S_0``
  (ported in ``examples/rl/nominal.py``);
* ``CriticCertificate`` scores the learned candidate with the target critics and
  keeps the record ``Q_dagger``, the critic test and the fallback set;
* ``Gate`` draws the relaxation and sets the Boolean ``use_learned``;
* ``Actuator`` applies the learned candidate or the nominal action, and the
  choice between them is a guarded transition between the phases ``learned``
  and ``nominal`` (``rg.If(gate.State.use_learned)`` / ``rg.Else``).

The tree of one tick::

    propose (init) -> certify -> gate -+-[use_learned]--> learned -+--> step -> judge -> store
                                       +-[else]---------> nominal -+
    store -+-[warm]--> learn -+-[policy_due]--> improve --+
          |                   +-[else]-------------------+
          +-[else]---------------------------------------+--> log
    log -+-[Episode.done]--> reset -> rearm -> terminate
         +-[else]----------------------------> terminate

At every step the candidate is the TD3 behaviour action (uniform before
warm-up, then actor plus Gaussian exploration noise).  The certificate uses
the record at the episode start
``Q_dagger_0 = Q_bar - clip(Q_bar - q(S_0, pi_0(S_0)), kappa_low(d_0), kappa_up(d_0))``,
the critic test ``Q_dagger + nu < q <= Q_bar - kappa_low(d)``, the fallback set
``S_0^kappa = S_0 U {s : kappa_low(d(s)) > kappa_up(d_0)}`` and the relaxation
probability ``relax * lambda``.  The replay buffer stores the applied
transition, so the learner is unchanged.  The share of steps on which the
nominal policy acted is stored in the log (``nominal_share``).

The fixed task constants are in ``examples/rl/presets.py``; they are the
per-task constants of the paper.  The evaluation option ``rollout =
"envelope"`` applies the same decision rule with the frozen trained critic to
the deterministic trained actor (the paper's post-hoc envelope evaluation); the
main result is the training run itself.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import tyro

import regelum as rg
from examples.rl import nominal
from examples.rl.benchmarks import Benchmark, make_benchmark
from examples.rl.common import figures
from examples.rl.common.environment import Episode, EpisodeLog, Plant, Task, episode_boundary
from examples.rl.common.evaluation import Rollout, evaluate, make_checkpoint_evaluator
from examples.rl.common.networks import TDActor as Actor
from examples.rl.common.networks import TDTwinQ as TwinQ
from examples.rl.common.replay import BatchSampler, ReplayBuffer
from examples.rl.common.training import train
from examples.rl.presets import flag_supplied, preset_config, resolve_run
from examples.rl.td3 import (
    Controller,
    PolicyLearner,
    PolicyTarget,
    QLearner,
    QTarget,
    TD3Config,
    TrainingLog,
)
from examples.utils import cli, console


@dataclass(frozen=True)
class CALFConfig(TD3Config):
    """TD3 hyperparameters plus the constants of the CALF decision rule."""

    nu: float = 0.0
    """Margin ``nu`` of the critic test (reward units)."""
    kappa_low: tuple[float, float] = (0.0, 2.0)
    """Coefficient and exponent of ``kappa_low(d) = k d^p``."""
    kappa_up: tuple[float, float] = (0.0, 0.5)
    """Coefficient and exponent of ``kappa_up(d) = k d^p``."""
    q_upper: float = 0.0
    """Ceiling ``Q_bar`` of the score."""
    horizon: int = 1000
    """Reference horizon ``T_ref`` of the relaxation schedule."""
    relaxation_fraction: float = 0.35
    """Average share of relaxed (non-certified) steps over ``T_ref``."""
    p_relax: float = 1.0
    """Initial relaxation probability at every episode start."""


def relaxation_factor(horizon: int, fraction: float, p_relax: float = 1.0) -> float:
    """Solve ``(1/T) sum_{t<T} p_relax * lambda^t = fraction`` for ``lambda``."""
    low, high = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        if mid >= 1.0:
            value = p_relax
        else:
            value = p_relax * (1.0 - mid**horizon) / (1.0 - mid) / horizon
        if value < fraction:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


class NominalPolicy(rg.Node):
    """Nominal (fallback) action, goal distance and fallback-set indicator."""

    def __init__(self, benchmark: Benchmark, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.benchmark = benchmark

    class Inputs(rg.NodeInputs):
        state: np.ndarray = rg.src(Plant.State.state)
        observation: np.ndarray = rg.src(Plant.State.observation)

    class State(rg.NodeState):
        action: np.ndarray
        goal_distance: float
        fallback: bool

    def update(self, inputs: Inputs) -> State:
        action = nominal.nominal_action(self.benchmark, inputs.state, inputs.observation)
        distance = nominal.goal_distance(self.benchmark, inputs.state, inputs.observation)
        fallback = nominal.in_fallback_region(self.benchmark, inputs.state, inputs.observation)
        return self.State(action=action, goal_distance=distance, fallback=fallback)


class CriticCertificate(rg.Node):
    """Critic certificate: score, record ``Q_dagger``, critic test and fallback set."""

    def __init__(
        self, benchmark: Benchmark, config: CALFConfig, *, name: str | None = None
    ) -> None:
        super().__init__(name=name)
        self.benchmark = benchmark
        self.nu = float(config.nu)
        self.k_low, self.p_low = (float(value) for value in config.kappa_low)
        self.k_up, self.p_up = (float(value) for value in config.kappa_up)
        self.q_bar = float(config.q_upper)

    class Inputs(rg.NodeInputs):
        observation: np.ndarray = rg.src(Plant.State.observation)
        proposed: np.ndarray = rg.src(Controller.State.action)
        target_critic: TwinQ = rg.src(lambda: QTarget.State.critic)
        nominal_action: np.ndarray = rg.src(NominalPolicy.State.action)
        goal_distance: float = rg.src(NominalPolicy.State.goal_distance)
        fallback: bool = rg.src(NominalPolicy.State.fallback)
        episode_step: int = rg.src(Episode.State.step)

    class State(rg.NodeState):
        certified: bool = rg.var(init=False)
        in_s0: bool = rg.var(init=False)
        best_q: float = rg.var(init=lambda self: -math.inf)
        s0_distance: float = rg.var(init=0.0)

    def _score(self, critic: TwinQ, observation: np.ndarray, action: np.ndarray) -> float:
        with torch.no_grad():
            obs = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            act = torch.as_tensor(action, dtype=torch.float32).unsqueeze(0)
            return float(torch.min(critic.qf1(obs, act), critic.qf2(obs, act)).item())

    def _bounds(self, distance: float) -> tuple[float, float]:
        d = max(float(distance), 0.0)
        return self.k_low * d**self.p_low, self.k_up * d**self.p_up

    def update(self, inputs: Inputs, state: State) -> State:
        s0 = state.s0_distance
        best_q = state.best_q
        if inputs.episode_step == 0:
            s0 = float(inputs.goal_distance)
            q0 = self._score(inputs.target_critic, inputs.observation, inputs.nominal_action)
            low0, high0 = self._bounds(s0)
            best_q = self.q_bar - min(max(self.q_bar - q0, low0), high0)

        q = self._score(inputs.target_critic, inputs.observation, inputs.proposed)
        distance = float(inputs.goal_distance)
        low, _ = self._bounds(distance)
        _, high_s0 = self._bounds(s0)
        outside_reach = low > high_s0
        in_s0 = bool(inputs.fallback) or outside_reach
        improved = q > best_q + self.nu
        plausible = (self.q_bar - q) >= low
        certified = improved and plausible and not in_s0
        if certified:
            best_q = q
        return self.State(
            certified=bool(certified),
            in_s0=bool(in_s0),
            best_q=best_q,
            s0_distance=s0,
        )


class Gate(rg.Node):
    """Gate: relaxation draw, the Boolean ``use_learned`` and the nominal-step counter."""

    def __init__(self, config: CALFConfig, *, seed: int = 0, name: str | None = None) -> None:
        super().__init__(name=name)
        self.p_relax = float(config.p_relax)
        self.lam = relaxation_factor(
            int(config.horizon), float(config.relaxation_fraction), self.p_relax
        )
        self.rng = np.random.default_rng(seed)

    class Inputs(rg.NodeInputs):
        certified: bool = rg.src(CriticCertificate.State.certified)
        in_s0: bool = rg.src(CriticCertificate.State.in_s0)
        episode_step: int = rg.src(Episode.State.step)

    class State(rg.NodeState):
        use_learned: bool = rg.var(init=False)
        relax: float = rg.var(init=1.0)
        steps: int = rg.var(init=0)
        nominal_steps: int = rg.var(init=0)

    def update(self, inputs: Inputs, state: State) -> State:
        relax = self.p_relax if inputs.episode_step == 0 else state.relax
        accepted = (inputs.certified or (self.rng.uniform() < relax)) and not inputs.in_s0
        return self.State(
            use_learned=bool(accepted),
            relax=relax * self.lam,
            steps=state.steps + 1,
            nominal_steps=state.nominal_steps + int(not accepted),
        )


class Actuator(rg.Node):
    """Applies the learned candidate or the nominal action selected by the gate phase."""

    class Inputs(rg.NodeInputs):
        learned: np.ndarray = rg.src(Controller.State.action)
        nominal: np.ndarray = rg.src(NominalPolicy.State.action)
        use_learned: bool = rg.src(Gate.State.use_learned)

    class State(rg.NodeState):
        action: np.ndarray

    def update(self, inputs: Inputs) -> State:
        action = inputs.learned if inputs.use_learned else inputs.nominal
        return self.State(action=np.asarray(action, dtype=np.float64))


def build_system(
    benchmark: Benchmark | str = "pendulum",
    *,
    seed: int = 1,
    config: CALFConfig | None = None,
) -> rg.PhasedReactiveSystem:
    """Assemble the CALF-TD3 training system for a benchmark."""
    if isinstance(benchmark, str):
        benchmark = make_benchmark(benchmark)
    if config is None:
        config = preset_config("calf", benchmark.name, CALFConfig())
    torch.manual_seed(seed)
    actor = Actor(benchmark)
    critic = TwinQ(benchmark)

    # 1. Environment
    plant = Plant(benchmark, seed=seed)
    task = Task(benchmark)
    episode = Episode(benchmark.max_episode_steps)
    episode_log = EpisodeLog()
    # 2. Agent: behaviour policy, nominal policy, certificate and actuator
    controller = Controller(benchmark, config.exploration_noise, seed=seed + 1)
    nominal_policy = NominalPolicy(benchmark)
    certificate = CriticCertificate(benchmark, config)
    gate = Gate(config, seed=seed + 3)
    actuator = Actuator()
    # 3. Training: the TD3 learner is unchanged
    buffer = ReplayBuffer(
        config.buffer_size,
        benchmark.observation_dim,
        benchmark.action_dim,
        config.learning_starts,
    )
    sampler = BatchSampler(config.batch_size, convert=torch.from_numpy, seed=seed + 2)
    q_learner = QLearner(critic, benchmark, config)
    q_target = QTarget(copy.deepcopy(critic), config.tau)
    policy_learner = PolicyLearner(actor, config)
    policy_target = PolicyTarget(copy.deepcopy(actor), config.tau)
    # 4. What we get
    training_log = TrainingLog(config.log_every)

    rg.port(plant.Inputs.action).connect(actuator.State.action)
    closing_transitions, boundary_phases = episode_boundary(plant, episode, episode_log)

    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "propose",
                nodes=(controller, nominal_policy),
                transitions=(rg.Goto("certify"),),
                is_initial=True,
            ),
            rg.Phase("certify", nodes=(certificate,), transitions=(rg.Goto("gate"),)),
            rg.Phase(
                "gate",
                nodes=(gate,),
                transitions=(
                    rg.If(
                        rg.V(gate.State.use_learned),
                        "learned",
                        name="use-learned",
                    ),
                    rg.Else("nominal", name="use-nominal"),
                ),
            ),
            rg.Phase("learned", nodes=(actuator,), transitions=(rg.Goto("step"),)),
            rg.Phase("nominal", nodes=(actuator,), transitions=(rg.Goto("step"),)),
            rg.Phase("step", nodes=(plant,), transitions=(rg.Goto("judge"),)),
            rg.Phase("judge", nodes=(task, episode), transitions=(rg.Goto("store"),)),
            rg.Phase(
                "store",
                nodes=(buffer,),
                transitions=(
                    rg.If(rg.V(buffer.State.warm), "learn", name="buffer-warm"),
                    rg.Else("log", name="warm-up"),
                ),
            ),
            rg.Phase(
                "learn",
                nodes=(sampler, q_learner),
                transitions=(
                    rg.If(rg.V(q_learner.State.policy_due), "improve", name="policy-due"),
                    rg.Else("log", name="critic-only"),
                ),
            ),
            rg.Phase(
                "improve",
                nodes=(policy_learner, policy_target, q_target),
                transitions=(rg.Goto("log"),),
            ),
            rg.Phase("log", nodes=(training_log,), transitions=closing_transitions),
            *boundary_phases,
        ],
        history_limit=0,
    )


def evaluate_envelope(
    system: rg.PhasedReactiveSystem,
    benchmark: Benchmark | str,
    *,
    seed: int = 0,
) -> tuple[Rollout, float]:
    """Roll the trained actor under the frozen-critic CALF envelope on a fresh episode."""
    resolved = make_benchmark(benchmark) if isinstance(benchmark, str) else benchmark
    actor = system.read(PolicyLearner.State.actor)
    critic = system.read(QTarget.State.critic)
    certificate = None
    gate = None
    for phase in system.phases:
        for node in phase.nodes:
            if type(node).__name__ == "CriticCertificate":
                certificate = node
            if type(node).__name__ == "Gate":
                gate = node
    if certificate is None or gate is None:
        raise RuntimeError("CALF system has no CriticCertificate and Gate nodes")
    k_low, p_low = certificate.k_low, certificate.p_low
    k_up, p_up = certificate.k_up, certificate.p_up
    q_bar, nu = certificate.q_bar, certificate.nu
    lam, p_relax = gate.lam, gate.p_relax
    rng = np.random.default_rng(seed)
    s0 = 0.0
    best_q = -math.inf
    relax = p_relax
    nominal_steps = 0
    total_steps = 0

    def bounds(distance: float) -> tuple[float, float]:
        d = max(float(distance), 0.0)
        return k_low * d**p_low, k_up * d**p_up

    def score(observation: np.ndarray, action: np.ndarray) -> float:
        with torch.no_grad():
            obs = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            act = torch.as_tensor(action, dtype=torch.float32).unsqueeze(0)
            return float(torch.min(critic.qf1(obs, act), critic.qf2(obs, act)).item())

    def act(observation: np.ndarray, episode_step: int, state: np.ndarray) -> np.ndarray:
        nonlocal s0, best_q, relax, nominal_steps, total_steps
        with torch.no_grad():
            tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            candidate = actor(tensor).squeeze(0).numpy().astype(np.float64)
        candidate = resolved.clip_action(candidate)
        distance = nominal.goal_distance(resolved, state, observation)
        fallback = nominal.in_fallback_region(resolved, state, observation)
        nominal_action = nominal.nominal_action(resolved, state, observation)
        if episode_step == 0:
            s0 = distance
            relax = p_relax
            lo, hi = bounds(distance)
            q0 = score(observation, nominal_action)
            best_q = q_bar - min(max(q_bar - q0, lo), hi)
        q = score(observation, candidate)
        low, _ = bounds(distance)
        _, high_s0 = bounds(s0)
        in_s0 = fallback or low > high_s0
        improved = q > best_q + nu
        plausible = (q_bar - q) >= low
        certified = improved and plausible and not in_s0
        accepted = (certified or (rng.uniform() < relax)) and not in_s0
        if certified:
            best_q = q
        relax *= lam
        total_steps += 1
        if not accepted:
            nominal_steps += 1
        return candidate if accepted else nominal_action

    state_rng = np.random.default_rng(seed)
    x = resolved.sample_initial_state(state_rng)
    states: list[list[float]] = []
    total_return = 0.0
    length = 0
    success = False
    for step in range(resolved.max_episode_steps):
        states.append(x.tolist())
        observation = resolved.observe(x)
        action = resolved.clip_action(act(observation, step, x))
        x_next = resolved.integrate(x, action)
        reward, terminated, success = resolved.reward(x, action, x_next)
        total_return += float(reward)
        length = step + 1
        x = x_next
        if terminated:
            states.append(x.tolist())
            break
    else:
        states.append(x.tolist())
    rollout = Rollout(
        seed=seed,
        states=states,
        length=length,
        total_return=total_return,
        success=bool(success),
    )
    return rollout, (nominal_steps / total_steps if total_steps else 0.0)


def evaluate_envelope_episodes(
    system: rg.PhasedReactiveSystem,
    benchmark: Benchmark,
    *,
    episodes: int = 50,
    horizon: int | None = None,
    seed: int = 2026,
    states: list[np.ndarray] | None = None,
) -> tuple[float, float]:
    """Mean return and goal-reaching rate of CALF with frozen critic on long episodes."""
    actor = system.read(PolicyLearner.State.actor)
    critic = system.read(QTarget.State.critic)
    certificate = None
    gate = None
    for phase in system.phases:
        for node in phase.nodes:
            if type(node).__name__ == "CriticCertificate":
                certificate = node
            if type(node).__name__ == "Gate":
                gate = node
    if certificate is None or gate is None:
        raise RuntimeError("CALF system has no CriticCertificate and Gate nodes")
    k_low, p_low = certificate.k_low, certificate.p_low
    k_up, p_up = certificate.k_up, certificate.p_up
    q_bar, nu = certificate.q_bar, certificate.nu
    lam, p_relax = gate.lam, gate.p_relax
    steps = horizon or 10 * benchmark.max_episode_steps
    if states is None:
        rng_states = np.random.default_rng(seed)
        states = [benchmark.sample_initial_state(rng_states) for _ in range(episodes)]

    def bounds(distance: float) -> tuple[float, float]:
        d = max(float(distance), 0.0)
        return k_low * d**p_low, k_up * d**p_up

    def score(observation: np.ndarray, action: np.ndarray) -> float:
        with torch.no_grad():
            obs = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            act = torch.as_tensor(action, dtype=torch.float32).unsqueeze(0)
            return float(torch.min(critic.qf1(obs, act), critic.qf2(obs, act)).item())

    returns: list[float] = []
    successes: list[float] = []
    for index, state0 in enumerate(states):
        rng = np.random.default_rng(seed + index)
        state = np.asarray(state0, dtype=np.float64).copy()
        observation = benchmark.observe(state)
        distance = nominal.goal_distance(benchmark, state, observation)
        s0 = distance
        relax = p_relax
        best_q = -math.inf
        lo, hi = bounds(distance)
        q0 = score(observation, nominal.nominal_action(benchmark, state, observation))
        best_q = q_bar - min(max(q_bar - q0, lo), hi)
        total = 0.0
        success = False
        for _ in range(steps):
            observation = benchmark.observe(state)
            with torch.no_grad():
                tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                candidate = actor(tensor).squeeze(0).numpy().astype(np.float64)
            candidate = benchmark.clip_action(candidate)
            distance = nominal.goal_distance(benchmark, state, observation)
            fallback = nominal.in_fallback_region(benchmark, state, observation)
            nominal_action = nominal.nominal_action(benchmark, state, observation)
            q = score(observation, candidate)
            low, _ = bounds(distance)
            _, high_s0 = bounds(s0)
            in_s0 = fallback or low > high_s0
            improved = q > best_q + nu
            plausible = (q_bar - q) >= low
            certified = improved and plausible and not in_s0
            accepted = (certified or (rng.uniform() < relax)) and not in_s0
            if certified:
                best_q = q
            relax *= lam
            action = benchmark.clip_action(candidate if accepted else nominal_action)
            next_state = benchmark.integrate(state, action)
            reward, terminated, success = benchmark.reward(state, action, next_state)
            total += float(reward)
            state = next_state
            if terminated:
                break
        returns.append(total)
        successes.append(float(success))
    return float(np.mean(returns)), float(np.mean(successes))


@dataclass(frozen=True)
class Options:
    """CALF-TD3 on a CALF benchmark, as a Regelum system."""

    benchmark: str = "pendulum"
    """Benchmark name: pendulum, cartpole, two_tank, three_wheeled_robot, omnibot, lunar_lander or auv."""
    total_steps: int = 1_200
    """Number of environment steps (ticks); the default is a short smoke run."""
    seed: int = 1
    """Seed of the plant, PyTorch, the samplers and the relaxation draws."""
    config: Annotated[CALFConfig, tyro.conf.OmitArgPrefixes] = field(
        default_factory=lambda: CALFConfig(learning_starts=200)
    )
    """Hyperparameters; the default is the smoke run, --benchmark selects the CALF preset."""
    rollout: str = "envelope"
    """Greedy rollout in the log: "envelope" applies the frozen-critic CALF gate, "policy" the bare actor."""
    smoke: bool = False
    """Force the short smoke run even when other flags are present."""
    eval_every: int = 50000
    """Ticks between frozen-learner goal-reaching checks (0 disables them)."""
    eval_episodes: int = 50
    """Number of fixed initial states of each checkpoint evaluation."""
    report_every: int = 10_000
    """Print the running return every this many ticks."""
    output_dir: Path = Path("outputs/rl_calf")
    """Directory of the smoke-run figure, structure graph and rollout GIF (git-ignored; the page assets come from examples.rl.report)."""
    log: Path | None = None
    """Write the episode records and the rollout to this JSON file."""


def main() -> None:
    import sys

    argv = sys.argv[1:]
    options = cli.parse(Options)
    use_smoke = options.smoke or not argv
    benchmark_name = options.benchmark
    config = options.config
    seed = options.seed
    total_steps = options.total_steps
    if not use_smoke:
        seed, total_steps, config = resolve_run("calf", benchmark_name, options, argv, config)
    else:
        updates = {
            item.name: getattr(options.config, item.name)
            for item in fields(CALFConfig)
            if flag_supplied(argv, item.name)
        }
        config = replace(
            preset_config("calf", benchmark_name, CALFConfig()),
            learning_starts=200,
            **updates,
        )
    torch.set_num_threads(2)

    system = build_system(benchmark_name, seed=seed, config=config)
    console.print_compile_summary(system)
    result = train(
        system,
        algorithm="CALF",
        benchmark=benchmark_name,
        seed=seed,
        total_steps=total_steps,
        report_every=options.report_every,
        evaluator=(
            make_checkpoint_evaluator(
                system, options.benchmark, "CALF", episodes=options.eval_episodes
            )
            if options.eval_every > 0
            else None
        ),
        eval_every=options.eval_every if options.eval_every > 0 else None,
        learning_starts=config.learning_starts,
    )
    gate = None
    for phase in system.phases:
        for node in phase.nodes:
            if type(node).__name__ == "Gate":
                gate = node
                break
        if gate is not None:
            break
    nominal_share = None
    if gate is not None:
        steps = system.read(Gate.State.steps)
        nominal_steps = system.read(Gate.State.nominal_steps)
        nominal_share = nominal_steps / steps if steps else 0.0
    if options.rollout == "envelope":
        rollout, _ = evaluate_envelope(system, benchmark_name)
    elif options.rollout == "policy":
        rollout = evaluate(system, benchmark_name, "CALF")
    else:
        raise ValueError(f"unknown rollout mode {options.rollout!r}")
    result = replace(result, rollout=rollout, nominal_share=nominal_share)
    print()
    print(result.summary())
    if options.log is not None:
        result.save(options.log)
        print(f"episode records  -> {options.log}")
    written = figures.save_run(system, result, options.output_dir, page="rl_calf", algorithm="CALF")
    print("wrote            -> " + ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
