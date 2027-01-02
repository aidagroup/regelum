"""Soft Actor-Critic (SAC) as a phased reactive system.

The algorithm follows the CleanRL implementation ``sac_continuous_action.py``
(networks, hyperparameters, update rules, automatic entropy tuning).  One tick
is one environment step.

Steps (the sections of this file and of the documentation page):

1. Environment - ``Plant``, ``Task``, ``Episode``, ``EpisodeLog`` (shared)
2. Agent       - ``Actor``, ``TwinQ`` (shared networks) and ``Controller``
3. Training    - ``QLearner``, ``PolicyLearner``, ``TemperatureLearner``, ``QTarget``
4. What we get - ``TrainingLog``, the greedy rollout and the saved run

Phase graph of a tick (``policy_frequency = 2``)::

    act (init) -> step -> judge -> store -+-[warm]--> learn -+-[policy_due]--> improve_0 -> temper_0
                                          |                  |                 -> improve_1 -> temper_1 --+
                                          |                  +-[else]-------------------------------------+--> targets --+
                                          +-[else]-------------------------------------------------------------------+--> log
    log -+-[Episode.done]--> reset -> rearm -> terminate
         +-[else]----------------------------> terminate

Inside one phase the mutual read of the policy step and the temperature step
is a cycle, which the compiler rejects (condition C1).  The model therefore
alternates the two nodes in the phases ``improve_k`` and ``temper_k``, which is
the order of the two updates in CleanRL, and the delayed policy update with
its ``policy_frequency`` compensating steps becomes a chain of
``2 * policy_frequency`` phases.
"""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import torch.nn.functional as F
import tyro

import regelum as rg
from examples.rl.benchmarks import Benchmark, make_benchmark
from examples.rl.common import figures
from examples.rl.common.environment import Episode, EpisodeLog, Plant, Task, episode_boundary
from examples.rl.common.evaluation import evaluate, make_checkpoint_evaluator
from examples.rl.common.networks import SACActor as Actor
from examples.rl.common.networks import SACTwinQ as TwinQ
from examples.rl.common.replay import Batch, BatchSampler, ReplayBuffer
from examples.rl.common.training import train
from examples.rl.presets import resolve_run
from examples.utils import cli, console


@dataclass(frozen=True)
class SACConfig:
    """Hyperparameters, named as in CleanRL."""

    buffer_size: int = 1_000_000
    """Capacity of the replay buffer."""
    gamma: float = 0.99
    """Discount factor."""
    tau: float = 0.005
    """Polyak averaging coefficient of the target critics."""
    batch_size: int = 256
    """Minibatch size."""
    learning_starts: int = 5_000
    """Number of warm-up transitions before updates start."""
    policy_lr: float = 3e-4
    """Learning rate of Adam for the actor."""
    q_lr: float = 1e-3
    """Learning rate of Adam for the critics and the temperature."""
    policy_frequency: int = 2
    """Critic updates per actor update."""
    alpha: float = 0.2
    """Entropy coefficient used when autotune is false."""
    autotune: bool = False
    """Tune the entropy coefficient towards the target entropy (the paper uses a fixed alpha)."""
    log_prob_action_scale: bool = True
    """Include the action scale in the tanh log-probability correction (as the paper)."""
    log_every: int = 1_000
    """Ticks between training-log samples."""


# ---------------------------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------------------------
# Shared by every algorithm: Plant, Task, Episode and EpisodeLog in
# examples.rl.common.environment, and the episode boundary returned by
# episode_boundary(plant, episode, episode_log).


# ---------------------------------------------------------------------------
# 2. Agent
# ---------------------------------------------------------------------------
class Controller(rg.Node):
    """Behaviour policy: uniform actions during warm-up, then a sample of the actor."""

    def __init__(self, benchmark: Benchmark, *, seed: int = 0, name: str | None = None) -> None:
        super().__init__(name=name)
        self.low = benchmark.action_low
        self.high = benchmark.action_high
        self.rng = np.random.default_rng(seed)

    class Inputs(rg.NodeInputs):
        observation: np.ndarray = rg.src(Plant.State.observation)
        actor: Actor = rg.src(lambda: PolicyLearner.State.actor)
        warm: bool = rg.src(ReplayBuffer.State.warm)

    class State(rg.NodeState):
        action: np.ndarray

    def update(self, inputs: Inputs) -> State:
        if not inputs.warm:
            return self.State(action=self.rng.uniform(self.low, self.high))
        with torch.no_grad():
            observation = torch.as_tensor(inputs.observation, dtype=torch.float32)
            action, _ = inputs.actor.sample(observation.unsqueeze(0))
        return self.State(action=action.squeeze(0).numpy().astype(np.float64))


# ---------------------------------------------------------------------------
# 3. Training
# ---------------------------------------------------------------------------
class QLearner(rg.Node):
    """Owns the twin critic and makes one soft Bellman step per call."""

    def __init__(self, critic: TwinQ, config: SACConfig, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.initial_critic = critic
        self.optimizer = torch.optim.Adam(critic.parameters(), lr=config.q_lr)
        self.config = config

    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        actor: Actor = rg.src(lambda: PolicyLearner.State.actor)
        target_critic: TwinQ = rg.src(lambda: QTarget.State.critic)
        alpha: float = rg.src(lambda: TemperatureLearner.State.alpha)

    class State(rg.NodeState):
        critic: TwinQ = rg.var(init=lambda self: self.initial_critic)
        loss: float = rg.var(init=0.0)
        q_value: float = rg.var(init=0.0)
        updates: int = rg.var(init=0)
        policy_due: bool = rg.var(init=False)

    def update(self, inputs: Inputs, state: State) -> State:
        config, batch, critic = self.config, inputs.batch, state.critic
        with torch.no_grad():
            next_actions, next_log_prob = inputs.actor.sample(batch.next_observations)
            next_q = inputs.target_critic.minimum(batch.next_observations, next_actions)
            next_q = next_q - inputs.alpha * next_log_prob
            target = batch.rewards + (1.0 - batch.terminations) * config.gamma * next_q
        q1 = critic.qf1(batch.observations, batch.actions)
        q2 = critic.qf2(batch.observations, batch.actions)
        loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        updates = state.updates + 1
        return self.State(
            critic=critic,
            loss=loss.item(),
            q_value=q1.mean().item(),
            updates=updates,
            policy_due=updates % config.policy_frequency == 0,
        )


class PolicyLearner(rg.Node):
    """Owns the actor and makes one entropy-regularised policy step per call."""

    def __init__(self, actor: Actor, config: SACConfig, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.initial_actor = actor
        self.optimizer = torch.optim.Adam(actor.parameters(), lr=config.policy_lr)

    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        critic: TwinQ = rg.src(QLearner.State.critic)
        alpha: float = rg.src(lambda: TemperatureLearner.State.alpha)

    class State(rg.NodeState):
        actor: Actor = rg.var(init=lambda self: self.initial_actor)
        loss: float = rg.var(init=0.0)

    def update(self, inputs: Inputs, state: State) -> State:
        actor, observations = state.actor, inputs.batch.observations
        actions, log_prob = actor.sample(observations)
        loss = (inputs.alpha * log_prob - inputs.critic.minimum(observations, actions)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return self.State(actor=actor, loss=loss.item())


class TemperatureLearner(rg.Node):
    """Owns the entropy coefficient ``alpha`` and tunes it toward the target entropy."""

    def __init__(self, benchmark: Benchmark, config: SACConfig, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.autotune = config.autotune
        self.target_entropy = -float(benchmark.action_dim)
        self.initial_alpha = 1.0 if config.autotune else config.alpha
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.optimizer = torch.optim.Adam([self.log_alpha], lr=config.q_lr)

    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        actor: Actor = rg.src(PolicyLearner.State.actor)

    class State(rg.NodeState):
        alpha: float = rg.var(init=lambda self: self.initial_alpha)
        loss: float = rg.var(init=0.0)

    def update(self, inputs: Inputs, state: State) -> State:
        if not self.autotune:
            return self.State(alpha=state.alpha, loss=0.0)
        with torch.no_grad():
            _, log_prob = inputs.actor.sample(inputs.batch.observations)
        loss = (-self.log_alpha.exp() * (log_prob + self.target_entropy)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return self.State(alpha=self.log_alpha.exp().item(), loss=loss.item())


class QTarget(rg.Node):
    """Owns the target critics: a Polyak average of the twin critic."""

    def __init__(self, critic: TwinQ, tau: float, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.initial_critic = critic
        self.tau = tau

    class Inputs(rg.NodeInputs):
        source: TwinQ = rg.src(QLearner.State.critic)

    class State(rg.NodeState):
        critic: TwinQ = rg.var(init=lambda self: self.initial_critic)

    def update(self, inputs: Inputs, state: State) -> State:
        with torch.no_grad():
            pairs = zip(state.critic.parameters(), inputs.source.parameters(), strict=True)
            for target_param, param in pairs:
                target_param.mul_(1.0 - self.tau).add_(param, alpha=self.tau)
        return self.State(critic=state.critic)


# ---------------------------------------------------------------------------
# 4. What we get
# ---------------------------------------------------------------------------
class TrainingLog(rg.Node):
    """Records the losses and the entropy coefficient every ``every`` ticks."""

    def __init__(self, every: int, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.every = every

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        q_loss: float = rg.src(QLearner.State.loss)
        q_value: float = rg.src(QLearner.State.q_value)
        actor_loss: float = rg.src(PolicyLearner.State.loss)
        alpha: float = rg.src(TemperatureLearner.State.alpha)

    class State(rg.NodeState):
        samples: list[tuple[int, float, float, float, float]] = rg.var(init=list)

    def update(self, inputs: Inputs, state: State) -> State:
        if inputs.tick % self.every == 0:
            state.samples.append(
                (inputs.tick, inputs.q_loss, inputs.q_value, inputs.actor_loss, inputs.alpha)
            )
        return self.State(samples=state.samples)


def build_system(
    benchmark: Benchmark | str = "pendulum",
    *,
    seed: int = 1,
    config: SACConfig | None = None,
) -> rg.PhasedReactiveSystem:
    """Assemble the SAC training system for a benchmark."""
    if isinstance(benchmark, str):
        benchmark = make_benchmark(benchmark)
    config = config or SACConfig()
    torch.manual_seed(seed)
    actor = Actor(benchmark)
    actor.log_prob_action_scale = config.log_prob_action_scale
    critic = TwinQ(benchmark)

    # 1. Environment
    plant = Plant(benchmark, seed=seed)
    task = Task(benchmark)
    episode = Episode(benchmark.max_episode_steps)
    episode_log = EpisodeLog()
    # 2. Agent
    controller = Controller(benchmark, seed=seed + 1)
    # 3. Training
    buffer = ReplayBuffer(
        config.buffer_size,
        benchmark.observation_dim,
        benchmark.action_dim,
        config.learning_starts,
    )
    sampler = BatchSampler(config.batch_size, convert=torch.from_numpy, seed=seed + 2)
    q_learner = QLearner(critic, config)
    q_target = QTarget(copy.deepcopy(critic), config.tau)
    policy_learner = PolicyLearner(actor, config)
    temperature = TemperatureLearner(benchmark, config)
    # 4. What we get
    training_log = TrainingLog(config.log_every)

    rg.port(plant.Inputs.action).connect(controller.State.action)
    closing_transitions, boundary_phases = episode_boundary(plant, episode, episode_log)

    policy_phases: list[rg.Phase] = []
    for k in range(config.policy_frequency):
        last = k == config.policy_frequency - 1
        policy_phases += [
            rg.Phase(
                f"improve_{k}", nodes=(policy_learner,), transitions=(rg.Goto(f"temper_{k}"),)
            ),
            rg.Phase(
                f"temper_{k}",
                nodes=(temperature,),
                transitions=(rg.Goto("targets" if last else f"improve_{k + 1}"),),
            ),
        ]

    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase("act", nodes=(controller,), transitions=(rg.Goto("step"),), is_initial=True),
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
                    rg.If(rg.V(q_learner.State.policy_due), "improve_0", name="policy-due"),
                    rg.Else("targets", name="critic-only"),
                ),
            ),
            *policy_phases,
            rg.Phase("targets", nodes=(q_target,), transitions=(rg.Goto("log"),)),
            rg.Phase("log", nodes=(training_log,), transitions=closing_transitions),
            *boundary_phases,
        ],
        history_limit=0,
    )


@dataclass(frozen=True)
class Options:
    """SAC on a CALF benchmark, as a Regelum system."""

    benchmark: str = "pendulum"
    """Benchmark name: pendulum, cartpole, two_tank, three_wheeled_robot, omnibot, lunar_lander or auv."""
    total_steps: int = 1_200
    """Number of environment steps (ticks); the default is a short smoke run."""
    seed: int = 1
    """Seed of the plant, PyTorch and the samplers."""
    config: Annotated[SACConfig, tyro.conf.OmitArgPrefixes] = field(
        default_factory=lambda: SACConfig(learning_starts=200)
    )
    """Hyperparameters, named as in CleanRL; the default learning_starts is shortened for the smoke run."""
    smoke: bool = False
    """Force the short smoke run even when other flags are present."""
    eval_every: int = 50000
    """Ticks between frozen-learner goal-reaching checks (0 disables them)."""
    eval_episodes: int = 50
    """Number of fixed initial states of each checkpoint evaluation."""
    report_every: int = 10_000
    """Print the running return every this many ticks."""
    output_dir: Path = Path("outputs/rl_sac")
    """Directory of the smoke-run figure, structure graph and rollout GIF (git-ignored; the page assets come from examples.rl.report)."""
    log: Path | None = None
    """Write the episode records and the rollout to this JSON file."""


def main() -> None:
    argv = sys.argv[1:]
    options = cli.parse(Options)
    torch.set_num_threads(int(os.environ.get("REGELUM_NUM_THREADS", "2")))
    seed, total_steps, config = options.seed, options.total_steps, options.config
    if not (options.smoke or not argv):
        seed, total_steps, config = resolve_run("sac", options.benchmark, options, argv, config)

    system = build_system(options.benchmark, seed=seed, config=config)
    console.print_compile_summary(system)
    result = train(
        system,
        algorithm="SAC",
        benchmark=options.benchmark,
        seed=seed,
        total_steps=total_steps,
        report_every=options.report_every,
        evaluator=(
            make_checkpoint_evaluator(
                system, options.benchmark, "SAC", episodes=options.eval_episodes
            )
            if options.eval_every > 0
            else None
        ),
        eval_every=options.eval_every if options.eval_every > 0 else None,
        learning_starts=config.learning_starts,
    )
    result = replace(result, rollout=evaluate(system, options.benchmark, "SAC"))
    print()
    print(result.summary())
    if options.log is not None:
        result.save(options.log)
        print(f"episode records  -> {options.log}")
    written = figures.save_run(system, result, options.output_dir, page="rl_sac", algorithm="SAC")
    print("wrote            -> " + ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
