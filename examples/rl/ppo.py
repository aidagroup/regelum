"""Proximal Policy Optimization (PPO) as a phased reactive system.

The algorithm follows the CleanRL implementation ``ppo_continuous_action.py``
(networks, hyperparameters, generalized advantage estimation, clipped
objectives, learning-rate annealing) with one environment.  The observation
and reward normalisation that CleanRL takes from Gymnasium wrappers are the
nodes ``ObservationNormalizer`` and ``RewardNormalizer``.  One tick is one
environment step.

Steps (the sections of this file and of the documentation page):

1. Environment - ``Plant``, ``Task``, ``Episode``, ``EpisodeLog`` (shared) and the normalizers
2. Agent       - ``Agent`` (shared network) and ``Controller``
3. Training    - ``Rollout``, ``Advantage``, ``PPOLearner``
4. What we get - ``TrainingLog``, the greedy rollout and the saved run

Phase graph of a tick (``update_epochs = K``)::

    observe (init) -+-[Rollout.full]--> advantage -> epoch_0 -> ... -> epoch_{K-1} --+
                    +-[else]---------------------------------------------------------+--> act
    act -> step -> judge -> collect -> log -+-[Episode.done]--> reset -> rearm -> terminate
                                            +-[else]----------------------------> terminate

The policy update is on-policy and happens once per rollout: the tick that
follows a full rollout takes the branch ``advantage -> epoch_0 -> ...`` before
it acts.  The ``K`` optimisation epochs are a loop with a fixed bound, written
as a chain of ``K`` phases that all hold the same ``PPOLearner`` node, so the
phase graph is acyclic and the tick provably terminates.  Each epoch phase has
an early exit to ``act`` that is taken when the approximate KL divergence
exceeds ``target_kl``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import tyro
from torch import nn

import regelum as rg
from examples.rl.benchmarks import Benchmark, make_benchmark
from examples.rl.common import figures
from examples.rl.common.environment import Episode, EpisodeLog, Plant, Task, episode_boundary
from examples.rl.common.evaluation import evaluate, make_checkpoint_evaluator
from examples.rl.common.networks import PPOAgent as Agent
from examples.rl.common.replay import RolloutStorage
from examples.rl.common.training import RunningMeanStd, train
from examples.rl.presets import resolve_run
from examples.utils import cli, console


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters, named as in CleanRL."""

    total_timesteps: Annotated[int, tyro.conf.Suppress] = 1_000_000
    """Total environment steps; set from Options.total_steps."""
    learning_rate: float = 3e-4
    """Learning rate of Adam used for actor and critic."""
    num_steps: int = 2048
    """Steps collected per rollout."""
    anneal_lr: bool = True
    """Decay the learning rate linearly to zero over the run."""
    gamma: float = 0.99
    """Discount factor."""
    gae_lambda: float = 0.95
    """Lambda of generalized advantage estimation."""
    num_minibatches: int = 32
    """Minibatches per optimization epoch."""
    update_epochs: int = 10
    """Optimization epochs per rollout."""
    norm_adv: bool = True
    """Normalize advantages per minibatch."""
    clip_coef: float = 0.2
    """Clipping range of the probability ratio."""
    clip_vloss: bool = True
    """Clip the value loss."""
    ent_coef: float = 0.0
    """Entropy-bonus coefficient."""
    vf_coef: float = 0.5
    """Value-loss coefficient."""
    max_grad_norm: float = 0.5
    """Gradient-norm clipping bound."""
    target_kl: float | None = None
    """Optional approximate-KL threshold for early exit."""
    normalize_observation: bool = True
    """Whether to normalise observations with running statistics."""
    normalize_reward: bool = True
    """Whether to normalise rewards by the running return standard deviation."""
    standardize_reward: bool = False
    """Subtract the running mean of the raw reward before dividing by the return std."""
    hidden_size: int = 64
    """Width of the hidden layers of the actor and the critic."""
    log_std_init: float = 0.0
    """Initial value of the state-independent policy log-standard-deviation."""
    squash_actions: bool = False
    """Whether to map the Gaussian sample through tanh (with the log-probability correction)."""
    activation: str = "tanh"
    """Activation of the hidden layers: tanh, relu or silu."""
    bootstrap_on_truncation: bool = False
    """Bootstrap the value through the time limit instead of treating truncation as terminal."""

    @property
    def num_iterations(self) -> int:
        return max(self.total_timesteps // self.num_steps, 1)


# ---------------------------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------------------------
class ObservationNormalizer(rg.Node):
    """Normalises the plant observation with running statistics and clips it to ``[-10, 10]``."""

    def __init__(
        self, observation_dim: int, *, enabled: bool = True, name: str | None = None
    ) -> None:
        super().__init__(name=name)
        self.observation_dim = observation_dim
        self.enabled = enabled

    class Inputs(rg.NodeInputs):
        raw: np.ndarray = rg.src(Plant.State.observation)

    class State(rg.NodeState):
        statistics: RunningMeanStd = rg.var(
            init=lambda self: RunningMeanStd((self.observation_dim,))
        )
        observation: np.ndarray = rg.var(init=lambda self: np.zeros(self.observation_dim))

    def update(self, inputs: Inputs, state: State) -> State:
        if not self.enabled:
            return self.State(
                statistics=state.statistics,
                observation=np.clip(np.asarray(inputs.raw, dtype=np.float64), -10.0, 10.0),
            )
        statistics = state.statistics
        statistics.update(inputs.raw)
        normalized = (inputs.raw - statistics.mean) / np.sqrt(statistics.var + 1e-8)
        return self.State(statistics=statistics, observation=np.clip(normalized, -10.0, 10.0))


class RewardNormalizer(rg.Node):
    """Scales the reward by the running standard deviation of the discounted return."""

    class Inputs(rg.NodeInputs):
        raw: float = rg.src(Task.State.reward)
        done: bool = rg.src(Episode.State.done)

    class State(rg.NodeState):
        statistics: RunningMeanStd = rg.var(init=RunningMeanStd)
        reward_statistics: RunningMeanStd = rg.var(init=RunningMeanStd)
        discounted_return: float = rg.var(init=0.0)
        reward: float = rg.var(init=0.0)

    def __init__(
        self,
        gamma: float,
        *,
        enabled: bool = True,
        standardize: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.gamma = gamma
        self.enabled = enabled
        self.standardize = standardize

    def update(self, inputs: Inputs, state: State) -> State:
        if not self.enabled:
            return self.State(
                statistics=state.statistics,
                reward_statistics=state.reward_statistics,
                discounted_return=0.0 if inputs.done else state.discounted_return,
                reward=float(inputs.raw),
            )
        statistics = state.statistics
        discounted_return = state.discounted_return * self.gamma + inputs.raw
        statistics.update(discounted_return)
        reward_statistics = state.reward_statistics
        if self.standardize:
            reward_statistics.update(inputs.raw)
            value = (inputs.raw - float(reward_statistics.mean)) / float(
                np.sqrt(reward_statistics.var + 1e-8)
            )
        else:
            value = inputs.raw / float(np.sqrt(statistics.var + 1e-8))
        return self.State(
            statistics=statistics,
            reward_statistics=reward_statistics,
            discounted_return=0.0 if inputs.done else discounted_return,
            reward=float(np.clip(value, -10.0, 10.0)),
        )


# ---------------------------------------------------------------------------
# 2. Agent
# ---------------------------------------------------------------------------
class Controller(rg.Node):
    """Samples the action of the current policy and maps it to the action bounds.

    The policy works in the normalised action range ``[-1, 1]``; ``raw_action``
    is its sample, ``action`` is the physical command sent to the plant.
    """

    def __init__(self, benchmark: Benchmark, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.scale = (benchmark.action_high - benchmark.action_low) / 2.0
        self.bias = (benchmark.action_high + benchmark.action_low) / 2.0

    class Inputs(rg.NodeInputs):
        observation: np.ndarray = rg.src(ObservationNormalizer.State.observation)
        agent: Agent = rg.src(lambda: PPOLearner.State.agent)

    class State(rg.NodeState):
        raw_action: np.ndarray
        action: np.ndarray
        log_prob: float
        value: float

    def update(self, inputs: Inputs) -> State:
        with torch.no_grad():
            observation = torch.as_tensor(inputs.observation, dtype=torch.float32).unsqueeze(0)
            action, log_prob, _, value = inputs.agent.get_action_and_value(observation)
        raw_action = action.squeeze(0).numpy().astype(np.float64)
        if getattr(inputs.agent, "squash_actions", False):
            mapped = np.tanh(raw_action)
        else:
            mapped = np.clip(raw_action, -1.0, 1.0)
        return self.State(
            raw_action=raw_action,
            action=self.bias + self.scale * mapped,
            log_prob=log_prob.item(),
            value=value.item(),
        )


# ---------------------------------------------------------------------------
# 3. Training
# ---------------------------------------------------------------------------
class Rollout(rg.Node):
    """Collects the transitions of the current policy and raises ``full`` after ``num_steps``."""

    def __init__(
        self,
        num_steps: int,
        observation_dim: int,
        action_dim: int,
        *,
        bootstrap_on_truncation: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.num_steps = num_steps
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.bootstrap_on_truncation = bootstrap_on_truncation

    class Inputs(rg.NodeInputs):
        observation: np.ndarray = rg.src(ObservationNormalizer.State.observation)
        action: np.ndarray = rg.src(Controller.State.raw_action)
        log_prob: float = rg.src(Controller.State.log_prob)
        value: float = rg.src(Controller.State.value)
        reward: float = rg.src(RewardNormalizer.State.reward)
        done: bool = rg.src(Episode.State.done)
        truncated: bool = rg.src(Episode.State.truncated)

    class State(rg.NodeState):
        storage: RolloutStorage = rg.var(
            init=lambda self: RolloutStorage(self.num_steps, self.observation_dim, self.action_dim)
        )
        position: int = rg.var(init=0)
        full: bool = rg.var(init=False)
        iteration: int = rg.var(init=0)

    def update(self, inputs: Inputs, state: State) -> State:
        storage = state.storage
        i = 0 if state.full else state.position
        storage.observations[i] = inputs.observation
        storage.actions[i] = inputs.action
        storage.log_probs[i] = inputs.log_prob
        storage.values[i] = inputs.value
        storage.rewards[i] = inputs.reward
        ended = inputs.done and not (self.bootstrap_on_truncation and inputs.truncated)
        storage.ends[i] = float(ended)
        full = i + 1 == self.num_steps
        return self.State(
            storage=storage, position=i + 1, full=full, iteration=state.iteration + int(full)
        )


class Advantage(rg.Node):
    """Generalized advantage estimation over the full rollout."""

    def __init__(self, gamma: float, gae_lambda: float, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.gamma = gamma
        self.gae_lambda = gae_lambda

    class Inputs(rg.NodeInputs):
        storage: RolloutStorage = rg.src(Rollout.State.storage)
        observation: np.ndarray = rg.src(ObservationNormalizer.State.observation)
        agent: Agent = rg.src(lambda: PPOLearner.State.agent)

    class State(rg.NodeState):
        advantages: np.ndarray
        returns: np.ndarray

    def update(self, inputs: Inputs) -> State:
        storage = inputs.storage
        with torch.no_grad():
            observation = torch.as_tensor(inputs.observation, dtype=torch.float32).unsqueeze(0)
            next_value = inputs.agent.get_value(observation).item()
        advantages = np.zeros_like(storage.rewards)
        last = 0.0
        for t in reversed(range(len(advantages))):
            non_terminal = 1.0 - storage.ends[t]
            delta = storage.rewards[t] + self.gamma * next_value * non_terminal - storage.values[t]
            last = delta + self.gamma * self.gae_lambda * non_terminal * last
            advantages[t] = last
            next_value = storage.values[t]
        return self.State(advantages=advantages, returns=advantages + storage.values)


class PPOLearner(rg.Node):
    """Owns the agent and makes one optimisation epoch over the rollout per call."""

    def __init__(
        self, agent: Agent, config: PPOConfig, *, seed: int = 0, name: str | None = None
    ) -> None:
        super().__init__(name=name)
        self.initial_agent = agent
        self.optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate, eps=1e-5)
        self.config = config
        self.rng = np.random.default_rng(seed)

    class Inputs(rg.NodeInputs):
        storage: RolloutStorage = rg.src(Rollout.State.storage)
        iteration: int = rg.src(Rollout.State.iteration)
        advantages: np.ndarray = rg.src(Advantage.State.advantages)
        returns: np.ndarray = rg.src(Advantage.State.returns)

    class State(rg.NodeState):
        agent: Agent = rg.var(init=lambda self: self.initial_agent)
        stop: bool = rg.var(init=False)
        policy_loss: float = rg.var(init=0.0)
        value_loss: float = rg.var(init=0.0)
        entropy: float = rg.var(init=0.0)
        approx_kl: float = rg.var(init=0.0)

    def update(self, inputs: Inputs, state: State) -> State:
        config, agent, storage = self.config, state.agent, inputs.storage
        if config.anneal_lr:
            fraction = max(1.0 - (inputs.iteration - 1.0) / config.num_iterations, 0.0)
            self.optimizer.param_groups[0]["lr"] = fraction * config.learning_rate

        observations = torch.from_numpy(storage.observations)
        actions = torch.from_numpy(storage.actions)
        old_log_probs = torch.from_numpy(storage.log_probs)
        old_values = torch.from_numpy(storage.values)
        advantages = torch.from_numpy(inputs.advantages)
        returns = torch.from_numpy(inputs.returns)

        batch_size = observations.shape[0]
        minibatch_size = batch_size // config.num_minibatches
        indices = self.rng.permutation(batch_size)
        policy_loss = value_loss = entropy_loss = torch.zeros(())
        approx_kl = 0.0
        for start in range(0, batch_size, minibatch_size):
            mb = indices[start : start + minibatch_size]
            _, new_log_prob, entropy, new_value = agent.get_action_and_value(
                observations[mb], actions[mb]
            )
            log_ratio = new_log_prob - old_log_probs[mb]
            ratio = log_ratio.exp()
            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()

            mb_advantages = advantages[mb]
            if config.norm_adv:
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                    mb_advantages.std() + 1e-8
                )
            clipped_ratio = torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
            policy_loss = torch.max(-mb_advantages * ratio, -mb_advantages * clipped_ratio).mean()

            new_value = new_value.view(-1)
            if config.clip_vloss:
                clipped_value = old_values[mb] + torch.clamp(
                    new_value - old_values[mb], -config.clip_coef, config.clip_coef
                )
                value_loss = (
                    0.5
                    * torch.max(
                        (new_value - returns[mb]) ** 2, (clipped_value - returns[mb]) ** 2
                    ).mean()
                )
            else:
                value_loss = 0.5 * ((new_value - returns[mb]) ** 2).mean()

            entropy_loss = entropy.mean()
            loss = policy_loss - config.ent_coef * entropy_loss + config.vf_coef * value_loss
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            self.optimizer.step()

        return self.State(
            agent=agent,
            stop=config.target_kl is not None and approx_kl > config.target_kl,
            policy_loss=policy_loss.item(),
            value_loss=value_loss.item(),
            entropy=entropy_loss.item(),
            approx_kl=approx_kl,
        )


# ---------------------------------------------------------------------------
# 4. What we get
# ---------------------------------------------------------------------------
class TrainingLog(rg.Node):
    """Records the statistics of the last policy update once per rollout."""

    def __init__(self, every: int, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.every = every

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        policy_loss: float = rg.src(PPOLearner.State.policy_loss)
        value_loss: float = rg.src(PPOLearner.State.value_loss)
        entropy: float = rg.src(PPOLearner.State.entropy)
        approx_kl: float = rg.src(PPOLearner.State.approx_kl)

    class State(rg.NodeState):
        samples: list[tuple[int, float, float, float, float]] = rg.var(init=list)

    def update(self, inputs: Inputs, state: State) -> State:
        if inputs.tick % self.every == 0:
            state.samples.append(
                (
                    inputs.tick,
                    inputs.policy_loss,
                    inputs.value_loss,
                    inputs.entropy,
                    inputs.approx_kl,
                )
            )
        return self.State(samples=state.samples)


def build_system(
    benchmark: Benchmark | str = "pendulum",
    *,
    seed: int = 1,
    config: PPOConfig | None = None,
) -> rg.PhasedReactiveSystem:
    """Assemble the PPO training system for a benchmark."""
    if isinstance(benchmark, str):
        benchmark = make_benchmark(benchmark)
    config = config or PPOConfig()
    torch.manual_seed(seed)
    agent = Agent(
        benchmark,
        hidden_size=config.hidden_size,
        log_std_init=config.log_std_init,
        squash_actions=config.squash_actions,
        activation=config.activation,
    )

    # 1. Environment
    plant = Plant(benchmark, seed=seed)
    task = Task(benchmark)
    episode = Episode(benchmark.max_episode_steps)
    episode_log = EpisodeLog()
    observation_normalizer = ObservationNormalizer(
        benchmark.observation_dim, enabled=config.normalize_observation
    )
    reward_normalizer = RewardNormalizer(
        config.gamma,
        enabled=config.normalize_reward,
        standardize=config.standardize_reward,
    )
    # 2. Agent
    controller = Controller(benchmark)
    # 3. Training
    rollout = Rollout(
        config.num_steps,
        benchmark.observation_dim,
        benchmark.action_dim,
        bootstrap_on_truncation=config.bootstrap_on_truncation,
    )
    advantage = Advantage(config.gamma, config.gae_lambda)
    learner = PPOLearner(agent, config, seed=seed + 1)
    # 4. What we get
    training_log = TrainingLog(config.num_steps)

    rg.port(plant.Inputs.action).connect(controller.State.action)
    closing_transitions, boundary_phases = episode_boundary(plant, episode, episode_log)

    epoch_phases: list[rg.Phase] = []
    for k in range(config.update_epochs):
        if k == config.update_epochs - 1:
            transitions: tuple[rg.Transition, ...] = (rg.Goto("act"),)
        else:
            transitions = (
                rg.If(rg.V(learner.State.stop), "act", name="kl-limit"),
                rg.Else(f"epoch_{k + 1}", name="next-epoch"),
            )
        epoch_phases.append(rg.Phase(f"epoch_{k}", nodes=(learner,), transitions=transitions))

    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "observe",
                nodes=(observation_normalizer,),
                transitions=(
                    rg.If(rg.V(rollout.State.full), "advantage", name="rollout-full"),
                    rg.Else("act", name="collecting"),
                ),
                is_initial=True,
            ),
            rg.Phase("advantage", nodes=(advantage,), transitions=(rg.Goto("epoch_0"),)),
            *epoch_phases,
            rg.Phase("act", nodes=(controller,), transitions=(rg.Goto("step"),)),
            rg.Phase("step", nodes=(plant,), transitions=(rg.Goto("judge"),)),
            rg.Phase(
                "judge",
                nodes=(task, episode, reward_normalizer),
                transitions=(rg.Goto("collect"),),
            ),
            rg.Phase("collect", nodes=(rollout,), transitions=(rg.Goto("log"),)),
            rg.Phase("log", nodes=(training_log,), transitions=closing_transitions),
            *boundary_phases,
        ],
        history_limit=0,
    )


@dataclass(frozen=True)
class Options:
    """PPO on a CALF benchmark, as a Regelum system."""

    benchmark: str = "pendulum"
    """Benchmark name: pendulum, cartpole, two_tank, three_wheeled_robot, omnibot, lunar_lander or auv."""
    total_steps: int = 4_096
    """Number of environment steps (ticks); the default is a short smoke run with one update."""
    seed: int = 1
    """Seed of the plant, PyTorch, the policy and the minibatch sampler."""
    config: Annotated[PPOConfig, tyro.conf.OmitArgPrefixes] = field(default_factory=PPOConfig)
    """Hyperparameters, named as in CleanRL; total_timesteps is taken from --total-steps."""
    smoke: bool = False
    """Force the short smoke run even when other flags are present."""
    eval_every: int = 250000
    """Ticks between frozen-learner goal-reaching checks (0 disables them)."""
    eval_episodes: int = 50
    """Number of fixed initial states of each checkpoint evaluation."""
    report_every: int = 10_000
    """Print the running return every this many ticks."""
    output_dir: Path = Path("outputs/rl_ppo")
    """Directory of the smoke-run figure, structure graph and rollout GIF (git-ignored; the page assets come from examples.rl.report)."""
    log: Path | None = None
    """Write the episode records and the rollout to this JSON file."""


def main() -> None:
    argv = sys.argv[1:]
    options = cli.parse(Options)
    torch.set_num_threads(2)
    seed, total_steps, config = options.seed, options.total_steps, options.config
    if not (options.smoke or not argv):
        seed, total_steps, config = resolve_run("ppo", options.benchmark, options, argv, config)
    config = replace(config, total_timesteps=total_steps)
    system = build_system(options.benchmark, seed=seed, config=config)
    console.print_compile_summary(system)
    result = train(
        system,
        algorithm="PPO",
        benchmark=options.benchmark,
        seed=seed,
        total_steps=total_steps,
        report_every=options.report_every,
        evaluator=(
            make_checkpoint_evaluator(
                system, options.benchmark, "PPO", episodes=options.eval_episodes
            )
            if options.eval_every > 0
            else None
        ),
        eval_every=options.eval_every if options.eval_every > 0 else None,
    )
    result = replace(result, rollout=evaluate(system, options.benchmark, "PPO"))
    print()
    print(result.summary())
    if options.log is not None:
        result.save(options.log)
        print(f"episode records  -> {options.log}")
    written = figures.save_run(system, result, options.output_dir, page="rl_ppo", algorithm="PPO")
    print("wrote            -> " + ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
