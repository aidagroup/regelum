"""Twin Delayed DDPG (TD3) as a phased reactive system.

The algorithm follows the CleanRL implementation ``td3_continuous_action.py``
(networks, hyperparameters, update rules).  One tick is one environment step.

Steps (the sections of this file and of the documentation page):

1. Environment - ``Plant``, ``Task``, ``Episode``, ``EpisodeLog`` (shared)
2. Agent       - ``Actor``, ``TwinQ`` (shared networks) and ``Controller``
3. Training    - ``QLearner``, ``PolicyLearner``, ``PolicyTarget``, ``QTarget``
4. What we get - ``TrainingLog``, the greedy rollout and the saved run

Phase graph of a tick::

    act (init) -> step -> judge -> store -+-[warm]--> learn -+-[policy_due]--> improve --+
                                          |                  +-[else]--------------------+
                                          +-[else]---------------------------------------+--> log
    log -+-[Episode.done]--> reset -> rearm -> terminate
         +-[else]----------------------------> terminate

Every network has one owner node: ``QLearner`` owns the twin critic,
``PolicyLearner`` the actor, ``QTarget`` and ``PolicyTarget`` the target
copies.  The other nodes read these networks through declared inputs, so the
compiler derives the order ``BatchSampler -> QLearner`` and
``PolicyLearner -> PolicyTarget`` from the reads.
"""

from __future__ import annotations

import copy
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
from examples.rl.common.networks import TDActor as Actor
from examples.rl.common.networks import TDTwinQ as TwinQ
from examples.rl.common.networks import polyak_update
from examples.rl.common.replay import Batch, BatchSampler, ReplayBuffer
from examples.rl.common.training import train
from examples.rl.presets import resolve_run
from examples.utils import cli, console


@dataclass(frozen=True)
class TD3Config:
    """Hyperparameters, named as in CleanRL."""

    learning_rate: float = 3e-4
    """Learning rate of Adam used for actor and critic."""
    buffer_size: int = 1_000_000
    """Capacity of the replay buffer."""
    gamma: float = 0.99
    """Discount factor."""
    tau: float = 0.005
    """Polyak averaging coefficient of the target networks."""
    batch_size: int = 256
    """Minibatch size."""
    policy_noise: float = 0.2
    """Scale of the Gaussian noise added to the target action."""
    exploration_noise: float = 0.1
    """Scale of the Gaussian exploration noise."""
    learning_starts: int = 25_000
    """Number of warm-up transitions before updates start."""
    policy_frequency: int = 2
    """Critic updates per actor update."""
    noise_clip: float = 0.5
    """Clipping bound of the target-action noise."""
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
    """Behaviour policy: uniform actions during warm-up, then the actor plus Gaussian noise."""

    def __init__(
        self,
        benchmark: Benchmark,
        exploration_noise: float,
        *,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.low = benchmark.action_low
        self.high = benchmark.action_high
        self.noise_scale = exploration_noise * (self.high - self.low) / 2.0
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
            action = inputs.actor(observation.unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
        action = action + self.rng.normal(0.0, self.noise_scale)
        return self.State(action=np.clip(action, self.low, self.high))


# ---------------------------------------------------------------------------
# 3. Training
# ---------------------------------------------------------------------------
class QLearner(rg.Node):
    """Owns the twin critic and makes one clipped double-Q step per call."""

    def __init__(
        self,
        critic: TwinQ,
        benchmark: Benchmark,
        config: TD3Config,
        *,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.initial_critic = critic
        self.optimizer = torch.optim.Adam(critic.parameters(), lr=config.learning_rate)
        self.config = config
        self.low = torch.tensor(benchmark.action_low, dtype=torch.float32)
        self.high = torch.tensor(benchmark.action_high, dtype=torch.float32)

    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        target_actor: Actor = rg.src(lambda: PolicyTarget.State.actor)
        target_critic: TwinQ = rg.src(lambda: QTarget.State.critic)

    class State(rg.NodeState):
        critic: TwinQ = rg.var(init=lambda self: self.initial_critic)
        loss: float = rg.var(init=0.0)
        q_value: float = rg.var(init=0.0)
        updates: int = rg.var(init=0)
        policy_due: bool = rg.var(init=False)

    def update(self, inputs: Inputs, state: State) -> State:
        config, batch, critic = self.config, inputs.batch, state.critic
        with torch.no_grad():
            noise = torch.randn_like(batch.actions) * config.policy_noise
            noise = noise.clamp(-config.noise_clip, config.noise_clip)
            noise = noise * inputs.target_actor.action_scale
            next_actions = inputs.target_actor(batch.next_observations) + noise
            next_actions = torch.max(torch.min(next_actions, self.high), self.low)
            next_q = torch.min(
                inputs.target_critic.qf1(batch.next_observations, next_actions),
                inputs.target_critic.qf2(batch.next_observations, next_actions),
            )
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
    """Owns the actor and makes one deterministic policy-gradient step per call."""

    def __init__(self, actor: Actor, config: TD3Config, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.initial_actor = actor
        self.optimizer = torch.optim.Adam(actor.parameters(), lr=config.learning_rate)

    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        critic: TwinQ = rg.src(QLearner.State.critic)

    class State(rg.NodeState):
        actor: Actor = rg.var(init=lambda self: self.initial_actor)
        loss: float = rg.var(init=0.0)

    def update(self, inputs: Inputs, state: State) -> State:
        actor, observations = state.actor, inputs.batch.observations
        loss = -inputs.critic.qf1(observations, actor(observations)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return self.State(actor=actor, loss=loss.item())


class PolicyTarget(rg.Node):
    """Owns the target actor: a Polyak average of the actor."""

    def __init__(self, actor: Actor, tau: float, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.initial_actor = actor
        self.tau = tau

    class Inputs(rg.NodeInputs):
        source: Actor = rg.src(PolicyLearner.State.actor)

    class State(rg.NodeState):
        actor: Actor = rg.var(init=lambda self: self.initial_actor)

    def update(self, inputs: Inputs, state: State) -> State:
        polyak_update(state.actor, inputs.source, self.tau)
        return self.State(actor=state.actor)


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
        polyak_update(state.critic, inputs.source, self.tau)
        return self.State(critic=state.critic)


# ---------------------------------------------------------------------------
# 4. What we get
# ---------------------------------------------------------------------------
class TrainingLog(rg.Node):
    """Records the losses every ``every`` ticks."""

    Sample = tuple[int, float, float, float]

    def __init__(self, every: int, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.every = every

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        q_loss: float = rg.src(QLearner.State.loss)
        q_value: float = rg.src(QLearner.State.q_value)
        actor_loss: float = rg.src(PolicyLearner.State.loss)

    class State(rg.NodeState):
        samples: list[tuple[int, float, float, float]] = rg.var(init=list)

    def update(self, inputs: Inputs, state: State) -> State:
        if inputs.tick % self.every == 0:
            state.samples.append((inputs.tick, inputs.q_loss, inputs.q_value, inputs.actor_loss))
        return self.State(samples=state.samples)


def build_system(
    benchmark: Benchmark | str = "pendulum",
    *,
    seed: int = 1,
    config: TD3Config | None = None,
) -> rg.PhasedReactiveSystem:
    """Assemble the TD3 training system for a benchmark."""
    if isinstance(benchmark, str):
        benchmark = make_benchmark(benchmark)
    config = config or TD3Config()
    torch.manual_seed(seed)
    actor = Actor(benchmark)
    critic = TwinQ(benchmark)

    # 1. Environment
    plant = Plant(benchmark, seed=seed)
    task = Task(benchmark)
    episode = Episode(benchmark.max_episode_steps)
    episode_log = EpisodeLog()
    # 2. Agent
    controller = Controller(benchmark, config.exploration_noise, seed=seed + 1)
    # 3. Training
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

    rg.port(plant.Inputs.action).connect(controller.State.action)
    closing_transitions, boundary_phases = episode_boundary(plant, episode, episode_log)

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


@dataclass(frozen=True)
class Options:
    """TD3 on a CALF benchmark, as a Regelum system."""

    benchmark: str = "pendulum"
    """Benchmark name: pendulum, cartpole, two_tank, three_wheeled_robot, omnibot, lunar_lander or auv."""
    total_steps: int = 1_200
    """Number of environment steps (ticks); the default is a short smoke run."""
    seed: int = 1
    """Seed of the plant, PyTorch and the samplers."""
    config: Annotated[TD3Config, tyro.conf.OmitArgPrefixes] = field(
        default_factory=lambda: TD3Config(learning_starts=200)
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
    output_dir: Path = Path("outputs/rl_td3")
    """Directory of the smoke-run figure, structure graph and rollout GIF (git-ignored; the page assets come from examples.rl.report)."""
    log: Path | None = None
    """Write the episode records and the rollout to this JSON file."""


def main() -> None:
    argv = sys.argv[1:]
    options = cli.parse(Options)
    torch.set_num_threads(2)
    seed, total_steps, config = options.seed, options.total_steps, options.config
    if not (options.smoke or not argv):
        seed, total_steps, config = resolve_run("td3", options.benchmark, options, argv, config)

    system = build_system(options.benchmark, seed=seed, config=config)
    console.print_compile_summary(system)
    result = train(
        system,
        algorithm="TD3",
        benchmark=options.benchmark,
        seed=seed,
        total_steps=total_steps,
        report_every=options.report_every,
        evaluator=(
            make_checkpoint_evaluator(
                system, options.benchmark, "TD3", episodes=options.eval_episodes
            )
            if options.eval_every > 0
            else None
        ),
        eval_every=options.eval_every if options.eval_every > 0 else None,
        learning_starts=config.learning_starts,
    )
    result = replace(result, rollout=evaluate(system, options.benchmark, "TD3"))
    print()
    print(result.summary())
    if options.log is not None:
        result.save(options.log)
        print(f"episode records  -> {options.log}")
    written = figures.save_run(system, result, options.output_dir, page="rl_td3", algorithm="TD3")
    print("wrote            -> " + ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
