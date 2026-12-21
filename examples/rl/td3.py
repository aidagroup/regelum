"""Twin Delayed DDPG (TD3) as a phased reactive system.

The algorithm follows the CleanRL implementation ``td3_continuous_action.py``
(networks, hyperparameters, update rules).  One tick is one environment step.

Phase graph of a tick::

    act (init) -> step -> judge -> store -+-[warm]--> learn -+-[policy_due]--> improve --+
                                          |                  +-[else]--------------------+
                                          +-[else]---------------------------------------+--> log
    log -+-[Episode.done]--> reset -> rearm -> terminate
         +-[else]----------------------------> terminate

==========  ============================================  ===================================
Phase       Nodes                                         What happens
==========  ============================================  ===================================
``act``     ``Controller``                                behaviour policy picks the action
``step``    ``Plant``                                     one control period of the plant
``judge``   ``Task``, ``Episode``                         reward, terminal flags, return
``store``   ``ReplayBuffer``                              transition goes to the buffer
``learn``   ``BatchSampler``, ``QLearner``                critic step on a minibatch
``improve`` ``PolicyLearner``, ``PolicyTarget``,          delayed actor step and Polyak
            ``QTarget``                                   averaging of the target networks
``log``     ``TrainingLog``                               losses for the learning record
``reset``   ``Plant``, ``EpisodeLog``                     new initial state, episode record
``rearm``   ``Episode``                                   counters of the next episode
==========  ============================================  ===================================

Every network has one owner node: ``QLearner`` owns the twin critic,
``PolicyLearner`` the actor, ``QTarget`` and ``PolicyTarget`` the target
copies.  The other nodes read these networks through declared inputs, so the
compiler derives the order ``BatchSampler -> QLearner`` and
``PolicyLearner -> PolicyTarget`` from the reads.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import regelum as rg
from examples.rl.benchmarks import Benchmark, make_benchmark
from examples.rl.environment import Episode, EpisodeLog, Plant, Task, episode_boundary
from examples.rl.replay import Batch, BatchSampler, ReplayBuffer
from examples.rl.training import describe, finish, train, training_arguments


@dataclass(frozen=True)
class TD3Config:
    """Hyperparameters, named as in CleanRL."""

    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    policy_noise: float = 0.2
    exploration_noise: float = 0.1
    learning_starts: int = 25_000
    policy_frequency: int = 2
    noise_clip: float = 0.5
    log_every: int = 1_000


class Actor(nn.Module):
    """Deterministic policy ``o -> a`` with a tanh output scaled to the action bounds."""

    def __init__(self, benchmark: Benchmark) -> None:
        super().__init__()
        self.fc1 = nn.Linear(benchmark.observation_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mu = nn.Linear(256, benchmark.action_dim)
        low, high = benchmark.action_low, benchmark.action_high
        self.action_scale: torch.Tensor
        self.action_bias: torch.Tensor
        self.register_buffer("action_scale", torch.tensor((high - low) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias", torch.tensor((high + low) / 2.0, dtype=torch.float32))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(observation))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc_mu(x)) * self.action_scale + self.action_bias


class QNetwork(nn.Module):
    """Action-value function ``(o, a) -> Q``."""

    def __init__(self, benchmark: Benchmark) -> None:
        super().__init__()
        self.fc1 = nn.Linear(benchmark.observation_dim + benchmark.action_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(torch.cat([observation, action], dim=1)))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class TwinQ(nn.Module):
    """The two critics of TD3."""

    def __init__(self, benchmark: Benchmark) -> None:
        super().__init__()
        self.qf1 = QNetwork(benchmark)
        self.qf2 = QNetwork(benchmark)


def polyak_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """``target <- tau * source + (1 - tau) * target``."""
    with torch.no_grad():
        for target_param, param in zip(target.parameters(), source.parameters(), strict=True):
            target_param.mul_(1.0 - tau).add_(param, alpha=tau)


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

    plant = Plant(benchmark, seed=seed)
    task = Task(benchmark)
    episode = Episode(benchmark.max_episode_steps)
    episode_log = EpisodeLog()
    controller = Controller(benchmark, config.exploration_noise, seed=seed + 1)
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


def graph_style(system: rg.PhasedReactiveSystem) -> dict[str, Any]:
    """Colours of the guarded branches for :func:`examples.utils.figstyle.phase_graph`."""
    from examples.utils import figstyle

    del system
    series = figstyle.theme().series
    return {
        "colors": {
            "learn": series[7],
            "improve": series[1],
            "reset": series[2],
            "rearm": series[2],
        }
    }


def main() -> None:
    parser = training_arguments(
        "TD3 on a CALF benchmark, as a Regelum system.", total_steps=100_000
    )
    parser.add_argument("--learning-starts", type=int, default=TD3Config.learning_starts)
    args = parser.parse_args()
    torch.set_num_threads(2)

    config = TD3Config(learning_starts=args.learning_starts)
    system = build_system(args.benchmark, seed=args.seed, config=config)
    print(describe(system))
    result = train(
        system,
        algorithm="TD3",
        benchmark=args.benchmark,
        seed=args.seed,
        total_steps=args.total_steps,
        report_every=args.report_every,
        learning_starts=config.learning_starts,
    )
    finish(result, args, system, graph=graph_style(system))


if __name__ == "__main__":
    main()
