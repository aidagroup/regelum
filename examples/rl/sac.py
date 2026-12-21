"""Soft Actor-Critic (SAC) as a phased reactive system.

The algorithm follows the CleanRL implementation ``sac_continuous_action.py``
(networks, hyperparameters, update rules, automatic entropy tuning).  One tick
is one environment step.

Phase graph of a tick (``policy_frequency = 2``)::

    act (init) -> step -> judge -> store -+-[warm]--> learn -+-[policy_due]--> improve_0 -> temper_0
                                          |                  |                 -> improve_1 -> temper_1 --+
                                          |                  +-[else]-------------------------------------+--> targets --+
                                          +-[else]-------------------------------------------------------------------+--> log
    log -+-[Episode.done]--> reset -> rearm -> terminate
         +-[else]----------------------------> terminate

=============  ==============================  ==========================================
Phase          Nodes                           What happens
=============  ==============================  ==========================================
``act``        ``Controller``                  stochastic policy samples the action
``step``       ``Plant``                       one control period of the plant
``judge``      ``Task``, ``Episode``           reward, terminal flags, return
``store``      ``ReplayBuffer``                transition goes to the buffer
``learn``      ``BatchSampler``, ``QLearner``  soft Bellman step of the twin critic
``improve_k``  ``PolicyLearner``               policy step against the current critic
``temper_k``   ``TemperatureLearner``          entropy-coefficient step
``targets``    ``QTarget``                     Polyak averaging of the target critics
``log``        ``TrainingLog``                 losses for the learning record
``reset``      ``Plant``, ``EpisodeLog``       new initial state, episode record
``rearm``      ``Episode``                     counters of the next episode
=============  ==============================  ==========================================

The policy step reads the entropy coefficient and the temperature step reads
the updated policy.  Inside one phase this mutual read is a cycle, which the
compiler rejects (condition C1).  The model therefore alternates the two nodes
in the phases ``improve_k`` and ``temper_k``, which is the order of the two
updates in CleanRL, and the delayed policy update with its ``policy_frequency``
compensating steps becomes a chain of ``2 * policy_frequency`` phases.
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

LOG_STD_MAX = 2.0
LOG_STD_MIN = -5.0


@dataclass(frozen=True)
class SACConfig:
    """Hyperparameters, named as in CleanRL."""

    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    learning_starts: int = 5_000
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    policy_frequency: int = 2
    alpha: float = 0.2
    autotune: bool = True
    log_every: int = 1_000


class Actor(nn.Module):
    """Gaussian policy with a tanh squashing to the action bounds."""

    def __init__(self, benchmark: Benchmark) -> None:
        super().__init__()
        self.fc1 = nn.Linear(benchmark.observation_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mean = nn.Linear(256, benchmark.action_dim)
        self.fc_logstd = nn.Linear(256, benchmark.action_dim)
        low, high = benchmark.action_low, benchmark.action_high
        self.action_scale: torch.Tensor
        self.action_bias: torch.Tensor
        self.register_buffer("action_scale", torch.tensor((high - low) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias", torch.tensor((high + low) / 2.0, dtype=torch.float32))

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.fc1(observation))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = torch.tanh(self.fc_logstd(x))
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1.0)
        return mean, log_std

    def sample(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterised action and its log-probability.

        The log-probability is the density of the squashed sample in the unit box
        ``[-1, 1]``, so the entropy target ``-dim(A)`` has the same meaning for every
        actuator range (the action normalisation of Stable-Baselines3).
        """
        mean, log_std = self(observation)
        normal = torch.distributions.Normal(mean, log_std.exp())
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t) - torch.log(1.0 - y_t.pow(2) + 1e-6)
        return action, log_prob.sum(1, keepdim=True)


class SoftQNetwork(nn.Module):
    """Soft action-value function ``(o, a) -> Q``."""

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
    """The two critics of SAC."""

    def __init__(self, benchmark: Benchmark) -> None:
        super().__init__()
        self.qf1 = SoftQNetwork(benchmark)
        self.qf2 = SoftQNetwork(benchmark)

    def minimum(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.min(self.qf1(observation, action), self.qf2(observation, action))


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
    critic = TwinQ(benchmark)

    plant = Plant(benchmark, seed=seed)
    task = Task(benchmark)
    episode = Episode(benchmark.max_episode_steps)
    episode_log = EpisodeLog()
    controller = Controller(benchmark, seed=seed + 1)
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
    training_log = TrainingLog(config.log_every)

    rg.port(plant.Inputs.action).connect(controller.State.action)
    closing_transitions, boundary_phases = episode_boundary(plant, episode, episode_log)

    # Delayed policy update: policy_frequency alternations of a policy step and a
    # temperature step, unrolled into a chain of phases.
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


def graph_style(system: rg.PhasedReactiveSystem) -> dict[str, Any]:
    """Colours of the guarded branches for :func:`examples.utils.figstyle.phase_graph`."""
    from examples.utils import figstyle

    series = figstyle.theme().series
    colors = {"learn": series[7], "targets": series[7], "reset": series[2], "rearm": series[2]}
    for phase in system.phases:
        if phase.name.startswith(("improve_", "temper_")):
            colors[phase.name] = series[1]
    return {"colors": colors}


def main() -> None:
    parser = training_arguments(
        "SAC on a CALF benchmark, as a Regelum system.", total_steps=100_000
    )
    parser.add_argument("--learning-starts", type=int, default=SACConfig.learning_starts)
    args = parser.parse_args()
    torch.set_num_threads(2)

    config = SACConfig(learning_starts=args.learning_starts)
    system = build_system(args.benchmark, seed=args.seed, config=config)
    print(describe(system))
    result = train(
        system,
        algorithm="SAC",
        benchmark=args.benchmark,
        seed=args.seed,
        total_steps=args.total_steps,
        report_every=args.report_every,
        learning_starts=config.learning_starts,
    )
    finish(result, args, system, graph=graph_style(system))


if __name__ == "__main__":
    main()
