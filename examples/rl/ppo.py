"""Proximal Policy Optimization (PPO) as a phased reactive system.

The algorithm follows the CleanRL implementation ``ppo_continuous_action.py``
(networks, hyperparameters, generalized advantage estimation, clipped
objectives, learning-rate annealing) with one environment.  The observation
and reward normalisation that CleanRL takes from Gymnasium wrappers are the
nodes ``ObservationNormalizer`` and ``RewardNormalizer``.  One tick is one
environment step.

Phase graph of a tick (``update_epochs = K``)::

    observe (init) -+-[Rollout.full]--> advantage -> epoch_0 -> ... -> epoch_{K-1} --+
                    +-[else]---------------------------------------------------------+--> act
    act -> step -> judge -> collect -> log -+-[Episode.done]--> reset -> rearm -> terminate
                                            +-[else]----------------------------> terminate

=============  =============================================  ====================================
Phase          Nodes                                          What happens
=============  =============================================  ====================================
``observe``    ``ObservationNormalizer``                      running normalisation of the observation
``advantage``  ``Advantage``                                  bootstrap value and GAE of the rollout
``epoch_k``    ``PPOLearner``                                 one pass over the minibatches
``act``        ``Controller``                                 policy samples the action
``step``       ``Plant``                                      one control period of the plant
``judge``      ``Task``, ``Episode``, ``RewardNormalizer``    reward, terminal flags, return
``collect``    ``Rollout``                                    transition goes to the rollout
``log``        ``TrainingLog``                                losses for the learning record
``reset``      ``Plant``, ``EpisodeLog``                      new initial state, episode record
``rearm``      ``Episode``                                    counters of the next episode
=============  =============================================  ====================================

The policy update is on-policy and happens once per rollout: the tick that
follows a full rollout takes the branch ``advantage -> epoch_0 -> ...`` before
it acts.  The ``K`` optimisation epochs are a loop with a fixed bound, written
as a chain of ``K`` phases that all hold the same ``PPOLearner`` node, so the
phase graph is acyclic and the tick provably terminates.  Each epoch phase has
an early exit to ``act`` that is taken when the approximate KL divergence
exceeds ``target_kl``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

import regelum as rg
from examples.rl.benchmarks import Benchmark, make_benchmark
from examples.rl.environment import Episode, EpisodeLog, Plant, Task, episode_boundary
from examples.rl.training import describe, finish, train, training_arguments


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters, named as in CleanRL."""

    total_timesteps: int = 1_000_000
    learning_rate: float = 3e-4
    num_steps: int = 2048
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    @property
    def num_iterations(self) -> int:
        return max(self.total_timesteps // self.num_steps, 1)


def layer_init(layer: nn.Linear, std: float = float(np.sqrt(2.0)), bias: float = 0.0) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    """Gaussian policy with a state-independent log-std, and a value function."""

    def __init__(self, benchmark: Benchmark) -> None:
        super().__init__()
        observation_dim, action_dim = benchmark.observation_dim, benchmark.action_dim
        self.critic = nn.Sequential(
            layer_init(nn.Linear(observation_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(observation_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, action_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

    def get_value(self, observation: torch.Tensor) -> torch.Tensor:
        return self.critic(observation)

    def get_action_and_value(
        self, observation: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(observation)
        std = self.actor_logstd.expand_as(mean).exp()
        distribution = torch.distributions.Normal(mean, std)
        if action is None:
            action = distribution.sample()
        return (
            action,
            distribution.log_prob(action).sum(1),
            distribution.entropy().sum(1),
            self.critic(observation),
        )


class RunningMeanStd:
    """Running mean and variance, as in Gymnasium's normalisation wrappers."""

    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, value: np.ndarray | float) -> None:
        delta = value - self.mean
        total = self.count + 1.0
        self.mean = self.mean + delta / total
        self.var = (self.var * self.count + delta**2 * self.count / total) / total
        self.count = total


class ObservationNormalizer(rg.Node):
    """Normalises the plant observation with running statistics and clips it to ``[-10, 10]``."""

    def __init__(self, observation_dim: int, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.observation_dim = observation_dim

    class Inputs(rg.NodeInputs):
        raw: np.ndarray = rg.src(Plant.State.observation)

    class State(rg.NodeState):
        statistics: RunningMeanStd = rg.var(
            init=lambda self: RunningMeanStd((self.observation_dim,))
        )
        observation: np.ndarray = rg.var(init=lambda self: np.zeros(self.observation_dim))

    def update(self, inputs: Inputs, state: State) -> State:
        statistics = state.statistics
        statistics.update(inputs.raw)
        normalized = (inputs.raw - statistics.mean) / np.sqrt(statistics.var + 1e-8)
        return self.State(statistics=statistics, observation=np.clip(normalized, -10.0, 10.0))


class RewardNormalizer(rg.Node):
    """Scales the reward by the running standard deviation of the discounted return."""

    def __init__(self, gamma: float, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.gamma = gamma

    class Inputs(rg.NodeInputs):
        raw: float = rg.src(Task.State.reward)
        done: bool = rg.src(Episode.State.done)

    class State(rg.NodeState):
        statistics: RunningMeanStd = rg.var(init=RunningMeanStd)
        discounted_return: float = rg.var(init=0.0)
        reward: float = rg.var(init=0.0)

    def update(self, inputs: Inputs, state: State) -> State:
        statistics = state.statistics
        discounted_return = state.discounted_return * self.gamma + inputs.raw
        statistics.update(discounted_return)
        reward = inputs.raw / float(np.sqrt(statistics.var + 1e-8))
        return self.State(
            statistics=statistics,
            discounted_return=0.0 if inputs.done else discounted_return,
            reward=float(np.clip(reward, -10.0, 10.0)),
        )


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
        return self.State(
            raw_action=raw_action,
            action=self.bias + self.scale * np.clip(raw_action, -1.0, 1.0),
            log_prob=log_prob.item(),
            value=value.item(),
        )


class RolloutStorage:
    """Arrays of one rollout of ``num_steps`` transitions."""

    def __init__(self, num_steps: int, observation_dim: int, action_dim: int) -> None:
        self.observations = np.zeros((num_steps, observation_dim), dtype=np.float32)
        self.actions = np.zeros((num_steps, action_dim), dtype=np.float32)
        self.log_probs = np.zeros(num_steps, dtype=np.float32)
        self.rewards = np.zeros(num_steps, dtype=np.float32)
        self.values = np.zeros(num_steps, dtype=np.float32)
        self.ends = np.zeros(num_steps, dtype=np.float32)  # 1 if the episode ended at this step


class Rollout(rg.Node):
    """Collects the transitions of the current policy and raises ``full`` after ``num_steps``."""

    def __init__(
        self, num_steps: int, observation_dim: int, action_dim: int, *, name: str | None = None
    ) -> None:
        super().__init__(name=name)
        self.num_steps = num_steps
        self.observation_dim = observation_dim
        self.action_dim = action_dim

    class Inputs(rg.NodeInputs):
        observation: np.ndarray = rg.src(ObservationNormalizer.State.observation)
        action: np.ndarray = rg.src(Controller.State.raw_action)
        log_prob: float = rg.src(Controller.State.log_prob)
        value: float = rg.src(Controller.State.value)
        reward: float = rg.src(RewardNormalizer.State.reward)
        done: bool = rg.src(Episode.State.done)

    class State(rg.NodeState):
        storage: RolloutStorage = rg.var(
            init=lambda self: RolloutStorage(self.num_steps, self.observation_dim, self.action_dim)
        )
        position: int = rg.var(init=0)
        full: bool = rg.var(init=False)
        iteration: int = rg.var(init=0)

    def update(self, inputs: Inputs, state: State) -> State:
        storage = state.storage
        i = 0 if state.full else state.position  # a full rollout was consumed at the tick start
        storage.observations[i] = inputs.observation
        storage.actions[i] = inputs.action
        storage.log_probs[i] = inputs.log_prob
        storage.values[i] = inputs.value
        storage.rewards[i] = inputs.reward
        storage.ends[i] = float(inputs.done)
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
    agent = Agent(benchmark)

    plant = Plant(benchmark, seed=seed)
    task = Task(benchmark)
    episode = Episode(benchmark.max_episode_steps)
    episode_log = EpisodeLog()
    observation_normalizer = ObservationNormalizer(benchmark.observation_dim)
    reward_normalizer = RewardNormalizer(config.gamma)
    controller = Controller(benchmark)
    rollout = Rollout(config.num_steps, benchmark.observation_dim, benchmark.action_dim)
    advantage = Advantage(config.gamma, config.gae_lambda)
    learner = PPOLearner(agent, config, seed=seed + 1)
    training_log = TrainingLog(config.num_steps)

    rg.port(plant.Inputs.action).connect(controller.State.action)
    closing_transitions, boundary_phases = episode_boundary(plant, episode, episode_log)

    # The update_epochs passes over the rollout: a bounded loop unrolled into a chain.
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


def graph_style(system: rg.PhasedReactiveSystem) -> dict[str, Any]:
    """Colours and the collapsed epoch chain for :func:`examples.utils.figstyle.phase_graph`."""
    from examples.utils import figstyle

    series = figstyle.theme().series
    epochs = [phase.name for phase in system.phases if phase.name.startswith("epoch_")]
    chain = f"{epochs[0]} \u2026 {epochs[-1]}"
    return {
        "colors": {
            "advantage": series[7],
            chain: series[7],
            "reset": series[2],
            "rearm": series[2],
        },
        "collapse": {chain: epochs},
        "edge_labels": {(chain, "act"): "kl-limit or last epoch"},
    }


def main() -> None:
    parser = training_arguments(
        "PPO on a CALF benchmark, as a Regelum system.", total_steps=200_000
    )
    parser.add_argument("--gamma", type=float, default=PPOConfig.gamma)
    parser.add_argument("--gae-lambda", type=float, default=PPOConfig.gae_lambda)
    parser.add_argument("--ent-coef", type=float, default=PPOConfig.ent_coef)
    args = parser.parse_args()
    torch.set_num_threads(2)

    config = PPOConfig(
        total_timesteps=args.total_steps,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
    )
    system = build_system(args.benchmark, seed=args.seed, config=config)
    print(describe(system))
    result = train(
        system,
        algorithm="PPO",
        benchmark=args.benchmark,
        seed=args.seed,
        total_steps=args.total_steps,
        report_every=args.report_every,
    )
    finish(result, args, system, graph=graph_style(system))


if __name__ == "__main__":
    main()
