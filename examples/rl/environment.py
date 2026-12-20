"""Environment nodes shared by all algorithms: plant, task, episode, episode log.

The environment is not a black box with ``reset()`` and ``step()``.  It is
three nodes with declared reads, and the episode boundary is a guarded
transition of the phase graph::

    ... -> step -> judge -> ... -> log -+-[Episode.done]--> reset -> rearm -> terminate
                                        +-[else]----------------------------> terminate

* ``Plant`` owns the physical state.  In the ``step`` phase it integrates one
  control period; in the ``reset`` phase the same node instance draws a fresh
  initial state.  A state variable has exactly one owner, so both writes come
  from this node, and the branch is selected by ``Episode.State.done``.
* ``Task`` owns the reward and the terminal flags of the last transition.
* ``Episode`` owns the step counter, the return, and the flag ``done``; the
  ``rearm`` phase runs it once more to open the next episode.
* ``EpisodeLog`` appends one record per finished episode in the ``reset`` phase.

The only open port is ``Plant.Inputs.action``: every algorithm connects it to
the action of its own controller node with ``rg.port(...).connect(...)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import regelum as rg
from examples.rl.benchmarks import Benchmark


class Plant(rg.Node):
    """Sampled-data plant ``x+ = F(x, u)`` of a benchmark, with episode reset."""

    def __init__(self, benchmark: Benchmark, *, seed: int = 0, name: str | None = None) -> None:
        super().__init__(name=name)
        self.benchmark = benchmark
        self.rng = np.random.default_rng(seed)
        self.first_state = benchmark.sample_initial_state(self.rng)

    class Inputs(rg.NodeInputs):
        action: np.ndarray  # connected by the algorithm to its controller
        done: bool = rg.src(lambda: Episode.State.done)

    class State(rg.NodeState):
        state: np.ndarray = rg.var(init=lambda self: self.first_state.copy())
        observation: np.ndarray = rg.var(init=lambda self: self.benchmark.observe(self.first_state))
        previous_state: np.ndarray = rg.var(init=lambda self: self.first_state.copy())
        previous_observation: np.ndarray = rg.var(
            init=lambda self: self.benchmark.observe(self.first_state)
        )
        applied_action: np.ndarray = rg.var(init=lambda self: np.zeros(self.benchmark.action_dim))

    def update(self, inputs: Inputs, state: State) -> State:
        benchmark = self.benchmark
        if inputs.done:  # reset phase: open a new episode
            x0 = benchmark.sample_initial_state(self.rng)
            observation = benchmark.observe(x0)
            return self.State(
                state=x0,
                observation=observation,
                previous_state=x0,
                previous_observation=observation,
                applied_action=np.zeros(benchmark.action_dim),
            )
        action = benchmark.clip_action(inputs.action)
        x_next = benchmark.integrate(state.state, action)
        return self.State(
            state=x_next,
            observation=benchmark.observe(x_next),
            previous_state=state.state,
            previous_observation=state.observation,
            applied_action=action,
        )


class Task(rg.Node):
    """Reward and terminal flags of the transition made by the plant in this tick."""

    def __init__(self, benchmark: Benchmark, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.benchmark = benchmark

    class Inputs(rg.NodeInputs):
        state: np.ndarray = rg.src(Plant.State.state)
        previous_state: np.ndarray = rg.src(Plant.State.previous_state)
        action: np.ndarray = rg.src(Plant.State.applied_action)

    class State(rg.NodeState):
        reward: float = rg.var(init=0.0)
        terminated: bool = rg.var(init=False)
        success: bool = rg.var(init=False)

    def update(self, inputs: Inputs) -> State:
        reward, terminated, success = self.benchmark.reward(
            inputs.previous_state, inputs.action, inputs.state
        )
        return self.State(reward=reward, terminated=terminated, success=success)


class Episode(rg.Node):
    """Episode bookkeeping: step counter, return, time limit, and the flag ``done``.

    In the ``judge`` phase the node accumulates the transition of the tick.
    In the ``rearm`` phase, which is entered only after ``done`` was raised, it
    opens the next episode.
    """

    def __init__(self, max_episode_steps: int, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.max_episode_steps = max_episode_steps

    class Inputs(rg.NodeInputs):
        reward: float = rg.src(Task.State.reward)
        terminated: bool = rg.src(Task.State.terminated)

    class State(rg.NodeState):
        index: int = rg.var(init=0)
        step: int = rg.var(init=0)
        episode_return: float = rg.var(init=0.0)
        truncated: bool = rg.var(init=False)
        done: bool = rg.var(init=False)

    def update(self, inputs: Inputs, state: State) -> State:
        if state.done:  # rearm phase
            return self.State(
                index=state.index + 1, step=0, episode_return=0.0, truncated=False, done=False
            )
        step = state.step + 1
        truncated = step >= self.max_episode_steps and not inputs.terminated
        return self.State(
            index=state.index,
            step=step,
            episode_return=state.episode_return + inputs.reward,
            truncated=truncated,
            done=inputs.terminated or truncated,
        )


@dataclass(frozen=True)
class EpisodeRecord:
    """Summary of one finished episode."""

    index: int
    tick: int
    length: int
    episode_return: float
    success: bool


class EpisodeLog(rg.Node):
    """Appends the summary of the episode that has just ended (``reset`` phase)."""

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        index: int = rg.src(Episode.State.index)
        length: int = rg.src(Episode.State.step)
        episode_return: float = rg.src(Episode.State.episode_return)
        success: bool = rg.src(Task.State.success)

    class State(rg.NodeState):
        episodes: list[EpisodeRecord] = rg.var(init=list)

    def update(self, inputs: Inputs, state: State) -> State:
        state.episodes.append(
            EpisodeRecord(
                index=inputs.index,
                tick=inputs.tick,
                length=inputs.length,
                episode_return=inputs.episode_return,
                success=inputs.success,
            )
        )
        return self.State(episodes=state.episodes)


def episode_boundary(
    plant: Plant, episode: Episode, episode_log: EpisodeLog
) -> tuple[tuple[rg.Transition, ...], tuple[rg.Phase, ...]]:
    """Transitions that close a tick and the phases of the episode boundary.

    The returned transitions go on the last regular phase of the tick: with
    ``Episode.done`` the tick continues through ``reset`` and ``rearm``,
    otherwise it terminates.
    """
    transitions = (
        rg.If(rg.V(episode.State.done), "reset", name="episode-ended"),
        rg.Else(rg.terminate, name="episode-continues"),
    )
    phases = (
        rg.Phase("reset", nodes=(plant, episode_log), transitions=(rg.Goto("rearm"),)),
        rg.Phase("rearm", nodes=(episode,), transitions=(rg.Goto(rg.terminate),)),
    )
    return transitions, phases
