"""Benchmark definition: a sampled continuous-time control problem in plain numpy.

A :class:`Benchmark` holds everything that is specific to one control problem:
the right-hand side of the dynamics, the running cost, the observation map,
the distribution of initial states, the action bounds, and the terminal
conditions.  It contains no Regelum code.  The Regelum nodes in
``examples.rl.common.environment`` (``Plant``, ``Task``, ``Episode``) are generic and
take a benchmark as a constructor argument.

The episode protocol follows the CALF benchmark suite: the plant is the
continuous-time system ``dx/dt = f(x, u)`` under a zero-order hold of length
``dt``; one control period is integrated by ``n_substeps`` explicit Euler
steps; the running cost is evaluated at the state before the transition; the
reward is ``-reward_scale * cost``; an episode terminates with success when
the state enters the goal set and with failure when it leaves the workspace.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class Benchmark:
    """A control problem: dynamics, cost, observation, initial states, terminal sets."""

    name: str = "benchmark"
    dt: float = 0.01
    n_substeps: int = 10
    max_episode_steps: int = 1000
    reward_scale: float = 1.0
    fail_penalty: float = 0.0
    goal_bonus: float = 0.0

    # --- problem definition, overridden by every benchmark ---------------------

    @property
    def state_dim(self) -> int:
        raise NotImplementedError

    @property
    def action_low(self) -> Array:
        raise NotImplementedError

    @property
    def action_high(self) -> Array:
        raise NotImplementedError

    def dynamics(self, x: Array, u: Array) -> Array:
        """Right-hand side ``f(x, u)`` of the continuous-time dynamics."""
        raise NotImplementedError

    def cost(self, x: Array, u: Array) -> float:
        """Running cost of applying ``u`` in state ``x``."""
        raise NotImplementedError

    def observe(self, x: Array) -> Array:
        """Observation delivered to the controller."""
        return np.asarray(x, dtype=np.float64)

    def sample_initial_state(self, rng: np.random.Generator) -> Array:
        raise NotImplementedError

    def goal(self, x: Array) -> bool:
        """True when ``x`` is in the goal set (the episode ends with success)."""
        return False

    def failure(self, x: Array) -> bool:
        """True when ``x`` left the workspace (the episode ends with failure)."""
        return False

    # --- generic machinery -----------------------------------------------------

    @property
    def action_dim(self) -> int:
        return int(self.action_low.shape[0])

    @property
    def observation_dim(self) -> int:
        return int(self.observe(np.zeros(self.state_dim)).shape[0])

    def clip_action(self, u: Array) -> Array:
        return np.clip(np.asarray(u, dtype=np.float64), self.action_low, self.action_high)

    def integrate(self, x: Array, u: Array) -> Array:
        """Propagate ``x`` over one control period with explicit Euler sub-steps."""
        h = self.dt / self.n_substeps
        for _ in range(self.n_substeps):
            x = x + h * self.dynamics(x, u)
        return x

    def reward(self, x: Array, u: Array, x_next: Array) -> tuple[float, bool, bool]:
        """Reward of one transition and the flags ``(terminated, success)``."""
        failed = self.failure(x_next)
        success = self.goal(x_next) and not failed
        value = -self.reward_scale * max(float(self.cost(x, u)), 0.0)
        value += self.goal_bonus * float(success) - self.fail_penalty * float(failed)
        return value, success or failed, success


def angle_normalize(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)
