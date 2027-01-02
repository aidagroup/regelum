"""PyTorch networks of the three algorithms and their update helpers.

``TDActor``, ``TDQNetwork`` and ``TDTwinQ`` belong to TD3; ``SACActor``,
``SACSoftQNetwork`` and ``SACTwinQ`` to SAC; ``PPOAgent`` to PPO.  The modules
follow the CleanRL implementations of the same names.  ``polyak_update`` is the
target-network average of the off-policy algorithms and ``layer_init`` the
orthogonal initialisation of PPO.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from examples.rl.benchmarks import Benchmark

LOG_STD_MAX = 2.0
LOG_STD_MIN = -5.0


class TDActor(nn.Module):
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


class TDQNetwork(nn.Module):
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


class TDTwinQ(nn.Module):
    """The two critics of TD3."""

    def __init__(self, benchmark: Benchmark) -> None:
        super().__init__()
        self.qf1 = TDQNetwork(benchmark)
        self.qf2 = TDQNetwork(benchmark)


class SACActor(nn.Module):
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
        if getattr(self, "log_prob_action_scale", True):
            correction = self.action_scale * (1.0 - y_t.pow(2)) + 1e-6
        else:
            correction = 1.0 - y_t.pow(2) + 1e-6
        log_prob = normal.log_prob(x_t) - torch.log(correction)
        return action, log_prob.sum(1, keepdim=True)


class SACSoftQNetwork(nn.Module):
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


class SACTwinQ(nn.Module):
    """The two critics of SAC."""

    def __init__(self, benchmark: Benchmark) -> None:
        super().__init__()
        self.qf1 = SACSoftQNetwork(benchmark)
        self.qf2 = SACSoftQNetwork(benchmark)

    def minimum(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.min(self.qf1(observation, action), self.qf2(observation, action))


def polyak_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """``target <- tau * source + (1 - tau) * target``."""
    with torch.no_grad():
        for target_param, param in zip(target.parameters(), source.parameters(), strict=True):
            target_param.mul_(1.0 - tau).add_(param, alpha=tau)


def layer_init(layer: nn.Linear, std: float = float(np.sqrt(2.0)), bias: float = 0.0) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias)
    return layer


class PPOAgent(nn.Module):
    """Gaussian policy with a state-independent log-std, and a value function."""

    def __init__(
        self,
        benchmark: Benchmark,
        hidden_size: int = 64,
        log_std_init: float = 0.0,
        squash_actions: bool = False,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        observation_dim, action_dim = benchmark.observation_dim, benchmark.action_dim
        self.squash_actions = squash_actions
        if activation == "tanh":
            nonlinear: nn.Module = nn.Tanh()
        elif activation == "relu":
            nonlinear = nn.ReLU()
        elif activation == "silu":
            nonlinear = nn.SiLU()
        else:
            raise ValueError(f"unknown activation {activation!r}")
        self.critic = nn.Sequential(
            layer_init(nn.Linear(observation_dim, hidden_size)),
            nonlinear,
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh() if activation == "tanh" else type(nonlinear)(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(observation_dim, hidden_size)),
            nonlinear,
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh() if activation == "tanh" else type(nonlinear)(),
            layer_init(nn.Linear(hidden_size, action_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, action_dim), float(log_std_init)))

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
        log_prob = distribution.log_prob(action).sum(1)
        if self.squash_actions:
            squashed = torch.tanh(action)
            log_prob = log_prob - torch.log(1.0 - squashed.pow(2) + 1e-6).sum(1)
        return (
            action,
            log_prob,
            distribution.entropy().sum(1),
            self.critic(observation),
        )
