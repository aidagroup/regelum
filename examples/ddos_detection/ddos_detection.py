"""Two-level DDoS detection and mitigation in a mobile wireless SDN.

The example models the pipeline of a flow-statistics detector: per-access-point
flow features are computed in every observation window, an MLP classifies each
access point, an LSTM correlates recent snapshots across access points and
raises an alarm, and the mitigation node rate-limits the flagged access points.
A traffic node supplies synthetic flow statistics and reacts to the mitigation
actions of the previous tick, closing the loop.

Phase graph of one monitoring tick::

    measure (traffic, flow_features)
        -> detect (local_detector)
        -> correlate (correlator)
             -+-[If alarm]--> mitigate (mitigation) -> log (logger) -> bottom
              +-[Else]------------------------------> log (logger) -> bottom

One tick is one observation window; the base step equals the window length.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from torch import nn

import regelum as rg
from examples.utils import figstyle

DEFAULT_SEED = 42
DEFAULT_N_AP = 6
WINDOW_SECONDS = 1.0

N_RAW = 6
RAW_PACKETS = 0
RAW_BYTES = 1
RAW_FLOWS = 2
RAW_NEW_FLOWS = 3
RAW_SYN_FLOWS = 4
RAW_HANDOVERS = 5

N_FEATURES = 8
N_SOURCE_BUCKETS = 8
INPUT_DIM_PER_AP = N_FEATURES + 1
HISTORY = 8

ALARM_THRESHOLD = 0.5
DETECTION_THRESHOLD = 0.5
HOLD_WINDOWS = 3
ALARM_MEMORY_WINDOWS = HOLD_WINDOWS + 3

RATE_LIMIT_ATTACK_KEEP = 0.25
RATE_LIMIT_BENIGN_KEEP = 0.85

PACKET_RATE_SCALE = 8000.0
BYTE_RATE_SCALE = 1_000_000.0
FLOW_SCALE = 4000.0
NEW_FLOW_RATE_SCALE = 4000.0
PPF_SCALE = 50.0
HANDOVER_SCALE = 5.0

ATTACK_PPS = 1800.0
ATTACK_PPF = 2.5
ATTACK_NEW_FRACTION = 0.90
ATTACK_SYN_FRACTION = 0.75
ATTACK_PACKET_BYTES = 120.0
ATTACK_SOURCE_WEIGHT = 1.0 / N_SOURCE_BUCKETS

BENIGN_PACKET_BYTES = 700.0
BENIGN_NEW_FRACTION = 0.30
BENIGN_SYN_FRACTION = 0.10

FLASH_PPS_MULTIPLIER = 4.0
FLASH_PPF = 16.0
FLASH_NEW_FRACTION = 0.35
FLASH_SYN_FRACTION = 0.16
FLASH_PACKET_BYTES = 800.0

MOBILITY_RATE = 0.012

TRAINING_EPISODES = 10
TRAINING_WINDOWS = 110
MLP_EPOCHS = 120
LSTM_EPOCHS = 40
MLP_HIDDEN = (32, 16)
LSTM_HIDDEN = 32
EMBED_DIM = 8


@dataclass(frozen=True)
class AttackInterval:
    """A coordinated attack on a subset of access points."""

    start: int
    stop: int
    aps: tuple[int, ...]


ATTACK_INTERVALS = (
    AttackInterval(start=100, stop=150, aps=(0, 1, 2)),
    AttackInterval(start=250, stop=300, aps=(3, 4)),
)
FLASH_CROWD_AP = 5
FLASH_CROWD_START = 185
FLASH_CROWD_STOP = 215


@dataclass
class TrafficWindow:
    """One observation window of raw counters, labels, and attack volumes."""

    raw: np.ndarray
    source_hist: np.ndarray
    labels: np.ndarray
    attack_delivered: np.ndarray
    attack_demand: np.ndarray


@dataclass
class TickRecord:
    """Everything the logger records in one monitoring tick."""

    tick: int
    time: float
    raw: np.ndarray
    source_hist: np.ndarray
    features: np.ndarray
    scores: np.ndarray
    flags: np.ndarray
    correlation: np.ndarray
    max_correlation: float
    alarm: bool
    actions: np.ndarray
    labels: np.ndarray
    attack_delivered: np.ndarray
    attack_demand: np.ndarray


@dataclass(frozen=True)
class TrafficTrace:
    """Recorded traffic windows that the trace-driven builder can replay."""

    raw: np.ndarray
    source_hist: np.ndarray
    labels: np.ndarray
    attack_delivered: np.ndarray
    attack_demand: np.ndarray

    @property
    def length(self) -> int:
        return int(self.raw.shape[0])


@dataclass
class RunResult:
    """Logged ticks, actual phase paths, and the replayable traffic trace."""

    ticks: list[TickRecord]
    phase_paths: list[tuple[str, ...]]
    trace: TrafficTrace


@dataclass
class TrainedDetectors:
    """Trained MLP detector and LSTM correlator plus their shapes."""

    mlp: MLPDetector
    lstm: LSTMCorrelator
    n_ap: int
    history: int


def _init_traffic_parameters(
    rng: np.random.Generator, n_ap: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base_pps = rng.uniform(150.0, 260.0, size=n_ap)
    base_ppf = rng.uniform(20.0, 28.0, size=n_ap)
    source_weights = np.zeros((n_ap, N_SOURCE_BUCKETS), dtype=float)
    for ap in range(n_ap):
        buckets = rng.choice(N_SOURCE_BUCKETS, size=3, replace=False)
        source_weights[ap, buckets] = (0.5, 0.3, 0.2)
    users = rng.integers(80, 141, size=n_ap).astype(float)
    return base_pps, base_ppf, source_weights, users


def scenario_at(tick: int, n_ap: int) -> tuple[np.ndarray, int | None]:
    """Return the attacked access points and flash-crowd AP for one window."""

    attacked = np.zeros(n_ap, dtype=bool)
    for interval in ATTACK_INTERVALS:
        if interval.start <= tick < interval.stop:
            for ap in interval.aps:
                if ap < n_ap:
                    attacked[ap] = True
    flash_ap: int | None = None
    if FLASH_CROWD_START <= tick < FLASH_CROWD_STOP and FLASH_CROWD_AP < n_ap:
        flash_ap = FLASH_CROWD_AP
    return attacked, flash_ap


def traffic_step(
    rng: np.random.Generator,
    *,
    tick: int,
    n_ap: int,
    base_pps: np.ndarray,
    base_ppf: np.ndarray,
    source_weights: np.ndarray,
    users: np.ndarray,
    attacked: np.ndarray,
    flash_ap: int | None,
    actions: np.ndarray | None = None,
) -> tuple[np.ndarray, TrafficWindow]:
    """Advance the synthetic traffic model by one observation window.

    The random draws do not depend on ``actions``; mitigation only scales the
    delivered traffic after the draws, so a closed-loop and an open-loop run
    with the same seed see the same exogenous traffic realisations.
    """

    new_users = np.array(users, dtype=float, copy=True)
    handovers = np.zeros(n_ap, dtype=float)
    activity = 1.0 + (1.0 if flash_ap is not None else 0.0)
    total_users = float(new_users.sum())
    n_events = int(rng.poisson(total_users * MOBILITY_RATE * activity)) if total_users > 0 else 0
    for _ in range(n_events):
        probabilities = new_users / new_users.sum()
        source_ap = int(rng.choice(n_ap, p=probabilities))
        other = int(rng.integers(0, n_ap - 1))
        destination_ap = other if other < source_ap else other + 1
        new_users[source_ap] -= 1.0
        new_users[destination_ap] += 1.0
        handovers[source_ap] += 1.0
        handovers[destination_ap] += 1.0

    raw = np.zeros((n_ap, N_RAW), dtype=float)
    source_hist = np.zeros((n_ap, N_SOURCE_BUCKETS), dtype=float)
    labels = np.zeros(n_ap, dtype=bool)
    attack_delivered = np.zeros(n_ap, dtype=float)
    attack_demand = np.zeros(n_ap, dtype=float)

    for ap in range(n_ap):
        pps_noise = float(np.clip(1.0 + 0.05 * rng.normal(), 0.6, 1.5))
        ppf_noise = float(np.clip(1.0 + 0.08 * rng.normal(), 0.6, 1.5))
        new_noise = float(np.clip(1.0 + 0.10 * rng.normal(), 0.6, 1.5))
        syn_noise = float(np.clip(1.0 + 0.10 * rng.normal(), 0.6, 1.5))
        byte_noise = float(np.clip(1.0 + 0.06 * rng.normal(), 0.6, 1.5))
        attack_noise = float(np.clip(1.0 + 0.05 * rng.normal(), 0.7, 1.3))
        attack_ppf_noise = float(np.clip(1.0 + 0.08 * rng.normal(), 0.6, 1.5))
        attack_new_noise = float(np.clip(1.0 + 0.08 * rng.normal(), 0.6, 1.5))
        attack_syn_noise = float(np.clip(1.0 + 0.08 * rng.normal(), 0.6, 1.5))
        attack_byte_noise = float(np.clip(1.0 + 0.06 * rng.normal(), 0.6, 1.5))
        benign_hist_noise = np.clip(1.0 + 0.10 * rng.normal(size=N_SOURCE_BUCKETS), 0.4, 2.0)
        attack_hist_noise = np.clip(1.0 + 0.10 * rng.normal(size=N_SOURCE_BUCKETS), 0.4, 2.0)

        profile = (
            1.0
            + 0.28 * math.sin(2.0 * math.pi * tick / 240.0 + 0.6 * ap)
            + 0.08 * math.sin(2.0 * math.pi * tick / 60.0 + 1.3 * ap)
        )
        base_rate = float(base_pps[ap]) * max(profile, 0.25)
        is_flash = flash_ap is not None and ap == flash_ap
        if is_flash:
            benign_pps = base_rate * FLASH_PPS_MULTIPLIER * pps_noise
            benign_ppf = FLASH_PPF * ppf_noise
            benign_new_fraction = FLASH_NEW_FRACTION * new_noise
            benign_syn_fraction = FLASH_SYN_FRACTION * syn_noise
            benign_packet_bytes = FLASH_PACKET_BYTES * byte_noise
        else:
            benign_pps = base_rate * pps_noise
            benign_ppf = float(base_ppf[ap]) * ppf_noise
            benign_new_fraction = BENIGN_NEW_FRACTION * new_noise
            benign_syn_fraction = BENIGN_SYN_FRACTION * syn_noise
            benign_packet_bytes = BENIGN_PACKET_BYTES * byte_noise

        benign_packets = benign_pps * WINDOW_SECONDS
        benign_bytes = benign_packets * benign_packet_bytes
        benign_flows = benign_packets / max(benign_ppf, 0.5)
        benign_new_flows = benign_flows * min(benign_new_fraction, 0.95)
        benign_syn_flows = benign_flows * min(benign_syn_fraction, 0.95)
        benign_hist = benign_packets * source_weights[ap] * benign_hist_noise
        benign_hist *= benign_packets / max(float(benign_hist.sum()), 1e-12)

        is_attacked = bool(attacked[ap])
        if is_attacked:
            attack_packets = ATTACK_PPS * (0.9 + 0.04 * ap) * attack_noise * WINDOW_SECONDS
            attack_ppf = ATTACK_PPF * attack_ppf_noise
            attack_flows = attack_packets / max(attack_ppf, 0.5)
            attack_new_flows = attack_flows * min(ATTACK_NEW_FRACTION * attack_new_noise, 0.98)
            attack_syn_flows = attack_flows * min(ATTACK_SYN_FRACTION * attack_syn_noise, 0.98)
            attack_bytes = attack_packets * ATTACK_PACKET_BYTES * attack_byte_noise
            attack_hist = attack_packets * ATTACK_SOURCE_WEIGHT * attack_hist_noise
            attack_hist *= attack_packets / max(float(attack_hist.sum()), 1e-12)
        else:
            attack_packets = 0.0
            attack_bytes = 0.0
            attack_flows = 0.0
            attack_new_flows = 0.0
            attack_syn_flows = 0.0
            attack_hist = np.zeros(N_SOURCE_BUCKETS, dtype=float)

        limited = actions is not None and bool(actions[ap] > 0)
        benign_keep = RATE_LIMIT_BENIGN_KEEP if limited else 1.0
        attack_keep = RATE_LIMIT_ATTACK_KEEP if limited else 1.0

        raw[ap, RAW_PACKETS] = benign_keep * benign_packets + attack_keep * attack_packets
        raw[ap, RAW_BYTES] = benign_keep * benign_bytes + attack_keep * attack_bytes
        raw[ap, RAW_FLOWS] = benign_keep * benign_flows + attack_keep * attack_flows
        raw[ap, RAW_NEW_FLOWS] = benign_keep * benign_new_flows + attack_keep * attack_new_flows
        raw[ap, RAW_SYN_FLOWS] = benign_keep * benign_syn_flows + attack_keep * attack_syn_flows
        raw[ap, RAW_HANDOVERS] = handovers[ap]
        source_hist[ap] = benign_keep * benign_hist + attack_keep * attack_hist
        labels[ap] = is_attacked
        attack_delivered[ap] = attack_keep * attack_packets
        attack_demand[ap] = attack_packets

    window = TrafficWindow(
        raw=raw,
        source_hist=source_hist,
        labels=labels,
        attack_delivered=attack_delivered,
        attack_demand=attack_demand,
    )
    return new_users, window


def extract_features(raw: np.ndarray, source_hist: np.ndarray) -> np.ndarray:
    """Turn raw per-ap window counters into the normalised feature vector."""

    raw = np.asarray(raw, dtype=float)
    hist = np.maximum(np.asarray(source_hist, dtype=float), 0.0)
    total_hist = hist.sum(axis=1, keepdims=True)
    probabilities = hist / np.maximum(total_hist, 1e-12)
    safe_probabilities = np.where(probabilities > 0.0, probabilities, 1.0)
    entropy = -(probabilities * np.log(safe_probabilities)).sum(axis=1) / math.log(N_SOURCE_BUCKETS)
    flows = np.maximum(raw[:, RAW_FLOWS], 1e-9)
    features = np.zeros((raw.shape[0], N_FEATURES), dtype=float)
    features[:, 0] = raw[:, RAW_PACKETS] / WINDOW_SECONDS / PACKET_RATE_SCALE
    features[:, 1] = raw[:, RAW_BYTES] / WINDOW_SECONDS / BYTE_RATE_SCALE
    features[:, 2] = raw[:, RAW_FLOWS] / FLOW_SCALE
    features[:, 3] = raw[:, RAW_NEW_FLOWS] / WINDOW_SECONDS / NEW_FLOW_RATE_SCALE
    features[:, 4] = raw[:, RAW_PACKETS] / flows / PPF_SCALE
    features[:, 5] = entropy
    features[:, 6] = raw[:, RAW_SYN_FLOWS] / flows
    features[:, 7] = raw[:, RAW_HANDOVERS] / WINDOW_SECONDS / HANDOVER_SCALE
    return features


class MLPDetector(nn.Module):
    """Per-access-point binary classifier on the feature vector."""

    def __init__(
        self,
        n_features: int = N_FEATURES,
        hidden: tuple[int, int] = MLP_HIDDEN,
    ) -> None:
        super().__init__()
        first, second = hidden
        self.net = nn.Sequential(
            nn.Linear(n_features, first),
            nn.ReLU(),
            nn.Linear(first, second),
            nn.ReLU(),
            nn.Linear(second, 1),
        )

    def forward_logits(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(features))


class LSTMCorrelator(nn.Module):
    """LSTM over recent snapshots producing a symmetric pairwise score matrix."""

    def __init__(
        self,
        n_ap: int = DEFAULT_N_AP,
        history: int = HISTORY,
        input_dim_per_ap: int = INPUT_DIM_PER_AP,
        hidden: int = LSTM_HIDDEN,
        embed_dim: int = EMBED_DIM,
    ) -> None:
        super().__init__()
        self.n_ap = n_ap
        self.history = history
        self.input_size = n_ap * input_dim_per_ap
        self.embed_dim = embed_dim
        self.lstm = nn.LSTM(self.input_size, hidden, batch_first=True)
        self.embed = nn.Linear(hidden, n_ap * embed_dim)
        self.scale = nn.Parameter(torch.tensor(4.0))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward_logits(self, sequences: torch.Tensor) -> torch.Tensor:
        batch = sequences.shape[0]
        _, (hidden, _) = self.lstm(sequences)
        last_hidden = hidden[-1]
        embeddings = torch.tanh(self.embed(last_hidden)).view(batch, self.n_ap, self.embed_dim)
        similarity = torch.einsum("bie,bje->bij", embeddings, embeddings) / math.sqrt(
            self.embed_dim
        )
        return self.scale * similarity + self.bias

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(sequences)
        probabilities = torch.sigmoid(logits)
        eye = torch.eye(self.n_ap, device=probabilities.device, dtype=probabilities.dtype)
        probabilities = probabilities * (1.0 - eye)
        return 0.5 * (probabilities + probabilities.transpose(1, 2))


class TrafficModel(rg.Node):
    """Traffic of the access points in discrete windows.

    In closed-loop mode the node generates benign load with a slow profile,
    benign flash crowds, mobile-user handovers, and a scripted attack scenario.
    It reads the mitigation actions of the previous tick and scales the
    delivered traffic accordingly.  In trace mode it replays recorded windows
    and ignores the mitigation actions.
    """

    def __init__(
        self,
        *,
        n_ap: int = DEFAULT_N_AP,
        seed: int = DEFAULT_SEED,
        trace: TrafficTrace | None = None,
        apply_mitigation: bool = True,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.n_ap = n_ap
        self.seed = seed
        self.trace = trace
        self.apply_mitigation = apply_mitigation
        self._rng = np.random.default_rng(seed)
        (
            self.base_pps,
            self.base_ppf,
            self.source_weights,
            self.initial_users,
        ) = _init_traffic_parameters(self._rng, n_ap)

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        actions: np.ndarray = rg.src()
        users: np.ndarray = rg.src()

    class State(rg.NodeState):
        raw: np.ndarray = rg.var(
            init=lambda self: np.zeros((cast(TrafficModel, self).n_ap, N_RAW), dtype=float)
        )
        source_hist: np.ndarray = rg.var(
            init=lambda self: np.zeros(
                (cast(TrafficModel, self).n_ap, N_SOURCE_BUCKETS), dtype=float
            )
        )
        labels: np.ndarray = rg.var(
            init=lambda self: np.zeros(cast(TrafficModel, self).n_ap, dtype=bool)
        )
        attack_delivered: np.ndarray = rg.var(
            init=lambda self: np.zeros(cast(TrafficModel, self).n_ap, dtype=float)
        )
        attack_demand: np.ndarray = rg.var(
            init=lambda self: np.zeros(cast(TrafficModel, self).n_ap, dtype=float)
        )
        users: np.ndarray = rg.var(init=lambda self: cast(TrafficModel, self).initial_users.copy())

    def update(self, inputs: Inputs) -> State:
        if self.trace is not None:
            index = int(inputs.tick) % self.trace.length
            return self.State(
                raw=self.trace.raw[index].copy(),
                source_hist=self.trace.source_hist[index].copy(),
                labels=self.trace.labels[index].copy(),
                attack_delivered=self.trace.attack_delivered[index].copy(),
                attack_demand=self.trace.attack_demand[index].copy(),
                users=inputs.users,
            )

        attacked, flash_ap = scenario_at(int(inputs.tick), self.n_ap)
        actions = inputs.actions if self.apply_mitigation else None
        users, window = traffic_step(
            self._rng,
            tick=int(inputs.tick),
            n_ap=self.n_ap,
            base_pps=self.base_pps,
            base_ppf=self.base_ppf,
            source_weights=self.source_weights,
            users=inputs.users,
            attacked=attacked,
            flash_ap=flash_ap,
            actions=actions,
        )
        return self.State(
            raw=window.raw,
            source_hist=window.source_hist,
            labels=window.labels,
            attack_delivered=window.attack_delivered,
            attack_demand=window.attack_demand,
            users=users,
        )


class FlowFeatures(rg.Node):
    """Turns the raw window counters into a normalised feature vector per AP."""

    def __init__(self, *, n_ap: int = DEFAULT_N_AP, name: str | None = None) -> None:
        super().__init__(name=name)
        self.n_ap = n_ap

    class Inputs(rg.NodeInputs):
        raw: np.ndarray = rg.src()
        source_hist: np.ndarray = rg.src()

    class State(rg.NodeState):
        features: np.ndarray = rg.var(
            init=lambda self: np.zeros((cast(FlowFeatures, self).n_ap, N_FEATURES), dtype=float)
        )

    def update(self, inputs: Inputs) -> State:
        return self.State(features=extract_features(inputs.raw, inputs.source_hist))


class LocalDetector(rg.Node):
    """Applies the trained per-access-point MLP classifier."""

    def __init__(
        self,
        model: MLPDetector,
        *,
        n_ap: int = DEFAULT_N_AP,
        threshold: float = DETECTION_THRESHOLD,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.model = model
        self.n_ap = n_ap
        self.threshold = threshold
        self.model.eval()

    class Inputs(rg.NodeInputs):
        features: np.ndarray = rg.src()

    class State(rg.NodeState):
        scores: np.ndarray = rg.var(
            init=lambda self: np.zeros(cast(LocalDetector, self).n_ap, dtype=float)
        )
        flags: np.ndarray = rg.var(
            init=lambda self: np.zeros(cast(LocalDetector, self).n_ap, dtype=bool)
        )

    def update(self, inputs: Inputs) -> State:
        features = np.asarray(inputs.features, dtype=np.float32)
        with torch.no_grad():
            tensor = torch.from_numpy(features)
            scores = self.model(tensor).cpu().numpy().reshape(-1)
        return self.State(scores=scores, flags=scores > self.threshold)


class Correlator(rg.Node):
    """Keeps recent snapshots, applies the LSTM, and raises the alarm."""

    def __init__(
        self,
        model: LSTMCorrelator,
        *,
        n_ap: int = DEFAULT_N_AP,
        history: int = HISTORY,
        threshold: float = ALARM_THRESHOLD,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.model = model
        self.n_ap = n_ap
        self.history = history
        self.threshold = threshold
        self.model.eval()

    class Inputs(rg.NodeInputs):
        features: np.ndarray = rg.src()
        scores: np.ndarray = rg.src()
        snapshots: np.ndarray = rg.src()

    class State(rg.NodeState):
        snapshots: np.ndarray = rg.var(
            init=lambda self: np.zeros(
                (
                    cast(Correlator, self).history,
                    cast(Correlator, self).n_ap,
                    INPUT_DIM_PER_AP,
                ),
                dtype=np.float32,
            )
        )
        correlation: np.ndarray = rg.var(
            init=lambda self: np.zeros(
                (cast(Correlator, self).n_ap, cast(Correlator, self).n_ap), dtype=float
            )
        )
        alarm: bool = rg.var(init=False)

    def update(self, inputs: Inputs) -> State:
        snapshot = np.concatenate(
            [
                np.asarray(inputs.features, dtype=np.float32),
                np.asarray(inputs.scores, dtype=np.float32)[:, None],
            ],
            axis=1,
        )
        snapshots = np.concatenate(
            [np.asarray(inputs.snapshots, dtype=np.float32)[1:], snapshot[None, ...]],
            axis=0,
        )
        sequence = torch.from_numpy(
            snapshots.reshape(1, self.history, self.n_ap * INPUT_DIM_PER_AP)
        )
        with torch.no_grad():
            correlation = self.model(sequence).cpu().numpy()[0].astype(float)
        alarm = bool(float(np.max(correlation)) > self.threshold)
        return self.State(snapshots=snapshots, correlation=correlation, alarm=alarm)


class Mitigation(rg.Node):
    """Selects rate limits for flagged APs and owns their hold timers."""

    def __init__(
        self,
        *,
        n_ap: int = DEFAULT_N_AP,
        hold_windows: int = HOLD_WINDOWS,
        threshold: float = DETECTION_THRESHOLD,
        enabled: bool = True,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.n_ap = n_ap
        self.hold_windows = hold_windows
        self.threshold = threshold
        self.enabled = enabled

    class Inputs(rg.NodeInputs):
        scores: np.ndarray = rg.src()
        actions: np.ndarray = rg.src()
        timers: np.ndarray = rg.src()

    class State(rg.NodeState):
        actions: np.ndarray = rg.var(
            init=lambda self: np.zeros(cast(Mitigation, self).n_ap, dtype=int)
        )
        timers: np.ndarray = rg.var(
            init=lambda self: np.zeros(cast(Mitigation, self).n_ap, dtype=int)
        )

    def update(self, inputs: Inputs) -> State:
        if not self.enabled:
            return self.State(
                actions=np.zeros(self.n_ap, dtype=int),
                timers=np.zeros(self.n_ap, dtype=int),
            )
        flagged = np.asarray(inputs.scores, dtype=float) > self.threshold
        actions = np.asarray(inputs.actions, dtype=int).copy()
        timers = np.asarray(inputs.timers, dtype=int).copy()
        for ap in range(self.n_ap):
            if flagged[ap]:
                actions[ap] = 1
                timers[ap] = self.hold_windows
            else:
                if timers[ap] > 0:
                    timers[ap] -= 1
                if timers[ap] <= 0:
                    timers[ap] = 0
                    actions[ap] = 0
        return self.State(actions=actions, timers=timers)


class Logger(rg.Node):
    """Records features, decisions, correlation, labels, and actions."""

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        time: float = rg.src(rg.Clock.time)
        raw: np.ndarray = rg.src()
        source_hist: np.ndarray = rg.src()
        features: np.ndarray = rg.src()
        scores: np.ndarray = rg.src()
        flags: np.ndarray = rg.src()
        correlation: np.ndarray = rg.src()
        alarm: bool = rg.src()
        actions: np.ndarray = rg.src()
        labels: np.ndarray = rg.src()
        attack_delivered: np.ndarray = rg.src()
        attack_demand: np.ndarray = rg.src()
        history: list[TickRecord] = rg.src()

    class State(rg.NodeState):
        history: list[TickRecord] = rg.var(init=lambda: [])

    def update(self, inputs: Inputs) -> State:
        correlation = np.asarray(inputs.correlation, dtype=float)
        off_diagonal = correlation.copy()
        np.fill_diagonal(off_diagonal, 0.0)
        record = TickRecord(
            tick=int(inputs.tick),
            time=float(inputs.time),
            raw=np.asarray(inputs.raw, dtype=float).copy(),
            source_hist=np.asarray(inputs.source_hist, dtype=float).copy(),
            features=np.asarray(inputs.features, dtype=float).copy(),
            scores=np.asarray(inputs.scores, dtype=float).copy(),
            flags=np.asarray(inputs.flags, dtype=bool).copy(),
            correlation=correlation.copy(),
            max_correlation=float(np.max(off_diagonal)) if off_diagonal.size else 0.0,
            alarm=bool(inputs.alarm),
            actions=np.asarray(inputs.actions, dtype=int).copy(),
            labels=np.asarray(inputs.labels, dtype=bool).copy(),
            attack_delivered=np.asarray(inputs.attack_delivered, dtype=float).copy(),
            attack_demand=np.asarray(inputs.attack_demand, dtype=float).copy(),
        )
        inputs.history.append(record)
        return self.State(history=inputs.history)


def build_system(
    detectors: TrainedDetectors,
    *,
    n_ap: int = DEFAULT_N_AP,
    seed: int = DEFAULT_SEED,
    mitigation_enabled: bool = True,
    trace: TrafficTrace | None = None,
) -> rg.PhasedReactiveSystem:
    """Build the closed-loop or trace-driven PhasedReactiveSystem."""

    traffic = TrafficModel(
        n_ap=n_ap,
        seed=seed,
        trace=trace,
        apply_mitigation=mitigation_enabled,
        name="traffic",
    )
    flow_features = FlowFeatures(n_ap=n_ap, name="flow_features")
    local_detector = LocalDetector(detectors.mlp, n_ap=n_ap, name="local_detector")
    correlator = Correlator(
        detectors.lstm,
        n_ap=n_ap,
        history=detectors.history,
        name="correlator",
    )
    mitigation = Mitigation(
        n_ap=n_ap,
        enabled=mitigation_enabled,
        name="mitigation",
    )
    logger = Logger(name="logger")

    rg.port(traffic.Inputs.actions).connect(mitigation.State.actions)
    rg.port(traffic.Inputs.users).connect(traffic.State.users)
    rg.port(flow_features.Inputs.raw).connect(traffic.State.raw)
    rg.port(flow_features.Inputs.source_hist).connect(traffic.State.source_hist)
    rg.port(local_detector.Inputs.features).connect(flow_features.State.features)
    rg.port(correlator.Inputs.features).connect(flow_features.State.features)
    rg.port(correlator.Inputs.scores).connect(local_detector.State.scores)
    rg.port(correlator.Inputs.snapshots).connect(correlator.State.snapshots)
    rg.port(mitigation.Inputs.scores).connect(local_detector.State.scores)
    rg.port(mitigation.Inputs.actions).connect(mitigation.State.actions)
    rg.port(mitigation.Inputs.timers).connect(mitigation.State.timers)
    rg.port(logger.Inputs.raw).connect(traffic.State.raw)
    rg.port(logger.Inputs.source_hist).connect(traffic.State.source_hist)
    rg.port(logger.Inputs.features).connect(flow_features.State.features)
    rg.port(logger.Inputs.scores).connect(local_detector.State.scores)
    rg.port(logger.Inputs.flags).connect(local_detector.State.flags)
    rg.port(logger.Inputs.correlation).connect(correlator.State.correlation)
    rg.port(logger.Inputs.alarm).connect(correlator.State.alarm)
    rg.port(logger.Inputs.actions).connect(mitigation.State.actions)
    rg.port(logger.Inputs.labels).connect(traffic.State.labels)
    rg.port(logger.Inputs.attack_delivered).connect(traffic.State.attack_delivered)
    rg.port(logger.Inputs.attack_demand).connect(traffic.State.attack_demand)
    rg.port(logger.Inputs.history).connect(logger.State.history)

    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "measure",
                nodes=(traffic, flow_features),
                transitions=(rg.Goto("detect"),),
                is_initial=True,
            ),
            rg.Phase(
                "detect",
                nodes=(local_detector,),
                transitions=(rg.Goto("correlate"),),
            ),
            rg.Phase(
                "correlate",
                nodes=(correlator,),
                transitions=(
                    rg.If(rg.V(correlator.State.alarm), "mitigate", name="alarm"),
                    rg.Else("log", name="clear"),
                ),
            ),
            rg.Phase(
                "mitigate",
                nodes=(mitigation,),
                transitions=(rg.Goto("log"),),
            ),
            rg.Phase(
                "log",
                nodes=(logger,),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
        base_dt="1",
    )


def build_trace_system(
    trace: TrafficTrace,
    detectors: TrainedDetectors,
    *,
    n_ap: int = DEFAULT_N_AP,
    mitigation_enabled: bool = True,
) -> rg.PhasedReactiveSystem:
    """Build the trace-driven system with the same phase graph."""

    return build_system(
        detectors,
        n_ap=n_ap,
        trace=trace,
        mitigation_enabled=mitigation_enabled,
    )


def run(system: rg.PhasedReactiveSystem, steps: int) -> RunResult:
    """Run the system for ``steps`` ticks and collect records and phase paths."""

    system.reset()
    phase_paths: list[tuple[str, ...]] = []
    for _ in range(steps):
        records = system.step()
        phases: list[str] = []
        for record in records:
            if not phases or phases[-1] != record.phase:
                phases.append(record.phase)
        phase_paths.append(tuple(phases))
    ticks = cast(list[TickRecord], list(system.read(Logger.State.history)))
    trace = TrafficTrace(
        raw=np.stack([tick.raw for tick in ticks]) if ticks else np.zeros((0,)),
        source_hist=np.stack([tick.source_hist for tick in ticks]) if ticks else np.zeros((0,)),
        labels=np.stack([tick.labels for tick in ticks]) if ticks else np.zeros((0,)),
        attack_delivered=(
            np.stack([tick.attack_delivered for tick in ticks]) if ticks else np.zeros((0,))
        ),
        attack_demand=(
            np.stack([tick.attack_demand for tick in ticks]) if ticks else np.zeros((0,))
        ),
    )
    return RunResult(ticks=ticks, phase_paths=phase_paths, trace=trace)


def _training_scenario(
    rng: np.random.Generator, n_ap: int, windows: int
) -> tuple[np.ndarray, np.ndarray]:
    attacked = np.zeros((windows, n_ap), dtype=bool)
    flash = np.full(windows, -1, dtype=int)
    all_aps = np.arange(n_ap)
    start1 = int(rng.integers(10, max(12, min(22, windows // 4))))
    duration1 = int(rng.integers(15, 25))
    end1 = min(windows - 20, start1 + duration1)
    size1 = int(rng.integers(2, min(3, n_ap - 1) + 1))
    subset1 = rng.choice(all_aps, size=size1, replace=False)
    attacked[start1:end1, subset1] = True

    start2 = end1 + int(rng.integers(6, 12))
    duration2 = int(rng.integers(15, 25))
    end2 = min(windows - 4, start2 + duration2)
    remaining = np.setdiff1d(all_aps, subset1)
    pool = remaining if remaining.size >= 2 else all_aps
    size2 = min(int(rng.integers(2, min(3, pool.size - 1) + 1)), pool.size)
    subset2 = rng.choice(pool, size=size2, replace=False)
    if start2 < end2:
        attacked[start2:end2, subset2] = True

    used = np.zeros(n_ap, dtype=bool)
    used[subset1] = True
    used[subset2] = True
    candidates = np.setdiff1d(all_aps, np.flatnonzero(used))
    if candidates.size == 0:
        candidates = all_aps
    flash_ap = int(rng.choice(candidates))
    flash_duration = int(rng.integers(10, 19))
    flash_hi = max(flash_duration + 3, windows - flash_duration - 2)
    flash_start = int(rng.integers(2, max(3, flash_hi)))
    flash[flash_start : min(windows, flash_start + flash_duration)] = flash_ap
    return attacked, flash


def train_detectors(
    seed: int = DEFAULT_SEED,
    *,
    n_ap: int = DEFAULT_N_AP,
    history: int = HISTORY,
    episodes: int = TRAINING_EPISODES,
    windows: int = TRAINING_WINDOWS,
    mlp_epochs: int = MLP_EPOCHS,
    lstm_epochs: int = LSTM_EPOCHS,
    batch_size: int = 64,
) -> TrainedDetectors:
    """Generate labelled synthetic windows and train the MLP and the LSTM."""

    torch.set_num_threads(2)
    episode_data: list[tuple[np.ndarray, np.ndarray]] = []
    feature_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []

    for episode in range(episodes):
        rng = np.random.default_rng(seed * 1000 + episode + 1)
        base_pps, base_ppf, source_weights, users = _init_traffic_parameters(rng, n_ap)
        attacked_schedule, flash_schedule = _training_scenario(rng, n_ap, windows)
        features_episode = np.zeros((windows, n_ap, N_FEATURES), dtype=float)
        labels_episode = np.zeros((windows, n_ap), dtype=bool)
        current_users = users
        for tick in range(windows):
            flash_value = int(flash_schedule[tick])
            flash_ap = flash_value if flash_value >= 0 else None
            current_users, window = traffic_step(
                rng,
                tick=tick,
                n_ap=n_ap,
                base_pps=base_pps,
                base_ppf=base_ppf,
                source_weights=source_weights,
                users=current_users,
                attacked=attacked_schedule[tick],
                flash_ap=flash_ap,
                actions=None,
            )
            features_episode[tick] = extract_features(window.raw, window.source_hist)
            labels_episode[tick] = window.labels
        episode_data.append((features_episode, labels_episode))
        feature_batches.append(features_episode.reshape(-1, N_FEATURES))
        label_batches.append(labels_episode.reshape(-1))

    torch.manual_seed(seed)
    mlp = MLPDetector()
    features_tensor = torch.from_numpy(np.concatenate(feature_batches, axis=0).astype(np.float32))
    labels_tensor = torch.from_numpy(np.concatenate(label_batches, axis=0).astype(np.float32))
    mlp_optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-2)
    mlp.train()
    for _ in range(mlp_epochs):
        mlp_optimizer.zero_grad()
        logits = mlp.forward_logits(features_tensor)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels_tensor)
        loss.backward()
        mlp_optimizer.step()
    mlp.eval()

    sequences: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for features_episode, labels_episode in episode_data:
            flat = torch.from_numpy(features_episode.reshape(-1, N_FEATURES).astype(np.float32))
            scores = (
                torch.sigmoid(mlp.forward_logits(flat))
                .numpy()
                .reshape(windows, n_ap)
                .astype(np.float32)
            )
            snapshots = np.concatenate(
                [features_episode.astype(np.float32), scores[:, :, None]], axis=2
            )
            padding = np.zeros((history - 1, n_ap, INPUT_DIM_PER_AP), dtype=np.float32)
            padded = np.concatenate([padding, snapshots], axis=0)
            recent_labels = np.zeros_like(labels_episode)
            for tick in range(windows):
                start = max(0, tick - ALARM_MEMORY_WINDOWS + 1)
                recent_labels[tick] = labels_episode[start : tick + 1].any(axis=0)
            for tick in range(windows):
                sequence = padded[tick : tick + history]
                sequences.append(sequence.reshape(history, n_ap * INPUT_DIM_PER_AP))
                target = (recent_labels[tick][:, None] & recent_labels[tick][None, :]).astype(
                    np.float32
                )
                np.fill_diagonal(target, 0.0)
                targets.append(target)

    sequence_tensor = torch.from_numpy(np.stack(sequences).astype(np.float32))
    target_tensor = torch.from_numpy(np.stack(targets).astype(np.float32))
    off_diagonal = ~torch.eye(n_ap, dtype=torch.bool)

    torch.manual_seed(seed + 1)
    lstm = LSTMCorrelator(n_ap=n_ap, history=history)
    lstm_optimizer = torch.optim.Adam(lstm.parameters(), lr=5e-3)
    lstm.train()
    n_sequences = sequence_tensor.shape[0]
    for _ in range(lstm_epochs):
        permutation = torch.randperm(n_sequences)
        for start in range(0, n_sequences, batch_size):
            indices = permutation[start : start + batch_size]
            batch_sequences = sequence_tensor[indices]
            batch_targets = target_tensor[indices][:, off_diagonal]
            lstm_optimizer.zero_grad()
            batch_logits = lstm.forward_logits(batch_sequences)[:, off_diagonal]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(batch_logits, batch_targets)
            loss.backward()
            lstm_optimizer.step()
    lstm.eval()
    return TrainedDetectors(mlp=mlp, lstm=lstm, n_ap=n_ap, history=history)


def detection_metrics(
    ticks: list[TickRecord],
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Compute micro and per-AP precision, recall, and F1 of the MLP."""

    labels = np.stack([tick.labels for tick in ticks])
    predictions = np.stack([tick.flags for tick in ticks])

    def _prf(true_positives: int, false_positives: int, false_negatives: int) -> dict[str, float]:
        precision = true_positives / max(true_positives + false_positives, 1)
        recall = true_positives / max(true_positives + false_negatives, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        return {"precision": precision, "recall": recall, "f1": f1}

    true_positives = int(np.sum(labels & predictions))
    false_positives = int(np.sum(~labels & predictions))
    false_negatives = int(np.sum(labels & ~predictions))
    overall = _prf(true_positives, false_positives, false_negatives)
    overall["false_positives"] = float(false_positives)
    overall["false_negatives"] = float(false_negatives)
    per_ap: list[dict[str, float]] = []
    for ap in range(labels.shape[1]):
        ap_tp = int(np.sum(labels[:, ap] & predictions[:, ap]))
        ap_fp = int(np.sum(~labels[:, ap] & predictions[:, ap]))
        ap_fn = int(np.sum(labels[:, ap] & ~predictions[:, ap]))
        row = _prf(ap_tp, ap_fp, ap_fn)
        row["ap"] = float(ap)
        row["positives"] = float(np.sum(labels[:, ap]))
        row["predictions"] = float(np.sum(predictions[:, ap]))
        per_ap.append(row)
    return overall, per_ap


def detection_delays(ticks: list[TickRecord]) -> list[int | None]:
    delays: list[int | None] = []
    for interval in ATTACK_INTERVALS:
        delays.append(_first_alarm_delay(ticks, interval.start))
    return delays


def _first_alarm_delay(ticks: list[TickRecord], start: int) -> int | None:
    for tick in ticks:
        if tick.tick >= start and tick.alarm:
            return tick.tick - start
    return None


def _interval_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def branch_colors() -> dict[str, str]:
    """Colours of the guarded branches, shared by the phase graph and the ribbon."""
    series = figstyle.theme().series
    return {"mitigate": series[7]}


def draw(
    system: rg.PhasedReactiveSystem,
    closed: RunResult,
    open_loop: RunResult,
    *,
    n_ap: int = DEFAULT_N_AP,
) -> Figure:
    """Phase graph, attack-traffic shares, and the signals of the closed-loop run."""
    th = figstyle.theme()
    colors = branch_colors()
    blue, red = th.series[0], th.series[7]
    ticks = closed.ticks
    if not ticks:
        raise ValueError("no ticks to plot")
    windows = np.array([tick.tick for tick in ticks])
    n_windows = len(ticks)
    branches = ["mitigate" if "mitigate" in path else "none" for path in closed.phase_paths]

    board = figstyle.storyboard(system, side="top", aside=True, plot_height=5.0, colors=colors)
    assert board.aside is not None

    attack_ax = board.aside.subplots()
    closed_attack = float(sum(float(np.sum(tick.attack_delivered)) for tick in closed.ticks))
    open_attack = float(sum(float(np.sum(tick.attack_delivered)) for tick in open_loop.ticks))
    demand = float(sum(float(np.sum(tick.attack_demand)) for tick in closed.ticks))
    rows = [
        ("Closed loop (with mitigation)", (demand - closed_attack, closed_attack)),
        ("Open loop (mitigation off)", (demand - open_attack, open_attack)),
    ]
    handles = figstyle.share_bars(
        attack_ax,
        rows,
        ("removed by rate limiting", "delivered"),
        (blue, red),
    )
    figstyle.title(attack_ax, "Attack traffic", unit="share of attack packets")
    figstyle.legend(
        attack_ax,
        where="below",
        handles=handles,
        ncol=1,
        borderaxespad=0.4,
    )

    ribbon, rate, score, corr, limited = board.plots.subplots(
        5, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.8, 0.7]
    )
    patches = figstyle.phase_ribbon(ribbon, windows, branches, colors, label="mitigate")
    figstyle.legend(ribbon, handles=patches)
    figstyle.phase_bands((corr, limited), windows, branches, colors)

    extent = (-0.5, n_windows - 0.5, n_ap - 0.5, -0.5)

    packet_map = LinearSegmentedColormap.from_list("packets", [th.surface, blue])
    rates = (
        np.stack([np.asarray(tick.raw, dtype=float)[:, RAW_PACKETS] for tick in ticks]).T
        / WINDOW_SECONDS
    )
    rate.imshow(
        rates,
        aspect="auto",
        extent=extent,
        cmap=packet_map,
        interpolation="nearest",
    )
    rate.set_yticks(range(n_ap))
    rate.set_yticklabels([f"AP {ap}" for ap in range(n_ap)])
    rate.grid(False)
    figstyle.title(rate, "Packet rate by access point", unit="packets per window")

    score_map = LinearSegmentedColormap.from_list("score", [th.surface, red])
    scores = np.stack([np.asarray(tick.scores, dtype=float) for tick in ticks]).T
    score.imshow(
        scores,
        aspect="auto",
        extent=extent,
        cmap=score_map,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    labels = np.stack([tick.labels for tick in ticks])
    for ap in range(n_ap):
        for start, stop in _interval_runs(labels[:, ap]):
            score.plot(
                [start - 0.5, stop - 0.5],
                [ap + 0.42, ap + 0.42],
                color=th.ink,
                linewidth=1.1,
                solid_capstyle="butt",
            )
    score.set_yticks(range(n_ap))
    score.set_yticklabels([f"AP {ap}" for ap in range(n_ap)])
    score.grid(False)
    figstyle.title(score, "Local detector score", unit="MLP output per access point")

    corr.plot(windows, [tick.max_correlation for tick in ticks], color=blue)
    figstyle.reference_line(corr, ALARM_THRESHOLD, "alarm threshold")
    corr.set_ylim(-0.03, 1.05)
    figstyle.title(corr, "Correlator output", unit="largest pairwise correlation")

    active = [int(np.sum(tick.actions > 0)) for tick in ticks]
    limited.step(windows, active, where="post", color=blue)
    limited.set_ylim(0.0, max(float(max(active, default=0)), 1.0) + 0.5)
    figstyle.title(limited, "Rate-limited access points", unit="count")

    for ax in (rate, score, corr, limited):
        ax.set_xlim(extent[0], extent[1])
    limited.set_xlabel("observation window")
    return board.fig


def format_summary(closed: RunResult, open_loop: RunResult) -> str:
    overall, per_ap = detection_metrics(closed.ticks)
    delays = detection_delays(closed.ticks)
    alarm_windows = sum(1 for tick in closed.ticks if tick.alarm)
    mitigated_ticks = sum(1 for path in closed.phase_paths if "mitigate" in path)
    short_ticks = len(closed.phase_paths) - mitigated_ticks
    closed_attack = float(sum(float(np.sum(tick.attack_delivered)) for tick in closed.ticks))
    open_attack = float(sum(float(np.sum(tick.attack_delivered)) for tick in open_loop.ticks))
    demand = float(sum(float(np.sum(tick.attack_demand)) for tick in closed.ticks))
    removed_share = 1.0 - closed_attack / max(open_attack, 1e-12)

    lines = [
        f"windows = {len(closed.ticks)}",
        f"per-AP detection (micro over AP-window decisions): "
        f"precision={overall['precision']:.3f}, recall={overall['recall']:.3f}, "
        f"F1={overall['f1']:.3f}, FP={int(overall['false_positives'])}, "
        f"FN={int(overall['false_negatives'])}",
        "AP | precision | recall | F1 | positives | predictions",
    ]
    for row in per_ap:
        lines.append(
            f"{int(row['ap']):2d} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {int(row['positives']):4d} | {int(row['predictions']):4d}"
        )
    lines.append(f"alarm windows = {alarm_windows}")
    for index, (interval, delay) in enumerate(zip(ATTACK_INTERVALS, delays, strict=False)):
        delay_text = "not detected" if delay is None else f"{delay} windows"
        lines.append(
            f"attack {index + 1} (APs {interval.aps}, windows {interval.start}-"
            f"{interval.stop}) detection delay = {delay_text}"
        )
    lines.append(f"ticks through mitigate = {mitigated_ticks}, short path = {short_ticks}")
    lines.append(
        f"attack traffic delivered: closed loop = {closed_attack:.0f} packets, "
        f"open loop = {open_attack:.0f} packets, demand = {demand:.0f} packets"
    )
    lines.append(f"share of attack traffic removed by mitigation = {removed_share:.3f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DDoS detection example.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(2)
    repo_root = Path(__file__).resolve().parents[2]
    output_path = (
        args.output
        if args.output is not None
        else repo_root / "docs/assets/examples/ddos_detection/ddos_detection.svg"
    )
    if args.steps < 1:
        raise ValueError("steps must be positive")

    if args.weights is not None and args.weights.exists():
        payload: Any = torch.load(args.weights, map_location="cpu", weights_only=True)
        mlp = MLPDetector()
        lstm = LSTMCorrelator()
        mlp.load_state_dict(payload["mlp"])
        lstm.load_state_dict(payload["lstm"])
        mlp.eval()
        lstm.eval()
        detectors = TrainedDetectors(mlp=mlp, lstm=lstm, n_ap=DEFAULT_N_AP, history=HISTORY)
    else:
        detectors = train_detectors(seed=args.seed)
        if args.weights is not None:
            args.weights.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"mlp": detectors.mlp.state_dict(), "lstm": detectors.lstm.state_dict()},
                args.weights,
            )

    closed_system = build_system(
        detectors,
        n_ap=detectors.n_ap,
        seed=args.seed,
        mitigation_enabled=True,
    )
    report = closed_system.compile_report
    print(f"compile_ok = {report.ok}, verified = {report.verified}")
    print(
        "phase schedules: "
        + " | ".join(
            f"{name}={schedule}"
            for name, schedule in closed_system.compile_report.phase_schedules.items()
        )
    )
    print()
    closed = run(closed_system, args.steps)

    open_system = build_system(
        detectors,
        n_ap=detectors.n_ap,
        seed=args.seed,
        mitigation_enabled=False,
    )
    open_loop = run(open_system, args.steps)

    trace_system = build_trace_system(
        closed.trace,
        detectors,
        n_ap=detectors.n_ap,
        mitigation_enabled=True,
    )
    trace_report = trace_system.compile_report
    trace_run = run(trace_system, args.steps)
    trace_diff = max(
        float(
            np.max(
                np.abs(
                    np.stack([tick.features for tick in closed.ticks])
                    - np.stack([tick.features for tick in trace_run.ticks])
                )
            )
        ),
        0.0,
    )

    print(format_summary(closed, open_loop))
    print()
    print(
        f"trace-driven compile_ok = {trace_report.ok}, verified = "
        f"{trace_report.verified}, max feature replay error = {trace_diff:.3e}"
    )
    written = figstyle.save(
        lambda: draw(closed_system, closed, open_loop, n_ap=detectors.n_ap),
        output_path,
    )
    display_paths: list[str] = []
    for path in written:
        try:
            display_paths.append(str(path.resolve().relative_to(repo_root)))
        except ValueError:
            display_paths.append(str(path))
    print("figures written: " + ", ".join(display_paths))


if __name__ == "__main__":
    main()
