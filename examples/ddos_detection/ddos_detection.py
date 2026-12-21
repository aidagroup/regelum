"""Two-level DDoS detection and mitigation in a mobile wireless SDN.

The example models a flow-statistics pipeline: per-access-point traffic and
features, an MLP detector on each access point, an LSTM correlator over recent
snapshots that raises an alarm, and a mitigation node that rate-limits flagged
access points.  The traffic node can either generate the synthetic scenario
and react to the mitigation actions of the previous tick, closing the loop, or
replay a recorded trace with the same phase graph.

Steps (the sections of this file and of the documentation page):

1. Traffic      - TrafficModel, FlowFeatures
2. Detection    - LocalDetector
3. Correlation  - Correlator
4. Mitigation   - Mitigation
5. Logging      - Logger
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

import regelum as rg
from examples.ddos_detection import figures
from examples.ddos_detection.traffic import (
    ALARM_THRESHOLD,
    DEFAULT_N_AP,
    DEFAULT_SEED,
    DETECTION_THRESHOLD,
    HISTORY,
    HOLD_WINDOWS,
    INPUT_DIM_PER_AP,
    N_FEATURES,
    N_RAW,
    N_SOURCE_BUCKETS,
    LSTMCorrelator,
    MLPDetector,
    RunResult,
    TickRecord,
    TrafficTrace,
    TrainedDetectors,
    extract_features,
    format_summary,
    init_traffic_parameters,
    scenario_at,
    traffic_step,
    train_detectors,
)
from examples.utils import cli, console


# ---------------------------------------------------------------------------
# 1. Traffic
# ---------------------------------------------------------------------------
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
        ) = init_traffic_parameters(self._rng, n_ap)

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


# ---------------------------------------------------------------------------
# 2. Detection
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 3. Correlation
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 4. Mitigation
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 5. Logging
# ---------------------------------------------------------------------------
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

    # 1. Traffic
    traffic = TrafficModel(
        n_ap=n_ap,
        seed=seed,
        trace=trace,
        apply_mitigation=mitigation_enabled,
        name="traffic",
    )
    flow_features = FlowFeatures(n_ap=n_ap, name="flow_features")
    # 2. Detection
    local_detector = LocalDetector(detectors.mlp, n_ap=n_ap, name="local_detector")
    # 3. Correlation
    correlator = Correlator(
        detectors.lstm,
        n_ap=n_ap,
        history=detectors.history,
        name="correlator",
    )
    # 4. Mitigation
    mitigation = Mitigation(
        n_ap=n_ap,
        enabled=mitigation_enabled,
        name="mitigation",
    )
    # 5. Logging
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

    # Phases and guards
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


def replay_trace(
    closed: RunResult,
    detectors: TrainedDetectors,
    steps: int,
) -> tuple[Any, float]:
    """Replay the recorded trace on the same phase graph and measure feature error."""
    trace_system = build_trace_system(
        closed.trace,
        detectors,
        n_ap=detectors.n_ap,
        mitigation_enabled=True,
    )
    trace_report = trace_system.compile_report
    trace_run = run(trace_system, steps)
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
    return trace_report, trace_diff


def load_or_train_detectors(weights: Path | None, seed: int) -> TrainedDetectors:
    """Load the two state dictionaries from ``weights`` or train fresh detectors."""
    if weights is not None and weights.exists():
        payload: Any = torch.load(weights, map_location="cpu", weights_only=True)
        mlp = MLPDetector()
        lstm = LSTMCorrelator()
        mlp.load_state_dict(payload["mlp"])
        lstm.load_state_dict(payload["lstm"])
        mlp.eval()
        lstm.eval()
        return TrainedDetectors(mlp=mlp, lstm=lstm, n_ap=DEFAULT_N_AP, history=HISTORY)
    detectors = train_detectors(seed=seed)
    if weights is not None:
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"mlp": detectors.mlp.state_dict(), "lstm": detectors.lstm.state_dict()},
            weights,
        )
    return detectors


def print_result(
    closed: RunResult,
    open_loop: RunResult,
    trace_report: Any,
    trace_diff: float,
    written: list[Path],
) -> None:
    """Print the detection metrics, replay check and written figure paths."""
    print()
    print(format_summary(closed, open_loop))
    print()
    print(
        f"trace-driven compile_ok = {trace_report.ok}, verified = "
        f"{trace_report.verified}, max feature replay error = {trace_diff:.3e}"
    )
    print("figures written: " + ", ".join(str(path) for path in written))


@dataclass(frozen=True)
class Options:
    """Run the DDoS detection and mitigation example."""

    steps: int = 400
    """Number of observation windows."""
    seed: int = DEFAULT_SEED
    """Random seed for the traffic model and detector training."""
    output_dir: Path = Path("docs/assets/examples/ddos_detection")
    """Where the figure, the structure graph and the animation are written."""
    weights: Path | None = None
    """Optional path to load or save the MLP and LSTM state dictionaries."""


def main() -> None:
    options = cli.parse(Options)
    torch.set_num_threads(2)
    if options.steps < 1:
        raise ValueError("steps must be positive")

    detectors = load_or_train_detectors(options.weights, options.seed)
    closed_system = build_system(
        detectors,
        n_ap=detectors.n_ap,
        seed=options.seed,
        mitigation_enabled=True,
    )
    console.print_compile_summary(closed_system)
    closed = run(closed_system, options.steps)

    open_system = build_system(
        detectors,
        n_ap=detectors.n_ap,
        seed=options.seed,
        mitigation_enabled=False,
    )
    open_loop = run(open_system, options.steps)
    trace_report, trace_diff = replay_trace(closed, detectors, options.steps)
    written = figures.save_all(
        closed_system,
        closed,
        open_loop,
        options.output_dir,
        n_ap=detectors.n_ap,
    )
    print_result(closed, open_loop, trace_report, trace_diff, written)


if __name__ == "__main__":
    main()
