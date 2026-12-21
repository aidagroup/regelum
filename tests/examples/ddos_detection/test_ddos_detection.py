import numpy as np
import pytest

torch = pytest.importorskip("torch")

from examples.ddos_detection.ddos_detection import (  # noqa: E402
    DEFAULT_N_AP,
    DEFAULT_SEED,
    Correlator,
    Logger,
    TrainedDetectors,
    build_system,
    build_trace_system,
    run,
    train_detectors,
)


@pytest.fixture(scope="module")
def detectors() -> TrainedDetectors:
    return train_detectors(
        seed=DEFAULT_SEED,
        episodes=5,
        windows=80,
        mlp_epochs=60,
        lstm_epochs=20,
    )


def test_closed_loop_compiles_verified(detectors: TrainedDetectors) -> None:
    system = build_system(detectors, n_ap=DEFAULT_N_AP, seed=DEFAULT_SEED)
    report = system.compile_report

    assert report.ok
    assert report.verified, report.summary()
    assert report.phase_schedules == {
        "measure": ("traffic", "flow_features"),
        "detect": ("local_detector",),
        "correlate": ("correlator",),
        "mitigate": ("mitigation",),
        "log": ("logger",),
    }
    assert report.checks["C3:correlate"] == "verified"


def test_short_run_alarm_phase_paths_and_mitigation(
    detectors: TrainedDetectors,
) -> None:
    system = build_system(detectors, n_ap=DEFAULT_N_AP, seed=DEFAULT_SEED)
    system.reset()
    paths: list[tuple[str, ...]] = []
    alarms: list[bool] = []
    for _ in range(220):
        records = system.step()
        phases: list[str] = []
        for record in records:
            if not phases or phases[-1] != record.phase:
                phases.append(record.phase)
        paths.append(tuple(phases))
        alarms.append(bool(system.read(Correlator.State.alarm)))

    history = list(system.read(Logger.State.history))
    assert len(history) == 220
    alarm_mask = np.array(alarms)
    assert not alarm_mask[:100].any()
    assert alarm_mask[100:150].any()
    assert not alarm_mask[185:215].any()

    alarm_path = ("measure", "detect", "correlate", "mitigate", "log")
    short_path = ("measure", "detect", "correlate", "log")
    for path, alarm in zip(paths, alarm_mask, strict=True):
        assert path == (alarm_path if alarm else short_path)

    features = np.stack([tick.features for tick in history])
    scores = np.stack([tick.scores for tick in history])
    correlation = np.stack([tick.correlation for tick in history])
    assert np.isfinite(features).all()
    assert np.isfinite(scores).all()
    assert np.isfinite(correlation).all()
    assert np.allclose(correlation, correlation.transpose(0, 2, 1))
    assert np.allclose(np.diagonal(correlation, axis1=1, axis2=2), 0.0)

    actions = np.stack([tick.actions for tick in history])
    assert actions[100:150].any()
    assert not actions[160:].any()
    delivered = sum(float(tick.attack_delivered.sum()) for tick in history[100:150])
    demand = sum(float(tick.attack_demand.sum()) for tick in history[100:150])
    assert 0.0 < delivered < demand


def test_trace_driven_replays_recorded_features(detectors: TrainedDetectors) -> None:
    closed_system = build_system(detectors, n_ap=DEFAULT_N_AP, seed=DEFAULT_SEED)
    closed = run(closed_system, 140)

    trace_system = build_trace_system(
        closed.trace,
        detectors,
        n_ap=DEFAULT_N_AP,
    )
    report = trace_system.compile_report
    assert report.ok
    assert report.verified, report.summary()
    assert report.phase_schedules == closed_system.compile_report.phase_schedules

    replayed = run(trace_system, 140)
    np.testing.assert_array_equal(
        np.stack([tick.features for tick in replayed.ticks]),
        np.stack([tick.features for tick in closed.ticks]),
    )
    np.testing.assert_array_equal(
        np.stack([tick.raw for tick in replayed.ticks]),
        np.stack([tick.raw for tick in closed.ticks]),
    )
    assert replayed.phase_paths == closed.phase_paths
