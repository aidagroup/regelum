"""Tests for the cluster autoscaling example."""

from __future__ import annotations

import pytest

from examples.cluster_autoscaling.cluster_autoscaling import (
    DEFAULT_N_MAX,
    DEFAULT_N_MIN,
    DEFAULT_QUEUE_CAPACITY,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    Sample,
    autoscale_only_kwargs,
    build_system,
    history,
    run,
    static_baseline_kwargs,
)

DOCUMENTED_PATHS = {
    "relax": ("arrive", "balance", "serve", "monitor", "relax", "log"),
    "shed_load": ("arrive", "balance", "serve", "monitor", "shed_load", "log"),
    "scale_out": ("arrive", "balance", "serve", "monitor", "scale_out", "log"),
    "scale_in": ("arrive", "balance", "serve", "monitor", "scale_in", "log"),
}


@pytest.fixture(scope="module")
def controlled_history() -> list[Sample]:
    return run(DEFAULT_STEPS, DEFAULT_SEED)


def test_default_system_compiles_ok_and_verified() -> None:
    system = build_system(seed=DEFAULT_SEED)
    report = system.compile_report

    assert report.ok
    assert report.verified, report.summary()
    assert report.phase_schedules == {
        "arrive": ("RequestSource", "AdmissionControl"),
        "balance": ("LoadBalancer",),
        "serve": ("Workers",),
        "monitor": ("Monitor",),
        "shed_load": ("OverloadController",),
        "scale_out": ("Autoscaler",),
        "scale_in": ("Autoscaler",),
        "relax": ("OverloadController",),
        "log": ("Logger",),
    }


def test_request_conservation_and_bounds(controlled_history: list[Sample]) -> None:
    assert len(controlled_history) == DEFAULT_STEPS
    previous_queue = [0] * DEFAULT_N_MAX
    for sample in controlled_history:
        assert sample.arrivals == sample.shed + sample.admitted
        assert sample.admitted == sum(sample.assigned)
        assert len(sample.assigned) == DEFAULT_N_MAX
        assert len(sample.queue) == DEFAULT_N_MAX
        for index in range(DEFAULT_N_MAX):
            assert 0 <= sample.queue[index] <= DEFAULT_QUEUE_CAPACITY
            assert sample.served[index] >= 0
            assert sample.dropped[index] >= 0
            assert (
                sample.queue[index]
                == previous_queue[index]
                + sample.assigned[index]
                - sample.served[index]
                - sample.dropped[index]
            )
        active_count = sum(1 for flag in sample.active if flag)
        assert DEFAULT_N_MIN <= active_count <= DEFAULT_N_MAX
        assert DEFAULT_N_MIN <= sample.target_workers <= DEFAULT_N_MAX
        previous_queue = list(sample.queue)


def test_phase_paths_match_documented_branches() -> None:
    system = build_system(seed=DEFAULT_SEED)
    seen_branches: set[str] = set()
    for _ in range(DEFAULT_STEPS):
        records = system.step()
        phases: list[str] = []
        for record in records:
            if not phases or phases[-1] != record.phase:
                phases.append(record.phase)
        path = tuple(phases)
        matching = [name for name, documented in DOCUMENTED_PATHS.items() if path == documented]
        assert len(matching) == 1, path
        seen_branches.add(matching[0])
    assert seen_branches == set(DOCUMENTED_PATHS)


def test_default_scenario_takes_all_four_branches(controlled_history: list[Sample]) -> None:
    branches = {sample.branch for sample in controlled_history}
    counts = {
        name: sum(1 for sample in controlled_history if sample.branch == name)
        for name in DOCUMENTED_PATHS
    }

    assert branches == set(DOCUMENTED_PATHS)
    assert all(count > 0 for count in counts.values())


def test_controlled_cluster_drops_fewer_than_static_and_keeps_arrivals(
    controlled_history: list[Sample],
) -> None:
    static_system = build_system(**static_baseline_kwargs(DEFAULT_SEED))  # type: ignore[arg-type]
    assert static_system.compile_report.ok
    assert static_system.compile_report.verified
    static_system.run(DEFAULT_STEPS)
    static_history = history(static_system)

    assert [sample.arrivals for sample in controlled_history] == [
        sample.arrivals for sample in static_history
    ]
    controlled_dropped = sum(sum(sample.dropped) for sample in controlled_history)
    static_dropped = sum(sum(sample.dropped) for sample in static_history)
    assert controlled_dropped < static_dropped
    assert sum(sample.shed for sample in controlled_history) > 0
    assert sum(sample.shed for sample in static_history) == 0
    assert {sample.branch for sample in static_history} == {"relax"}
    assert history_max_active(static_history) == 4


def test_autoscale_only_disables_shedding(controlled_history: list[Sample]) -> None:
    autoscale_system = build_system(**autoscale_only_kwargs(DEFAULT_SEED))  # type: ignore[arg-type]
    assert autoscale_system.compile_report.ok
    assert autoscale_system.compile_report.verified
    autoscale_system.run(DEFAULT_STEPS)
    autoscale_history = history(autoscale_system)

    assert [sample.arrivals for sample in controlled_history] == [
        sample.arrivals for sample in autoscale_history
    ]
    assert all(sample.shed == 0 for sample in autoscale_history)
    assert all(sample.admitted_fraction == 1.0 for sample in autoscale_history)
    assert any(sample.branch == "shed_load" for sample in autoscale_history)
    assert any(sample.branch == "scale_out" for sample in autoscale_history)
    assert any(sample.branch == "scale_in" for sample in autoscale_history)


def history_max_active(samples: list[Sample]) -> int:
    return max(sum(1 for flag in sample.active if flag) for sample in samples)
