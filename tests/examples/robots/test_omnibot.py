from __future__ import annotations

import numpy as np

from examples.robots.omnibot import (
    DRIFT,
    U_MAX,
    WAYPOINT_RADIUS,
    WAYPOINTS,
    build_system,
    run,
)


def test_omnibot_compiles_verified() -> None:
    system = build_system(compensate=True)
    report = system.compile_report

    assert report.ok
    assert report.verified, report.summary()
    assert report.phase_schedules["advance_waypoint"] == ("WaypointLedger",)


def test_omnibot_visits_all_waypoints_with_compensation() -> None:
    samples, arrivals = run(compensate=True, steps=1000)

    assert [index for index, _ in arrivals] == list(range(len(WAYPOINTS)))
    times = [arrival_time for _, arrival_time in arrivals]
    assert all(later > earlier for earlier, later in zip(times, times[1:], strict=False))
    # The guarded phase runs once per arrival.
    assert sum(1 for sample in samples if sample[7]) == len(WAYPOINTS)

    final = samples[-1]
    assert final[6] == len(WAYPOINTS) - 1
    assert final[8] < 0.01
    assert np.allclose([final[9], final[10]], DRIFT, atol=1e-3)
    assert max(float(np.hypot(sample[4], sample[5])) for sample in samples) <= U_MAX + 1e-9


def test_omnibot_without_compensation_stalls_outside_the_arrival_radius() -> None:
    samples, arrivals = run(compensate=False, steps=600)

    assert arrivals == []
    assert samples[-1][6] == 0
    assert samples[-1][8] > WAYPOINT_RADIUS
