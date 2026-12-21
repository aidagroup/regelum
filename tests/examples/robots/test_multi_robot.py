from __future__ import annotations

from examples.robots.multi_robot import (
    SAFETY_DISTANCE,
    V_MAX,
    build_system,
    goal_distances,
    goal_positions,
    initial_poses,
    run,
)


def test_multi_robot_compiles_verified_for_several_fleet_sizes() -> None:
    for n_robots in (2, 5):
        system = build_system(n_robots)
        report = system.compile_report
        assert report.ok
        assert report.verified, report.summary()
        assert report.phase_schedules["avoid"][-1] == "FleetActuator"
        assert report.phase_schedules["nominal"][-1] == "FleetActuator"
        assert len(report.phase_schedules["avoid"]) == n_robots + 1


def test_avoidance_branch_keeps_the_safety_distance() -> None:
    n_robots = 3
    samples = run(n_robots, avoidance_enabled=True, steps=600)
    baseline = run(n_robots, avoidance_enabled=False, steps=600)
    goals = goal_positions(initial_poses(n_robots))

    assert any(sample[2] for sample in samples)
    assert not any(sample[2] for sample in baseline)
    assert min(sample[3] for sample in samples) > SAFETY_DISTANCE
    assert min(sample[3] for sample in baseline) < SAFETY_DISTANCE
    assert max(goal_distances(samples[-1], goals)) < 0.05
    assert max(command[0] for sample in samples for command in sample[5]) <= V_MAX + 1e-12


def test_avoidance_scales_to_a_larger_fleet() -> None:
    samples = run(6, avoidance_enabled=True, steps=600)
    goals = goal_positions(initial_poses(6))

    assert min(sample[3] for sample in samples) > SAFETY_DISTANCE
    assert max(goal_distances(samples[-1], goals)) < 0.05
