from __future__ import annotations

from examples.robots.underwater_vehicle import (
    MODE_ASCEND,
    MODE_DETOUR,
    MODE_DOCK,
    MODEL,
    build_system,
    run,
)


def test_underwater_vehicle_compiles_verified() -> None:
    report = build_system().compile_report

    assert report.ok
    assert report.verified, report.summary()
    assert report.phase_schedules["detour"] == ("DetourGuidance", "Actuator")


def test_detour_avoids_the_zone_and_surfaces_in_the_opening() -> None:
    samples = run(detour=True, steps=800)

    assert not any(sample.in_zone for sample in samples)
    x, y = samples[-1].state[:2]
    assert abs(x) <= MODEL.hole_half_width
    assert y >= MODEL.top_y
    modes = [sample.mode for sample in samples]
    assert modes == sorted(modes)
    assert set(modes) == {MODE_DETOUR, MODE_ASCEND, MODE_DOCK}
    assert max(abs(sample.thrust[0]) for sample in samples) <= MODEL.max_f_long + 1e-9
    assert max(abs(sample.thrust[1]) for sample in samples) <= MODEL.max_f_lat + 1e-9


def test_straight_ascent_crosses_the_zone() -> None:
    samples = run(detour=False, steps=800)

    assert any(sample.in_zone for sample in samples)
