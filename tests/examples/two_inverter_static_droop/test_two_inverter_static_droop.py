"""Tests for the two-inverter static droop example."""

from __future__ import annotations

import math

from examples.two_inverter_static_droop.two_inverter_static_droop import (
    build_system,
    run,
)


def test_two_inverter_compiles_verified() -> None:
    system = build_system(steps=60)
    report = system.compile_report

    assert report.ok
    assert report.verified, report.summary()
    assert report.phase_schedules == {
        "control": (
            "MasterDroop",
            "MasterLc1VPI",
            "MasterLc1IPI",
            "SlavePLL",
            "SlaveInverseDroop",
            "SlaveLcl1IPI",
        ),
        "inverters": ("Inverter1", "Inverter2"),
        "scenario": ("ResistanceScenario",),
        "electrical": ("ODESystem",),
        "log": ("Logger",),
    }


def test_short_run_logs_voltages_and_resistance_steps() -> None:
    system = build_system(steps=30)
    samples = run(system, 30)

    assert len(samples) == 30
    for sample in samples:
        time_s, va, vb, vc, resistance, frequency_hz = sample
        assert time_s >= 0.0
        assert math.isfinite(va) and math.isfinite(vb) and math.isfinite(vc)
        assert math.isfinite(frequency_hz)
        assert frequency_hz > 0.0
        assert resistance in (20.0, 40.0)
    assert [sample[4] for sample in samples[:10]] == [20.0] * 10
    assert [sample[4] for sample in samples[10:20]] == [40.0] * 10
    assert [sample[4] for sample in samples[20:]] == [20.0] * 10
