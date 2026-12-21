"""Console output shared by the examples."""

from __future__ import annotations

import regelum as rg


def compile_summary(system: rg.PhasedReactiveSystem) -> str:
    """Compile status and the node schedule of every phase, as two lines."""
    report = system.compile_report
    schedules = " | ".join(
        f"{name}={schedule}" for name, schedule in report.phase_schedules.items()
    )
    return f"compile_ok = {report.ok}, verified = {report.verified}\nphase schedules: {schedules}"


def print_check_outcomes(system: rg.PhasedReactiveSystem, prefix: str) -> None:
    """Print ``verified`` and the outcome of every compile check whose name starts with ``prefix``."""
    report = system.compile_report
    print(f"verified = {report.verified}")
    for name, outcome in report.checks.items():
        if name.startswith(prefix):
            print(f"{name} = {outcome}")


def print_compile_summary(system: rg.PhasedReactiveSystem) -> None:
    """Print :func:`compile_summary`; every example calls it before the run."""
    print(compile_summary(system))
