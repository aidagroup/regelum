"""Bounded conditional loop unrolled into a finite chain of phases.

A loop of length ``max_steps`` becomes phases ``step_0`` .. ``step_{N-1}``,
each running the same ``Accumulator``.  Every phase has an early-exit guard and
a continue guard; the last phase falls through to termination.  The phase graph
is acyclic, so C2* passes by topology regardless of the node body.

Steps (the sections of this file):

1. Nodes   - Accumulator
2. Wiring  - build_system (step_0 .. step_{max_steps-1})
3. Run     - CASES, run, print_result, Options, main
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import regelum as rg
from examples.compile_checks import figures
from examples.utils import cli, console

# ---------------------------------------------------------------------------
# 1. Nodes
# ---------------------------------------------------------------------------


class Accumulator(rg.Node):
    """Adds ``step_size`` to its own counter on every run."""

    def __init__(self, step_size: int = 1) -> None:
        self.step_size = step_size

    class Inputs(rg.NodeInputs):
        counter: int = rg.src("Accumulator.counter")

    class State(rg.NodeState):
        counter: int = rg.var(init=0)

    def update(self, inputs: Inputs) -> State:
        return self.State(counter=inputs.counter + self.step_size)


# ---------------------------------------------------------------------------
# 2. Wiring
# ---------------------------------------------------------------------------


def build_system(
    max_steps: int = 8,
    threshold: int = 3,
    step_size: int = 1,
) -> rg.PhasedReactiveSystem:
    """Chain ``max_steps`` phases; each one leaves the tick once the counter reaches ``threshold``."""
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    early_exit = rg.V("Accumulator.counter") >= threshold
    accumulator = Accumulator(step_size=step_size)

    phases: list[rg.Phase] = []
    for index in range(max_steps):
        is_last = index == max_steps - 1
        next_target = rg.terminate if is_last else f"step_{index + 1}"
        phases.append(
            rg.Phase(
                name=f"step_{index}",
                nodes=(accumulator,),
                transitions=(
                    rg.If(early_exit, rg.terminate, name="early-exit"),
                    rg.If(~early_exit, next_target, name="continue"),
                ),
                is_initial=(index == 0),
            )
        )

    return rg.PhasedReactiveSystem(phases=phases)


# ---------------------------------------------------------------------------
# 3. Run
# ---------------------------------------------------------------------------
CASES = ((8, 3), (4, 999))  # (max_steps, threshold): an early exit and a full chain


def run(system: rg.PhasedReactiveSystem) -> tuple[list[str], list[int]]:
    """Run one tick; return the executed phases and the counter before and after each."""
    records = system.step()
    trace = [record.phase for record in records]
    counts = [0] + [int(record.state["counter"]) for record in records]
    return trace, counts


def print_result(system: rg.PhasedReactiveSystem, trace: list[str], counts: list[int]) -> None:
    """Print the compile outcome, the executed phases and the final counter of one case."""
    console.print_compile_summary(system)
    print(f"issues = {len(system.compile_report.issues)}")
    print(f"trace      = {' -> '.join(trace)} -> stop")
    print(f"final c    = {counts[-1]}")
    print(f"steps run  = {len(trace)}, early exit = {len(trace) < len(system.phases)}")


@dataclass(frozen=True)
class Options:
    """Run the bounded-loop compile check."""

    output_dir: Path = Path("docs/assets/examples/compile_checks")
    """Where the result figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    runs: list[tuple[str, list[int]]] = []
    traces: list[list[str]] = []
    for max_steps, threshold in CASES:
        print(f"=== bounded loop, max_steps={max_steps}, threshold={threshold} ===")
        system = build_system(max_steps=max_steps, threshold=threshold)
        trace, counts = run(system)
        print_result(system, trace, counts)
        print()
        runs.append((f"max_steps={max_steps}, threshold={threshold}", counts))
        traces.append(trace)
    figures.save_all(build_system(*CASES[0]), runs, traces[0], options.output_dir)
    print(f"figure = {options.output_dir / 'compile_checks.svg'}")


if __name__ == "__main__":
    main()
