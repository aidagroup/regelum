"""Reproduce the Scilab/Xcos algebraic-loop example with Regelum phases.

The literal block diagram (``Constant``, ``Sum``, ``Gain``, ``Trash``) is tried
as one phase and rejected by C1 because ``Sum`` and ``Gain`` read each other's
current state.  Splitting it into two phases, ``sum`` then ``gain``, breaks the
loop with a one-tick delay, the role a delay block plays in the Xcos diagram.

Steps (the sections of this file and of the documentation page):

1. The Xcos diagram        - Constant, Sum, Gain, Trash
2. The algebraic loop      - build_literal_system, print_literal_rejection
3. Resolution with phases  - build_system
4. Run                     - run, print_result, Options, main
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import regelum as rg
from examples.utils import cli, console
from examples.xcos_loop_resolving import figures

# ---------------------------------------------------------------------------
# 1. The Xcos diagram
# ---------------------------------------------------------------------------


class Constant(rg.Node):
    """Publishes the constant input of the sum block."""

    constant: float = 1.0

    class State(rg.NodeState):
        value: float = rg.var(init=lambda self: self.constant)

    def update(self) -> State:
        return self.State(value=self.constant)


class Sum(rg.Node):
    """Adds the constant and the fed-back gain output."""

    class State(rg.NodeState):
        total: float = rg.var(init=0.0)

    def update(
        self,
        left: float = rg.src(Constant.State.value),
        feedback: float = rg.src(lambda: Gain.State.output),
    ) -> State:
        return self.State(total=left + feedback)


class Gain(rg.Node):
    """Multiplies the sum by the gain -1."""

    gain: float = -1.0

    class State(rg.NodeState):
        output: float = rg.var(init=0.0)

    def update(self, signal: float = rg.src(Sum.State.total)) -> State:
        return self.State(output=self.gain * signal)


class Trash(rg.Node):
    """Records the last gain output and appends it to the sample list."""

    class State(rg.NodeState):
        last: float = rg.var(init=0.0)
        samples: list[float] = rg.var(init=list)

    def update(
        self,
        value: float = rg.src(Gain.State.output),
        samples: list[float] = rg.src(lambda: Trash.State.samples),
    ) -> State:
        return self.State(last=value, samples=samples + [value])


# ---------------------------------------------------------------------------
# 2. The algebraic loop
# ---------------------------------------------------------------------------


def build_literal_system() -> rg.PhasedReactiveSystem:
    """Put all four blocks in one phase; C1 rejects the resulting cycle."""
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "literal-loop",
                nodes=(Constant(), Sum(), Gain(), Trash()),
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            )
        ],
    )


def print_literal_rejection() -> None:
    """Compile the literal diagram and print the C1 violation it raises."""
    print("=== literal diagram ===")
    try:
        build_literal_system()
    except rg.CompileError as exc:
        for issue in exc.report.issues:
            print(f"{issue.location}: {issue.message}")
    else:
        raise RuntimeError("Expected C1 violation for the literal loop.")


# ---------------------------------------------------------------------------
# 3. Resolution with phases
# ---------------------------------------------------------------------------


def build_system() -> rg.PhasedReactiveSystem:
    """Split the loop into a ``sum`` phase followed by a ``gain`` phase."""
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "sum",
                nodes=(Constant(), Sum()),
                transitions=(rg.Goto("gain"),),
                is_initial=True,
            ),
            rg.Phase(
                "gain",
                nodes=(Gain(), Trash()),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# 4. Run
# ---------------------------------------------------------------------------
DEFAULT_STEPS = 10  # ticks of the default run
Sample = tuple[int, float, float, float]


def run(system: rg.PhasedReactiveSystem, steps: int = DEFAULT_STEPS) -> list[Sample]:
    """Step the system and return (tick, Sum.total, Gain.output, Trash.last) samples."""
    samples: list[Sample] = []
    for tick in range(1, steps + 1):
        system.step()
        state = system.snapshot()
        samples.append((tick, state["Sum.total"], state["Gain.output"], state["Trash.last"]))
    return samples


def print_result(samples: list[Sample], output_dir: Path) -> None:
    """Print the signals of every tick and the figure path."""
    for tick, total, gain, trash in samples:
        print(f"tick {tick}: sum={total}, gain={gain}, trash={trash}")
    print(f"figure = {output_dir / 'xcos_loop_resolving.svg'}")


@dataclass(frozen=True)
class Options:
    """Run the Scilab/Xcos algebraic-loop example."""

    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/xcos_loop_resolving")
    """Where the result figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    print_literal_rejection()
    print("\n=== phase-scheduled feedback ===")
    system = build_system()
    console.print_compile_summary(system)
    samples = run(system, options.steps)
    figures.save_all(system, samples, options.output_dir)
    print_result(samples, options.output_dir)


if __name__ == "__main__":
    main()
