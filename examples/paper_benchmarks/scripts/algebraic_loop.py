# ruff: noqa: B008
"""Reproduce the algebraic-loop example and its two resolutions.

The illustration follows the algebraic-loop example of the paper: the same four
node classes (Constant, Sum, Gain, Trash) are compiled once as a literal
single-phase loop (rejected by C1) and once as a two-phase schedule.
The latter realizes the delayed recurrence

    s_k = 1 + g_{k-1},   g_k = a * s_k,   g_{-1} = 0,

whereas the algebraic node SumGain solves s = c + g, g = a * s in closed form,
s = c / (1 - a), from Constant.State.value.  Ticks are numbered from k = 0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import regelum as rg


class Constant(rg.Node):
    constant: float = 1.0

    class State(rg.NodeState):
        value: float = rg.var(init=lambda self: self.constant)

    def update(self) -> State:
        return self.State(value=self.constant)


class Sum(rg.Node):
    class State(rg.NodeState):
        total: float = rg.var(init=0.0)

    def update(
        self,
        left: float = rg.src(Constant.State.value),
        feedback: float = rg.src(lambda: Gain.State.output),
    ) -> State:
        return self.State(total=left + feedback)


class Gain(rg.Node):
    gain: float = -1.0

    class State(rg.NodeState):
        output: float = rg.var(init=0.0)

    def update(self, signal: float = rg.src(Sum.State.total)) -> State:
        return self.State(output=self.gain * signal)


class GainMinusHalf(Gain):
    gain: float = -0.5

    class Inputs(rg.NodeInputs):
        signal: float = rg.src(Sum.State.total)

    class State(rg.NodeState):
        output: float = rg.var(init=0.0)

    def update(self, inputs: Inputs) -> State:
        return self.State(output=self.gain * inputs.signal)


class Trash(rg.Node):
    class State(rg.NodeState):
        last: float = rg.var(init=0.0)
        samples: list[float] = rg.var(init=list)

    def update(
        self,
        value: float = rg.src(Gain.State.output),
        samples: list[float] = rg.src(lambda: Trash.State.samples),
    ) -> State:
        return self.State(last=value, samples=samples + [value])


class SumGain(rg.Node):
    gain: float = -1.0

    class State(rg.NodeState):
        total: float = rg.var(init=0.0)
        output: float = rg.var(init=0.0)

    def update(
        self,
        left: float = rg.src(Constant.State.value),
    ) -> State:
        total = left / (1.0 - self.gain)
        return self.State(total=total, output=self.gain * total)


def literal_loop_diagnostic() -> dict[str, Any]:
    try:
        rg.PhasedReactiveSystem(
            phases=[
                rg.Phase(
                    "literal-loop",
                    nodes=(Constant(), Sum(), Gain(), Trash()),
                    transitions=(rg.Goto(rg.terminate),),
                    is_initial=True,
                )
            ],
        )
    except rg.CompileError as exc:
        issues = [
            {"location": issue.location, "message": issue.message}
            for issue in exc.report.issues
        ]
        return {
            "compile_error": True,
            "issues": issues,
            "formatted": "\n".join(
                f"{issue.location}: {issue.message}" for issue in exc.report.issues
            ),
        }
    raise AssertionError("the literal algebraic loop was not rejected by C1")


def gain_node(gain: float) -> Gain:
    if gain == -1.0:
        return Gain(name="Gain")
    if gain == -0.5:
        return GainMinusHalf(name="Gain")
    raise ValueError(f"unsupported gain {gain}")


def delayed_system(gain: float) -> rg.PhasedReactiveSystem:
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
                nodes=(gain_node(gain), Trash()),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
    )


def run_delayed(gain: float, ticks: int) -> list[dict[str, Any]]:
    system = delayed_system(gain)
    if not system.compile_report.ok:
        raise AssertionError(f"delayed system with gain={gain} failed to compile")
    trace: list[dict[str, Any]] = []
    for tick in range(ticks):
        system.step()
        snapshot = system.snapshot()
        trace.append(
            {
                "tick": tick,
                "sum": snapshot["Sum.total"],
                "gain": snapshot["Gain.output"],
                "trash": snapshot["Trash.last"],
            }
        )
    return trace


def algebraic_system(gain: float) -> rg.PhasedReactiveSystem:
    node = SumGain()
    node.gain = gain
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "solve",
                nodes=(Constant(), node),
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            )
        ]
    )


def run_algebraic(gain: float, ticks: int) -> list[dict[str, Any]]:
    system = algebraic_system(gain)
    if not system.compile_report.ok:
        raise AssertionError(f"SumGain with gain={gain} failed to compile")
    schedule = system.compile_report.phase_schedules["solve"]
    if tuple(schedule) != ("Constant", "SumGain"):
        raise AssertionError(f"unexpected algebraic phase schedule: {schedule}")
    trace: list[dict[str, Any]] = []
    for tick in range(ticks):
        system.step()
        snapshot = system.snapshot()
        trace.append(
            {
                "tick": tick,
                "s": snapshot["SumGain.total"],
                "g": snapshot["SumGain.output"],
            }
        )
    return trace


def format_value(value: float) -> str:
    if abs(value) < 0.5e-4:
        value = 0.0
    text = f"{value:.4f}"
    if text == "-0.0000":
        return "0.0000"
    return text


def render_table(data: dict[str, Any]) -> str:
    rows = [
        "Tick & $s_k$ ($a=-1$, delayed) & $g_k$ ($a=-1$, delayed) & "
        "$s_k$ ($a=-0.5$, delayed) & $g_k$ ($a=-0.5$, delayed) & "
        "$s$ ($a=-1$, algebraic) & $g$ ($a=-1$, algebraic) \\\\",
        "\\midrule",
    ]
    for index, tick in enumerate(data["table"]["ticks"]):
        cells = [
            str(tick),
            format_value(data["table"]["delayed"]["-1"][index]["s"]),
            format_value(data["table"]["delayed"]["-1"][index]["g"]),
            format_value(data["table"]["delayed"]["-0.5"][index]["s"]),
            format_value(data["table"]["delayed"]["-0.5"][index]["g"]),
            format_value(data["table"]["algebraic"]["-1"][index]["s"]),
            format_value(data["table"]["algebraic"]["-1"][index]["g"]),
        ]
        rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows) + "\n"


def build_data() -> dict[str, Any]:
    ticks = 10
    paper_trace = run_delayed(-1.0, 5)
    expected_sums = [1.0, 0.0, 1.0, 0.0, 1.0]
    expected_gains = [-1.0, -0.0, -1.0, -0.0, -1.0]
    if [entry["sum"] for entry in paper_trace] != expected_sums:
        raise AssertionError(f"unexpected paper trace sums: {paper_trace}")
    if [entry["gain"] for entry in paper_trace] != expected_gains:
        raise AssertionError(f"unexpected paper trace gains: {paper_trace}")

    probe = Gain(gain=-0.5)
    gain_constructor_ignored = probe.gain == -1.0
    if not gain_constructor_ignored:
        raise AssertionError(
            "the paper's Gain class unexpectedly accepted a gain constructor argument"
        )

    gain_keys = {-1.0: "-1", -0.5: "-0.5"}
    delayed = {gain_keys[a]: run_delayed(a, ticks) for a in (-1.0, -0.5)}
    algebraic = {gain_keys[a]: run_algebraic(a, ticks) for a in (-1.0, -0.5)}

    for a in (-1.0, -0.5):
        key = gain_keys[a]
        closed_s = 1.0 / (1.0 - a)
        closed_g = a * closed_s
        tail = delayed[key][-1]
        if abs(tail["sum"] - closed_s) > (0.5 ** 9 if a == -0.5 else 1.0):
            raise AssertionError(f"delayed recurrence did not approach solution for a={a}")
        if abs(algebraic[key][-1]["s"] - closed_s) > 1e-15:
            raise AssertionError(f"closed-form s wrong for a={a}")
        if abs(algebraic[key][-1]["g"] - closed_g) > 1e-15:
            raise AssertionError(f"closed-form g wrong for a={a}")

    expected_half = [1.0, 0.5, 0.75, 0.625, 0.6875, 0.65625]
    if [entry["sum"] for entry in delayed["-0.5"][:6]] != expected_half:
        raise AssertionError(f"unexpected delayed a=-0.5 trace: {delayed['-0.5'][:6]}")
    for entry in algebraic["-1"]:
        if entry["s"] != 0.5 or entry["g"] != -0.5:
            raise AssertionError(f"unexpected algebraic a=-1 output: {entry}")

    table_ticks = list(range(6))
    return {
        "tick_indexing": "k = 0 is the first executed tick",
        "rounding": "Python format '%.4f' (round-half-even); negative zero shown as 0.0000",
        "gain_constructor_probe": {
            "call": "Gain(gain=-0.5)",
            "resulting_gain": probe.gain,
            "silently_ignored": gain_constructor_ignored,
            "workaround": "GainMinusHalf subclass with class attribute gain = -0.5",
        },
        "literal_loop": literal_loop_diagnostic(),
        "paper_trace": {"gain": -1.0, "ticks": paper_trace},
        "delayed_recurrence": {
            "equation": "s_k = 1 + g_{k-1}; g_k = a * s_k; g_{-1} = 0",
            "ticks": ticks,
            "traces": delayed,
        },
        "algebraic_node": {
            "node": "SumGain",
            "equation": "s = c + g; g = a * s; s = c / (1 - a); c = Constant.State.value",
            "ticks": ticks,
            "traces": algebraic,
        },
        "algebraic_prs": {
            "compile_ok": True,
            "phase": "solve",
            "schedule": ["Constant", "SumGain"],
        },
        "table": {
            "ticks": table_ticks,
            "delayed": {
                "-1": [{"s": entry["sum"], "g": entry["gain"]} for entry in delayed["-1"][:6]],
                "-0.5": [
                    {"s": entry["sum"], "g": entry["gain"]} for entry in delayed["-0.5"][:6]
                ],
            },
            "algebraic": {
                "-1": [{"s": entry["s"], "g": entry["g"]} for entry in algebraic["-1"][:6]],
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = build_data()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "algebraic_loop.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "algebraic_loop_table.tex").write_text(
        render_table(data),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
