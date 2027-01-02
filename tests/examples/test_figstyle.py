"""Smoke tests of the shared figure style of the examples."""

from __future__ import annotations

from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

import regelum as rg  # noqa: E402
from examples.cluster_autoscaling.cluster_autoscaling import build_system  # noqa: E402
from examples.utils import figstyle  # noqa: E402
from examples.utils.figstyle import _layout  # noqa: E402


def test_runs_returns_half_open_intervals() -> None:
    assert figstyle.runs(["a", "a", "b", "a"]) == {"a": [(0, 2), (3, 4)], "b": [(2, 3)]}


def test_phase_graph_layout_follows_the_compiled_system() -> None:
    system = build_system()
    layout = _layout(system)

    assert set(layout.boxes) == {phase.name for phase in system.phases}
    branch_layer = {layout.boxes[name].layer for name in ("shed_load", "scale_out", "scale_in")}
    assert branch_layer == {layout.boxes["monitor"].layer + 1}
    assert layout.boxes["log"].layer == layout.boxes["monitor"].layer + 2
    assert layout.boxes["monitor"].nodes == ["Monitor"]
    labels = {(edge.src, edge.dst): edge.label for edge in layout.edges}
    assert labels[("monitor", "shed_load")] == "saturated"
    assert labels[("monitor", "relax")] == "calm"
    assert layout.end is not None


def test_skipping_transition_runs_in_a_lane() -> None:
    class Flag(rg.Node):
        class State(rg.NodeState):
            raised: bool = rg.var(init=False)

        def update(self) -> State:
            return self.State(raised=False)

    class Work(rg.Node):
        class State(rg.NodeState):
            count: int = rg.var(init=0)

        def update(self, state: State) -> State:
            return self.State(count=state.count + 1)

    flag, work, last = Flag(name="flag"), Work(name="work"), Work(name="last")
    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "check",
                nodes=(flag,),
                transitions=(
                    rg.If(rg.V(flag.State.raised), "work", name="raised"),
                    rg.Else("close", name="quiet"),
                ),
                is_initial=True,
            ),
            rg.Phase("work", nodes=(work,), transitions=(rg.Goto("close"),)),
            rg.Phase("close", nodes=(last,), transitions=(rg.Goto(rg.terminate),)),
        ]
    )
    layout = _layout(system)

    assert [(lane.edge.src, lane.edge.dst, lane.edge.label) for lane in layout.lanes] == [
        ("check", "close", "quiet")
    ]
    assert layout.lanes[0].side == 1


def test_collapse_merges_a_chain_into_one_box() -> None:
    system = build_system()
    layout = _layout(system, collapse={"arrive … serve": ["arrive", "balance", "serve"]})

    box = layout.boxes["arrive … serve"]
    assert box.stacked
    assert box.nodes == ["RequestSource", "AdmissionControl", "LoadBalancer", "Workers"]
    assert "balance" not in layout.boxes


def test_save_writes_light_and_dark_twins(tmp_path: Path) -> None:
    system = build_system()

    def draw() -> plt.Figure:
        board = figstyle.storyboard(system, side="left", plot_height=2.0)
        ax = board.plots.subplots()
        ax.plot([0, 1, 2], [0, 1, 0], color=figstyle.theme().series[0])
        figstyle.title(ax, "Signal", unit="units")
        return board.fig

    written = figstyle.save(draw, tmp_path / "figure.svg")

    assert [path.name for path in written] == ["figure.svg", "figure-dark.svg"]
    assert all(path.stat().st_size > 1000 for path in written)
    assert figstyle.theme() is figstyle.LIGHT
    assert figstyle.save(draw, tmp_path / "figure.pdf") == [tmp_path / "figure.pdf"]


def test_highlight_marks_the_active_phase_and_restores_the_rest() -> None:
    with figstyle.use("light"):
        board = figstyle.storyboard(build_system(), side="left")
        resting = {key: patch.get_facecolor() for key, patch in board.boxes.items()}

        figstyle.highlight(board.boxes, ["monitor"])
        assert board.boxes["monitor"].get_facecolor() != resting["monitor"]
        assert board.boxes["log"].get_facecolor() == resting["log"]

        figstyle.highlight(board.boxes, ["log"])
        assert board.boxes["monitor"].get_facecolor() == resting["monitor"]
        assert board.boxes["log"].get_facecolor() != resting["log"]
        plt.close(board.fig)


def test_save_writes_the_same_svg_twice(tmp_path: Path) -> None:
    system = build_system()

    def draw() -> plt.Figure:
        board = figstyle.storyboard(system, side="left", plot_height=2.0)
        ax = board.plots.subplots()
        ax.plot([0, 1, 2], [0, 1, 0], color=figstyle.theme().series[0])
        circle = plt.Circle((1.0, 0.5), 0.4, transform=ax.transData)
        ax.plot([0, 2], [1, 0], clip_path=circle)
        return board.fig

    first = [path.read_bytes() for path in figstyle.save(draw, tmp_path / "a" / "figure.svg")]
    second = [path.read_bytes() for path in figstyle.save(draw, tmp_path / "b" / "figure.svg")]

    assert first == second
    assert b'id="clip0"' in first[0]
