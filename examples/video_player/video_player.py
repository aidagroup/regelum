"""Adaptive-bitrate video player as a feedback control loop.

Each tick the player samples the network bandwidth, checks whether the buffer
will run out within a stall horizon, optionally drops the target bitrate one
rung down the ladder, and then downloads and plays the next chunk.  Buffer and
bitrate persist across ticks, so the branching pattern is driven by the closed
loop between the network, the buffer, and the policy.

Steps (the sections of this file and of the documentation page):

1. Network          - Network
2. Buffer           - Decoder, MediaSession
3. Bitrate controller - QualityPolicy, BitrateController
4. Logging          - Logger
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import regelum as rg
from examples.utils import cli, console
from examples.video_player import figures

# ---------------------------------------------------------------------------
# 1. Network
# ---------------------------------------------------------------------------
HIGH_BANDWIDTH_KBPS = 2400.0  # kbps, fast link of the schedule
MEDIUM_BANDWIDTH_KBPS = 1100.0  # kbps, partly recovered link
SLOW_BANDWIDTH_KBPS = 600.0  # kbps, slow link in the middle of the run
DEFAULT_STEPS = 30  # ticks of the default run, one pass over the schedule


class Network(rg.Node):
    """Deterministic bandwidth schedule.

    Drops to a slow link in the middle of the run so the policy has to react,
    then recovers so the buffer can refill.  The schedule is fixed to keep the
    example reproducible.
    """

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)

    class State(rg.NodeState):
        bandwidth_kbps: float = rg.var(init=HIGH_BANDWIDTH_KBPS)

    def update(self, inputs: Inputs) -> State:
        if inputs.tick < 6:
            value = HIGH_BANDWIDTH_KBPS
        elif inputs.tick < 14:
            value = SLOW_BANDWIDTH_KBPS
        elif inputs.tick < 22:
            value = MEDIUM_BANDWIDTH_KBPS
        else:
            value = HIGH_BANDWIDTH_KBPS
        return self.State(bandwidth_kbps=value)


# ---------------------------------------------------------------------------
# 2. Buffer
# ---------------------------------------------------------------------------
TICK_DT_SECONDS = 1.0  # s, length of one tick
INITIAL_BUFFER_SECONDS = 10.0  # s of video, initial playback buffer


class Decoder(rg.Node):
    """Models how many seconds of video can be downloaded in one tick.

    With ``bandwidth_kbps`` of throughput and a video encoded at
    ``bitrate_kbps``, one wall-second of downloading produces
    ``bandwidth / bitrate`` seconds of playable content.
    """

    class Inputs(rg.NodeInputs):
        bandwidth_kbps: float = rg.src(Network.State.bandwidth_kbps)
        bitrate_kbps: int = rg.src(lambda: BitrateController.State.value)

    class State(rg.NodeState):
        fetched_seconds: float

    def update(self, inputs: Inputs) -> State:
        bitrate = max(inputs.bitrate_kbps, 1)
        return self.State(fetched_seconds=inputs.bandwidth_kbps / bitrate * TICK_DT_SECONDS)


class MediaSession(rg.Node):
    """The plant.  Buffer fills with newly fetched video, drains with playback."""

    class Inputs(rg.NodeInputs):
        previous: float = rg.src(lambda: MediaSession.State.buffer_seconds)
        fetched: float = rg.src(Decoder.State.fetched_seconds)

    class State(rg.NodeState):
        buffer_seconds: float = rg.var(init=INITIAL_BUFFER_SECONDS)

    def update(self, inputs: Inputs) -> State:
        next_buffer = inputs.previous + inputs.fetched - TICK_DT_SECONDS
        return self.State(buffer_seconds=max(0.0, next_buffer))


# ---------------------------------------------------------------------------
# 3. Bitrate controller
# ---------------------------------------------------------------------------
BITRATE_LADDER_KBPS = (240, 480, 720, 1080, 2160)  # kbps, offered bitrates, low to high
TOP_BITRATE_KBPS = BITRATE_LADDER_KBPS[-1]  # kbps, initial target bitrate
STALL_HORIZON_SECONDS = 4.0  # s, buffer drain time that triggers a quality drop


class QualityPolicy(rg.Node):
    """Decides whether the player is about to stall.

    The estimated drain rate is ``1 - bandwidth / bitrate`` seconds of video
    lost per wall-second.  If buffered seconds will not survive
    ``STALL_HORIZON_SECONDS`` at that drain rate, mark the tick as stalling.
    """

    class Inputs(rg.NodeInputs):
        buffer_seconds: float = rg.src(lambda: MediaSession.State.buffer_seconds)
        bitrate_kbps: int = rg.src(lambda: BitrateController.State.value)
        bandwidth_kbps: float = rg.src(Network.State.bandwidth_kbps)

    class State(rg.NodeState):
        stalling: bool = rg.var(init=False)

    def update(self, inputs: Inputs) -> State:
        bitrate = max(inputs.bitrate_kbps, 1)
        drain = max(0.0, 1.0 - inputs.bandwidth_kbps / bitrate)
        if drain <= 0.0:
            return self.State(stalling=False)
        time_to_empty = inputs.buffer_seconds / drain
        return self.State(stalling=time_to_empty < STALL_HORIZON_SECONDS)


class BitrateController(rg.Node):
    """Owns the current target bitrate.  Drops one rung when invoked."""

    class Inputs(rg.NodeInputs):
        current: int = rg.src(lambda: BitrateController.State.value)

    class State(rg.NodeState):
        value: int = rg.var(init=TOP_BITRATE_KBPS)

    def update(self, inputs: Inputs) -> State:
        try:
            index = BITRATE_LADDER_KBPS.index(inputs.current)
        except ValueError:
            index = len(BITRATE_LADDER_KBPS) - 1
        next_index = max(0, index - 1)
        return self.State(value=BITRATE_LADDER_KBPS[next_index])


# ---------------------------------------------------------------------------
# 4. Logging
# ---------------------------------------------------------------------------


class Logger(rg.Node):
    """Appends a per-tick record so the trajectory is visible after the run."""

    Sample = tuple[int, float, int, float, bool]

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        bandwidth_kbps: float = rg.src(Network.State.bandwidth_kbps)
        bitrate_kbps: int = rg.src(lambda: BitrateController.State.value)
        buffer_seconds: float = rg.src(lambda: MediaSession.State.buffer_seconds)
        stalling: bool = rg.src(QualityPolicy.State.stalling)
        history: list["Logger.Sample"] = rg.src(lambda: Logger.State.history)

    class State(rg.NodeState):
        history: list["Logger.Sample"] = rg.var(init=lambda: [])

    def update(self, inputs: Inputs) -> State:
        record: Logger.Sample = (
            inputs.tick,
            inputs.bandwidth_kbps,
            inputs.bitrate_kbps,
            inputs.buffer_seconds,
            inputs.stalling,
        )
        inputs.history.append(record)
        return self.State(history=inputs.history)


def build_system() -> rg.PhasedReactiveSystem:
    """Wire the player nodes into phases and the guarded branch."""
    # 1. Network
    network = Network()
    # 2. Buffer
    decoder = Decoder()
    session = MediaSession()
    # 3. Bitrate controller
    policy = QualityPolicy()
    controller = BitrateController()
    # 4. Logging
    logger = Logger()

    # Phases and guards
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "measure",
                nodes=(network,),
                transitions=(rg.Goto("decide"),),
                is_initial=True,
            ),
            rg.Phase(
                "decide",
                nodes=(policy,),
                transitions=(
                    rg.If(rg.V(policy.State.stalling), "drop_quality", name="stalling"),
                    rg.Else("play", name="healthy"),
                ),
            ),
            rg.Phase(
                "drop_quality",
                nodes=(controller,),
                transitions=(rg.Goto("play"),),
            ),
            rg.Phase(
                "play",
                nodes=(decoder, session, logger),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
    )


def run(system: rg.PhasedReactiveSystem, steps: int = DEFAULT_STEPS) -> list[Logger.Sample]:
    """Run the player for ``steps`` ticks and return the logged samples."""
    system.run(steps)
    return cast(list[Logger.Sample], system.read(Logger.State.history))


def print_result(history: list[Logger.Sample], output_dir: Path) -> None:
    """Print one row per tick and the figure path."""
    print()
    print("tick | bw(kbps) | bitrate | buffer(s) | stall? | path")
    print("-----+----------+---------+-----------+--------+----------------------")
    for tick, bandwidth, bitrate, buffer_seconds, stalling in history:
        path = (
            "measure -> decide -> drop_quality -> play" if stalling else "measure -> decide -> play"
        )
        print(
            f"{tick + 1:4d} | "
            f"{bandwidth:8.0f} | "
            f"{bitrate:7d} | "
            f"{buffer_seconds:9.2f} | "
            f"{str(stalling):>6} | "
            f"{path}"
        )
    print()
    print(f"figure = {output_dir / 'video_player.svg'}")


@dataclass(frozen=True)
class Options:
    """Run the adaptive-bitrate video player example."""

    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/video_player")
    """Where the figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    system = build_system()
    console.print_compile_summary(system)
    history = run(system, options.steps)
    figures.save_all(system, history, options.output_dir)
    print_result(history, options.output_dir)


if __name__ == "__main__":
    main()
