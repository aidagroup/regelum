# Adaptive-Bitrate Video Player

This example models an adaptive-bitrate video player as a discrete feedback
loop. Each tick the player samples the network bandwidth, checks whether the
current buffer will run out before help arrives, optionally lowers the target
bitrate, and then downloads and plays the next chunk. The buffer and the target
bitrate persist across ticks, so the decision taken in one tick shapes the
buffer and the next decision.

The example is in the collection because it is a small closed loop with one
visible branch. It shows a symbolic `If` / `Else` transition on a boolean state
variable, several nodes scheduled inside one phase, and a compile report whose
checks are all verified. The same player is the running example in
[Phases](../concepts/phases.md#branch-chains) and
[Create, Compile, and Run](../concepts/compilation.md); this page documents the
executable version in `examples/video_player/`.

## Model

One tick lasts \(T = 1.0\) second (`TICK_DT_SECONDS`). Let \(b_k\) be the
bandwidth sampled in tick \(k\), \(q\) the target bitrate, and \(B\) the buffer
level in seconds of video. The bitrate ladder is

\[
(240,\ 480,\ 720,\ 1080,\ 2160)\ \text{kbps},
\]

and the player starts at \(q_0 = 2160\) kbps with \(B_0 = 10.0\) s.

`Network` produces a deterministic schedule, keyed on the clock tick read
before it is incremented:

\[
b_k =
\begin{cases}
2400, & \text{clock tick} < 6, \\
600, & 6 \le \text{clock tick} < 14, \\
1100, & 14 \le \text{clock tick} < 22, \\
2400, & \text{clock tick} \ge 22.
\end{cases}
\]

`QualityPolicy` estimates the drain rate of the buffer. If the network delivers
less than the target bitrate, playback drains the buffer:

\[
r_k = \max\left(0,\ 1 - \frac{b_k}{q_{k-1}}\right),
\qquad
\text{stalling}_k =
\begin{cases}
\text{false}, & r_k \le 0, \\
\frac{B_{k-1}}{r_k} < 4.0, & r_k > 0.
\end{cases}
\]

The horizon \(4.0\) seconds is `STALL_HORIZON_SECONDS`. When `stalling_k` is
true the tick takes the `drop_quality` branch and `BitrateController` moves one
rung down the ladder; otherwise the bitrate stays where it is:

\[
q_k =
\begin{cases}
\text{previous rung below } q_{k-1}, & \text{stalling}_k, \\
q_{k-1}, & \text{otherwise}.
\end{cases}
\]

`Decoder` converts the bandwidth at the current target bitrate into seconds of
playable video downloaded during the tick:

\[
f_k = \frac{b_k}{q_k}\,T.
\]

`MediaSession` integrates the buffer and clamps it at zero:

\[
B_k = \max\left(0,\ B_{k-1} + f_k - T\right).
\]

`Logger` appends one record per tick to its history.

## Nodes

| Node | Phase | Role | State it owns |
| --- | --- | --- | --- |
| `Network` | <span class="phase-label phase-label--measure">measure</span> | Publishes the deterministic bandwidth schedule from `Clock.tick`. | `bandwidth_kbps: float` (`init=2160.0`) |
| `QualityPolicy` | <span class="phase-label phase-label--decide">decide</span> | Computes the drain rate and publishes whether the buffer will stall within the horizon. | `stalling: bool` (`init=False`) |
| `BitrateController` | <span class="phase-label phase-label--drop-quality">drop_quality</span> | Lowers the target bitrate one rung when the branch is taken. | `value: int` (`init=2160`) |
| `Decoder` | <span class="phase-label phase-label--play">play</span> | Computes how many seconds of video were fetched in this tick. | `fetched_seconds: float` (no initial value; written before it is read in `play`) |
| `MediaSession` | <span class="phase-label phase-label--play">play</span> | Integrates the playback buffer. | `buffer_seconds: float` (`init=10.0`) |
| `Logger` | <span class="phase-label phase-label--play">play</span> | Appends the per-tick record to a list carried in state. | `history: list[Sample]` (`init=[]`) |

`Network` and `Logger` both read the built-in `Clock.tick`; the clock is not a
node and is not listed in a phase.

## Phase Graph

```mermaid
flowchart LR
    init([init]) --> measure["measure<br/>Network"]
    measure --> decide["decide<br/>QualityPolicy"]
    decide -->|"stalling: stalling = True"| drop_quality["drop_quality<br/>BitrateController"]
    decide -->|"healthy: Else"| play["play<br/>Decoder + MediaSession + Logger"]
    drop_quality --> play
    play --> done([⊥])

    classDef measure fill:#2f6fed22,stroke:#2f6fed,color:#111318
    classDef decide fill:#7c3aed22,stroke:#7c3aed,color:#111318
    classDef dropQuality fill:#d9770622,stroke:#d97706,color:#111318
    classDef play fill:#15803d22,stroke:#15803d,color:#111318
    class measure measure
    class decide decide
    class drop_quality dropQuality
    class play play
```

## Node Graph

Solid arrows are reads within the same tick. Dashed arrows come from a node's
own carried state, which is the previous tick's value.

```mermaid
flowchart LR
    network["Network"] --> policy["QualityPolicy"]
    network --> decoder["Decoder"]
    network --> logger["Logger"]
    controller["BitrateController"] --> policy
    controller --> decoder
    controller --> logger
    decoder --> session["MediaSession"]
    session --> logger
    session --> policy
    policy --> logger

    controller_state(("state")) -.-> controller
    session_state(("state")) -.-> session
    logger_state(("state")) -.-> logger
    network_state(("state")) -.-> network

    classDef measure fill:#2f6fed22,stroke:#2f6fed,color:#111318
    classDef decide fill:#7c3aed22,stroke:#7c3aed,color:#111318
    classDef dropQuality fill:#d9770622,stroke:#d97706,color:#111318
    classDef play fill:#15803d22,stroke:#15803d,color:#111318
    classDef state fill:#94a3b822,stroke:#94a3b8,stroke-dasharray:3 3,color:#111318
    class network measure
    class policy decide
    class controller dropQuality
    class decoder,session,logger play
    class controller_state,session_state,logger_state,network_state state
```

## Key Code

`Network` turns the clock into the deterministic bandwidth schedule:

```python
class Network(rg.Node):
    """Stochastic-looking but deterministic bandwidth model."""

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)

    class State(rg.NodeState):
        bandwidth_kbps: float = rg.var(init=float(TOP_BITRATE_KBPS))

    def update(self, inputs: Inputs) -> State:
        if inputs.tick < 6:
            value = 2400.0
        elif inputs.tick < 14:
            value = 600.0
        elif inputs.tick < 22:
            value = 1100.0
        else:
            value = 2400.0
        return self.State(bandwidth_kbps=value)
```

`QualityPolicy` reads the buffer and bitrate carried from the previous tick and
the bandwidth produced in `measure` of the current tick:

```python
class QualityPolicy(rg.Node):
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
```

`BitrateController` is only active in the `drop_quality` phase, so it is only
invoked when the policy says the stream is stalling:

```python
class BitrateController(rg.Node):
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
```

`Decoder` and `MediaSession` are the two-step fetch-and-buffer update in the
`play` phase. The phase schedule orders them `Decoder` then `MediaSession`
because `MediaSession` reads `Decoder.State.fetched_seconds`:

```python
class Decoder(rg.Node):
    class Inputs(rg.NodeInputs):
        bandwidth_kbps: float = rg.src(Network.State.bandwidth_kbps)
        bitrate_kbps: int = rg.src(lambda: BitrateController.State.value)

    class State(rg.NodeState):
        fetched_seconds: float

    def update(self, inputs: Inputs) -> State:
        bitrate = max(inputs.bitrate_kbps, 1)
        return self.State(fetched_seconds=inputs.bandwidth_kbps / bitrate * TICK_DT_SECONDS)
```

```python
class MediaSession(rg.Node):
    class Inputs(rg.NodeInputs):
        previous: float = rg.src(lambda: MediaSession.State.buffer_seconds)
        fetched: float = rg.src(Decoder.State.fetched_seconds)

    class State(rg.NodeState):
        buffer_seconds: float = rg.var(init=10.0)

    def update(self, inputs: Inputs) -> State:
        next_buffer = inputs.previous + inputs.fetched - TICK_DT_SECONDS
        return self.State(buffer_seconds=max(0.0, next_buffer))
```

The branch is declared in `build_system`. The guard is symbolic:
`rg.V(policy.State.stalling)` is a state reference wrapped for the compiler,
and `rg.Else` closes the chain so exactly one of the two successors is chosen:

```python
            rg.Phase(
                "decide",
                nodes=(policy,),
                transitions=(
                    rg.If(rg.V(policy.State.stalling), "drop_quality", name="stalling"),
                    rg.Else("play", name="healthy"),
                ),
            ),
```

See [Branch chains](../concepts/phases.md#branch-chains) for the guard syntax
and why symbolic guards are preferred.

## Compile Checks

For this model the compiler verifies all three conditions:

- **C1.** Every phase dependency graph is acyclic. `measure`, `decide`, and
  `drop_quality` each hold one node. `play` resolves to the schedule
  `Decoder -> MediaSession -> Logger`, matching the two intra-phase edges
  `Decoder -> MediaSession` and `MediaSession -> Logger`.
- **C3.** `decide` has `If(V(stalling), "drop_quality")` followed by `Else("play")`.
  The guard is symbolic over the boolean `stalling`, so Z3 proves that the two
  effective guards are disjoint and cover both values. All other phases use a
  single unconditional `Goto`.
- **C2\*.** The phase graph is acyclic: a tick either follows
  `measure -> decide -> play -> terminate` or
  `measure -> decide -> drop_quality -> play -> terminate`. No cyclic SCC
  exists, so termination holds directly without a C2\* path search.

The compile report printed by the example's `build_system()` is:

```text
ok = True
verified = True
issues = ()
warnings = ()
not_verified = ()
checks = {'consistency': 'verified', 'C-time': 'verified', 'C3:measure': 'verified', 'C1:measure': 'verified', 'C3:decide': 'verified', 'C1:decide': 'verified', 'C3:drop_quality': 'verified', 'C1:drop_quality': 'verified', 'C3:play': 'verified', 'C1:play': 'verified'}
check_counts = {'verified': 10, 'not_verified': 0, 'failed': 0}
minimal_initial_state_vars = ('BitrateController.value', 'Logger.history', 'MediaSession.buffer_seconds')
state_vars_without_initial = ('Decoder.fetched_seconds',)
required_initial_state_vars = {'BitrateController.value': ('BitrateController.current', 'Decoder.bitrate_kbps', 'Logger.bitrate_kbps', 'QualityPolicy.bitrate_kbps'), 'Logger.history': ('Logger.history',), 'MediaSession.buffer_seconds': ('MediaSession.previous', 'QualityPolicy.buffer_seconds')}
phase_schedules = {'measure': ('Network',), 'decide': ('QualityPolicy',), 'drop_quality': ('BitrateController',), 'play': ('Decoder', 'MediaSession', 'Logger')}
phase_dependency_edges = {'measure': (), 'decide': (), 'drop_quality': (), 'play': (('Decoder', 'MediaSession'), ('MediaSession', 'Logger'))}
```

The three state variables in `minimal_initial_state_vars` have declared initial
values. `Decoder.fetched_seconds` has no initial value, but it is written by
`Decoder` before `MediaSession` reads it in the same phase, so it is not
required at tick zero. See
[What Regelum checks](../concepts/compilation.md#what-regelum-checks) and
[Tick termination](../concepts/termination.md) for the definitions of the
checks.

## Run

```bash
uv run python -m examples.video_player.video_player
```

Output:

```text
compile_ok = True, verified = True
phase schedules: measure=('Network',) | decide=('QualityPolicy',) | drop_quality=('BitrateController',) | play=('Decoder', 'MediaSession', 'Logger')

tick | bw(kbps) | bitrate | buffer(s) | stall? | path
-----+----------+---------+-----------+--------+----------------------
   1 |     2400 |    2160 |     10.11 |  False | measure -> decide -> play
   2 |     2400 |    2160 |     10.22 |  False | measure -> decide -> play
   3 |     2400 |    2160 |     10.33 |  False | measure -> decide -> play
   4 |     2400 |    2160 |     10.44 |  False | measure -> decide -> play
   5 |     2400 |    2160 |     10.56 |  False | measure -> decide -> play
   6 |     2400 |    2160 |     10.67 |  False | measure -> decide -> play
   7 |      600 |    2160 |      9.94 |  False | measure -> decide -> play
   8 |      600 |    2160 |      9.22 |  False | measure -> decide -> play
   9 |      600 |    2160 |      8.50 |  False | measure -> decide -> play
  10 |      600 |    2160 |      7.78 |  False | measure -> decide -> play
  11 |      600 |    2160 |      7.06 |  False | measure -> decide -> play
  12 |      600 |    2160 |      6.33 |  False | measure -> decide -> play
  13 |      600 |    2160 |      5.61 |  False | measure -> decide -> play
  14 |      600 |    2160 |      4.89 |  False | measure -> decide -> play
  15 |     1100 |    2160 |      4.40 |  False | measure -> decide -> play
  16 |     1100 |    2160 |      3.91 |  False | measure -> decide -> play
  17 |     1100 |    2160 |      3.42 |  False | measure -> decide -> play
  18 |     1100 |    2160 |      2.93 |  False | measure -> decide -> play
  19 |     1100 |    2160 |      2.44 |  False | measure -> decide -> play
  20 |     1100 |    2160 |      1.94 |  False | measure -> decide -> play
  21 |     1100 |    1080 |      1.96 |   True | measure -> decide -> drop_quality -> play
  22 |     1100 |    1080 |      1.98 |  False | measure -> decide -> play
  23 |     2400 |    1080 |      3.20 |  False | measure -> decide -> play
  24 |     2400 |    1080 |      4.43 |  False | measure -> decide -> play
  25 |     2400 |    1080 |      5.65 |  False | measure -> decide -> play
  26 |     2400 |    1080 |      6.87 |  False | measure -> decide -> play
  27 |     2400 |    1080 |      8.09 |  False | measure -> decide -> play
  28 |     2400 |    1080 |      9.31 |  False | measure -> decide -> play
  29 |     2400 |    1080 |     10.54 |  False | measure -> decide -> play
  30 |     2400 |    1080 |     11.76 |  False | measure -> decide -> play
```

Only tick 21 takes `drop_quality`. Until then `QualityPolicy` keeps reporting
`stalling=False` even while the buffer drains from 10.0 s to 1.94 s; at tick 21
the buffer at the old bitrate of 2160 kbps and bandwidth 1100 kbps would empty
in \(1.94 / (1 - 1100/2160) \approx 3.9\) s, below the 4 s horizon. The controller
drops the bitrate to 1080 kbps for the `play` phase of the same tick, where the
network delivers \(1100/1080 \approx 1.02\) s of video per tick, so the buffer
starts refilling.

## Figure

The figure is produced from a 30-tick run of `build_system()`. The phase graph
on the left shows the tick schedule with the `drop_quality` branch highlighted.
The ribbon marks the branch taken in each tick, and the panels show the buffer
level against the 4 s stall horizon and the bandwidth with the stepped target
bitrate. The red cell at tick 21 is the only tick that took `drop_quality`.

![Video player 30-tick run](../assets/examples/video_player/video_player.svg#only-light)
![Video player 30-tick run](../assets/examples/video_player/video_player-dark.svg#only-dark)

??? example "Full source: `examples/video_player/video_player.py`"

    ```python
    --8<-- "examples/video_player/video_player.py"
    ```
