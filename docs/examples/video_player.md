# Adaptive-Bitrate Video Player

A video player watches its playback buffer on a link that slows down and lowers its bitrate one step when the buffer would run out within four seconds.

![Adaptive-bitrate video player animation](../assets/examples/video_player/video_player.gif#only-light)
![Adaptive-bitrate video player animation](../assets/examples/video_player/video_player-dark.gif#only-dark)

## What this example shows

The player samples a time-varying network, keeps a playback buffer, and decides in every tick whether the stream is about to stall. A symbolic `If` / `Else` guard on the Boolean `stalling` state selects either the short `play` path or the `drop_quality` branch that lowers the target bitrate by one rung. The example exercises a guarded branch, a multi-node phase with a read-imposed schedule (`Decoder -> MediaSession -> Logger`), persistent state across ticks, and a closed loop in which the decision shapes the next tick's buffer.

## Where it comes from

- The bandwidth schedule, the bitrate ladder, the buffer model and the stall-horizon rule are written for this example. No external dataset, system or published bitrate-adaptation algorithm is used.
- The controller is a threshold rule on the time the buffer takes to drain.

## Structure

![Phase graph of the adaptive-bitrate video player](../assets/examples/video_player/video_player_graph.svg#only-light)
![Phase graph of the adaptive-bitrate video player](../assets/examples/video_player/video_player_graph-dark.svg#only-dark)

Every tick samples the link in `measure` and tests the buffer in `decide`; a tick that is about to stall passes through `drop_quality`, and every tick ends in `play`. All 10 compile checks are verified.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `measure` | `Network` | Publishes the bandwidth of the tick from `Clock.tick`. |
| `decide` | `QualityPolicy` | Computes the drain rate and sets the Boolean `stalling`. |
| `drop_quality` | `BitrateController` | Lowers the target bitrate one rung down the ladder. |
| `play` | `Decoder`, `MediaSession`, `Logger` | Fetches seconds of video, updates the buffer, appends one record. |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `stalling` | `QualityPolicy.State.stalling == True` | `drop_quality` |
| `healthy` | `Else` (`stalling == False`) | `play` |

In `play` the compiler orders the nodes `Decoder -> MediaSession -> Logger` from their reads: the buffer reads the fetched seconds and the logger reads the buffer.

## Steps

### 1. Network

`Network` turns the clock tick \(k\), counted from zero, into a fixed bandwidth schedule \(b_k\) in kbps:

\[
b_k =
\begin{cases}
2400, & k < 6, \\
600, & 6 \le k < 14, \\
1100, & 14 \le k < 22, \\
2400, & k \ge 22.
\end{cases}
\]

The link slows in the middle of the run, so the policy has to react, and then recovers, so the buffer refills. The output table numbers the ticks from one.

### 2. Buffer

`Decoder` converts the bandwidth at the current target bitrate \(q_k\) into playable seconds fetched in one tick of length `TICK_DT_SECONDS = 1.0` s:

\[
f_k = \frac{b_k}{q_k}\,T.
\]

`MediaSession` integrates the playback buffer \(B_k\) in seconds of video, starting from `INITIAL_BUFFER_SECONDS = 10.0` s, and clamps it at zero:

\[
B_k = \max\left(0,\ B_{k-1} + f_k - T\right).
\]

### 3. Bitrate controller

`QualityPolicy` estimates the buffer drain rate at the current bitrate \(q_{k-1}\):

\[
r_k = \max\left(0,\ 1 - \frac{b_k}{q_{k-1}}\right),
\qquad
\text{stalling}_k =
\begin{cases}
\text{false}, & r_k \le 0, \\
\dfrac{B_{k-1}}{r_k} < 4, & r_k > 0.
\end{cases}
\]

The horizon is `STALL_HORIZON_SECONDS = 4.0` s. When `stalling` is true, the guard selects `drop_quality` and `BitrateController` moves one rung down the ladder `BITRATE_LADDER_KBPS` = \((240, 480, 720, 1080, 2160)\) kbps; otherwise the bitrate stays put. The player starts at `TOP_BITRATE_KBPS` = \(q_0 = 2160\) kbps.

### 4. Logging

`Logger` appends one record per tick to a list in its state: the tick, the bandwidth, the bitrate, the buffer in seconds and the `stalling` flag.

## Result

What was run: the default 30-tick run, no random seed:

```bash
uv run python -m examples.video_player.video_player
```

![Adaptive-bitrate video player 30-tick run](../assets/examples/video_player/video_player.svg#only-light)
![Adaptive-bitrate video player 30-tick run](../assets/examples/video_player/video_player-dark.svg#only-dark)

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

figure = docs/assets/examples/video_player/video_player.svg
```

Only tick 21 takes `drop_quality`: the buffer entering tick 21 is 1.94 s (the value printed at tick 20), and at 2160 kbps with 1100 kbps of bandwidth the estimated time to empty is about 3.9 s, below the 4 s horizon. The bitrate drops to 1080 kbps for the same tick's `play` phase, where the link delivers about 1.02 s of video per second; the buffer rises from 1.94 s to 1.96 s at tick 21 and refills to 11.76 s by the end of the run.

## Run it

```bash
uv run python -m examples.video_player.video_player
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `30` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/video_player` | Where the figure, the structure graph and the animation are written. |

The default run regenerates `video_player.svg`, `video_player_graph.svg` and `video_player.gif`, each with a dark twin, under the output directory.

## Source code

??? example "examples/video_player/video_player.py"

    ```python
    --8<-- "examples/video_player/video_player.py"
    ```
