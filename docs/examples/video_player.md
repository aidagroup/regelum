# Adaptive-Bitrate Video Player

An adaptive-bitrate video player that drops its target bitrate through a guarded branch when the playback buffer would run out within a stall horizon.

![Adaptive-bitrate video player animation](../assets/examples/video_player/video_player.gif#only-light)
![Adaptive-bitrate video player animation](../assets/examples/video_player/video_player-dark.gif#only-dark)

## What this example shows

The player samples a time-varying network, keeps a playback buffer, and decides in every tick whether the stream is about to stall. A symbolic `If` / `Else` guard on the Boolean `stalling` state selects either the short `play` path or the `drop_quality` branch that lowers the target bitrate by one rung. The example exercises a guarded branch, a multi-node phase with a read-imposed schedule (`Decoder -> MediaSession -> Logger`), persistent state across ticks, and a closed loop in which the decision shapes the next tick's buffer.

## Where it comes from

- Written for this example: the deterministic bandwidth schedule, the bitrate ladder, the stall-horizon policy, and the buffer model are specific to this example. No external dataset or system is used.
- The controller is a simple drain-time threshold rule; it does not implement the buffer-based ABR scheme of Huang et al. (SIGCOMM 2014).

## Structure

![Phase graph of the adaptive-bitrate video player](../assets/examples/video_player/video_player_graph.svg#only-light)
![Phase graph of the adaptive-bitrate video player](../assets/examples/video_player/video_player_graph-dark.svg#only-dark)

One tick samples the network, checks the stall guard, optionally lowers the bitrate, and then fetches, plays and logs. In schedule order:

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

The compiler reports `compile_ok = True, verified = True`: the guard chain is a verified `If` / `Else` partition, each phase schedule is acyclic (`Decoder -> MediaSession -> Logger` in `play`), and the tick terminates after `play`.

## Steps

### 1. Network

`Network` turns the clock tick into a deterministic bandwidth schedule \(b_k\) in kbps:

\[
b_k =
\begin{cases}
2400, & \text{tick} < 6, \\
600, & 6 \le \text{tick} < 14, \\
1100, & 14 \le \text{tick} < 22, \\
2400, & \text{tick} \ge 22.
\end{cases}
\]

The link slows in the middle of the run so the policy must react, then recovers so the buffer refills.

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

`Logger` appends one record per tick — tick, bandwidth, bitrate, buffer seconds, and the `stalling` flag — to a list carried in its state. In `play` the compiler orders `Decoder -> MediaSession -> Logger` because the buffer reads the fetched seconds and the logger reads the buffer.

## Result

What was run: the default 30-tick run, no random seed:

```bash
uv run python -m examples.video_player.video_player
```

![Adaptive-bitrate video player 30-tick run](../assets/examples/video_player/video_player.svg#only-light)
![Adaptive-bitrate video player 30-tick run](../assets/examples/video_player/video_player-dark.svg#only-dark)

Printed output:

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

figures written: docs/assets/examples/video_player/video_player.svg, docs/assets/examples/video_player/video_player-dark.svg, docs/assets/examples/video_player/video_player_graph.svg, docs/assets/examples/video_player/video_player_graph-dark.svg, docs/assets/examples/video_player/video_player.gif, docs/assets/examples/video_player/video_player-dark.gif
```

Only tick 21 takes `drop_quality`: the buffer entering tick 21 is 1.94 s (the value printed at tick 20), and at 2160 kbps with 1100 kbps of bandwidth the estimated time to empty is about 3.9 s, below the 4 s horizon. The bitrate drops to 1080 kbps for the same tick's `play` phase, where the link delivers about 1.02 s of video per second; the buffer rises from 1.94 s to 1.96 s at tick 21 and refills to 11.76 s by the end of the run.

## Run it

```bash
uv run python -m examples.video_player.video_player
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `30` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/video_player` | Directory for the figure, the structure graph and the animation. |

The default run regenerates `video_player.svg` (light and dark), `video_player_graph.svg` (light and dark), and `video_player.gif` (light and dark) in the output directory.

## Source code

??? example "examples/video_player/video_player.py"

    ```python
    --8<-- "examples/video_player/video_player.py"
    ```
