# DDoS Detection and Mitigation in a Mobile Wireless SDN

A two-level DDoS detection and mitigation pipeline on synthetic flow statistics: per-access-point features, an MLP detector, an LSTM correlator behind an alarm guard, and a rate-limiting mitigation node.

![DDoS detection animation](../assets/examples/ddos_detection/ddos_detection.gif#only-light)
![DDoS detection animation](../assets/examples/ddos_detection/ddos_detection-dark.gif#only-dark)

## What this example shows

One tick is one observation window of one second. Each access point produces flow counters and a source-address histogram; a feature node normalises them, an MLP scores every access point, an LSTM correlator combines the recent snapshots and raises an alarm, and the mitigation node rate-limits the flagged access points. The traffic node reads the mitigation actions of the previous tick, closing the loop. A symbolic `If` / `Else` guard on the Boolean `alarm` selects the `mitigate` branch or the direct path to `log`, and the same phase graph also serves a trace-driven replay of the recorded traffic. The example exercises a guarded branch, a multi-node phase with a read-imposed schedule, previous-tick state feedback, and optional PyTorch inference inside nodes.

## Where it comes from

- I. Sharma, S. Agarwal, S. S. Jha, S. Chakravarty, "A Machine Learning Framework for DDoS Attack Detection in SDN-Enabled Mobile Wireless Networks", IEEE Access 14:65064-65089, 2026. [DOI 10.1109/ACCESS.2026.3688190](https://doi.org/10.1109/ACCESS.2026.3688190) - the two-level pipeline: flow statistics of every access point collected per window, a per-access-point MLP classifier, an LSTM that correlates the access points at the controller, and rate limiting as the mitigation action. The detection performance reported there is not reproduced here.
- Written for this example: the synthetic per-access-point traffic model, the feature normalisation, the sizes and training of the MLP and LSTM, the hold-timer mitigation rule, and the scripted attack and flash-crowd scenario. The traffic is synthetic, not a captured dataset; no packet-level simulator or external system is used.
- The training and evaluation helpers live in `examples/ddos_detection/traffic.py`; the node classes and phase graph live in `examples/ddos_detection/ddos_detection.py`.

## Structure

![Phase graph of DDoS detection](../assets/examples/ddos_detection/ddos_detection_graph.svg#only-light)
![Phase graph of DDoS detection](../assets/examples/ddos_detection/ddos_detection_graph-dark.svg#only-dark)

One tick measures traffic and features, detects, correlates, optionally mitigates, and logs; both `correlate` branches end in `log`. In schedule order:

| Phase | Nodes | What happens |
| --- | --- | --- |
| `measure` | `TrafficModel`, `FlowFeatures` | Generates (or replays) per-AP counters, labels and attack volumes using the previous mitigation actions; computes the normalised feature vector. |
| `detect` | `LocalDetector` | Applies the trained MLP: scores and Boolean flags per access point. |
| `correlate` | `Correlator` | Appends the snapshot, applies the trained LSTM, publishes the symmetric correlation matrix and raises `alarm`. |
| `mitigate` | `Mitigation` | Updates rate-limit actions and hold timers for the flagged access points. |
| `log` | `Logger` | Appends one `TickRecord` with features, scores, flags, correlation, alarm, actions, labels and attack volumes. |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `alarm` | `Correlator.State.alarm == True` | `mitigate` (then `log`) |
| `clear` | `Else` (`alarm == False`) | `log` |

The compiler reports `compile_ok = True, verified = True`; its phase schedules are `measure=('traffic', 'flow_features')`, `detect=('local_detector',)`, `correlate=('correlator',)`, `mitigate=('mitigation',)`, `log=('logger',)`. The `If` / `Else` guard is a verified partition over the Boolean `alarm`, the only intra-phase edge is `traffic -> flow_features` in `measure`, and the phase graph is acyclic, so every tick terminates.

## Steps

### 1. Traffic

`TrafficModel` produces per-access-point counters, source histograms, labels and attack volumes for the window. With `DEFAULT_N_AP = 6` and `WINDOW_SECONDS = 1` s:

- benign traffic follows a slow sinusoidal profile; mobile users move between access points with seed-driven handovers;
- the scripted scenario has a benign flash crowd on AP 5 during windows 185--215, attack 1 on APs 0, 1, 2 during windows 100--150, and attack 2 on APs 3, 4 during windows 250--300;
- a flash crowd has a high packet rate but normal flow length, SYN share and concentrated sources, while an attack has high packet rate, short flows, high new-flow and SYN shares and spread-out sources.

When mitigation acts on access point \(i\), the delivered traffic is scaled: 25% of attack traffic and 85% of benign traffic are kept (`RATE_LIMIT_ATTACK_KEEP`, `RATE_LIMIT_BENIGN_KEEP`), and demand is recorded before the limit. `TrafficModel` reads `Mitigation.State.actions` in `measure`, a phase before `mitigate`, so the actions of tick \(k\) act on tick \(k+1\). With a `TrafficTrace`, the node replays the recorded windows and ignores the actions.

`FlowFeatures` turns the counters of access point \(i\) into eight features:

\[
\begin{aligned}
x_{i,0} &= \frac{p_i}{\Delta T\,S_p}, &
x_{i,1} &= \frac{b_i}{\Delta T\,S_b}, &
x_{i,2} &= \frac{f_i}{S_f}, &
x_{i,3} &= \frac{n_i}{\Delta T\,S_n},\\
x_{i,4} &= \frac{p_i}{\max(f_i,10^{-9})\,S_{\mathrm{ppf}}}, &
x_{i,5} &= \frac{-\sum_{b=1}^{8} q_{ib}\log q_{ib}}{\log 8}, &
x_{i,6} &= \frac{s_i}{\max(f_i,10^{-9})}, &
x_{i,7} &= \frac{h_i}{\Delta T\,S_h},
\end{aligned}
\]

with \(p_i\) packets, \(b_i\) bytes, \(f_i\) flows, \(n_i\) new flows, \(s_i\) SYN flows, \(h_i\) handovers, and \(q_{ib}\) the normalised share in source bucket \(b\); the scales are \(S_p=8000\), \(S_b=10^6\), \(S_f=4000\), \(S_n=4000\), \(S_{\mathrm{ppf}}=50\), \(S_h=5\). `extract_features` is in `traffic.py`.

### 2. Detection

`MLPDetector` maps the 8-feature vector through \(8 \to 32 \to 16 \to 1\) with ReLU and a sigmoid. `LocalDetector` runs it under `torch.no_grad()` and publishes

\[
\text{score}_i = \sigma(\mathrm{MLP}(x_i)), \qquad
\text{flag}_i = \text{score}_i > 0.5 .
\]

`train_detectors` in `traffic.py` generates labelled synthetic windows with the same `traffic_step` and features, run open-loop (10 episodes of 110 windows), and trains the MLP with binary cross-entropy (Adam, learning rate \(10^{-2}\), 120 epochs) on CPU with `torch.set_num_threads(2)`. `--weights PATH` loads or saves the two state dictionaries.

### 3. Correlation

Each snapshot stacks the 8 features and the MLP score per access point, so one input step has \(6 \times 9 = 54\) values. `LSTMCorrelator` takes the last `HISTORY = 8` snapshots, runs an LSTM with hidden size 32, maps the last hidden state to per-AP embeddings of dimension 8, and forms the symmetric pairwise score

\[
c_{ij} = \sigma\left( s\,\frac{\langle e_i, e_j \rangle}{\sqrt{8}} + b \right), \qquad c_{ij} = c_{ji}, \qquad c_{ii} = 0 ,
\]

where \(s\) and \(b\) are learned scalars. Off-diagonal pairs are trained with binary cross-entropy to be 1 when both access points were under the same coordinated attack within the last `ALARM_MEMORY_WINDOWS = 6` windows (40 epochs, Adam learning rate \(5 \cdot 10^{-3}\), batch 64). `Correlator` keeps the recent snapshots in its state and sets

\[
\text{alarm} = \max_{i \ne j} c_{ij} > 0.5 .
\]

### 4. Mitigation

`Mitigation` runs only in the `mitigate` phase, which the alarm guard selects. An access point with \(\text{score}_i > 0.5\) gets action 1 and timer `HOLD_WINDOWS = 3`; on later invocations an unflagged access point decrements its timer and releases the rate limit at zero:

\[
\text{if flagged}_i:\quad a_i \leftarrow 1,\ t_i \leftarrow 3;
\qquad
\text{else}:\quad t_i \leftarrow \max(t_i-1, 0),\quad a_i \leftarrow \mathbf{1}[t_i > 0].
\]

The actions are state read by `TrafficModel` in the next window. With `mitigation_enabled=False`, the mitigation node outputs zeros and the traffic node ignores actions, giving the open-loop baseline.

### 5. Logging

`Logger` appends one `TickRecord` per window: tick, time, raw counters, source histogram, features, scores, flags, correlation matrix, largest off-diagonal correlation, alarm, actions, labels, delivered attack packets and demanded attack packets.

## Result

What was run: the default 400-window run with seed 42; the detectors were trained in the same run (no `--weights`):

```bash
uv run --group torch python -m examples.ddos_detection.ddos_detection
```

![DDoS detection closed-loop run](../assets/examples/ddos_detection/ddos_detection.svg#only-light)
![DDoS detection closed-loop run](../assets/examples/ddos_detection/ddos_detection-dark.svg#only-dark)

Printed output:

```text
compile_ok = True, verified = True
phase schedules: measure=('traffic', 'flow_features') | detect=('local_detector',) | correlate=('correlator',) | mitigate=('mitigation',) | log=('logger',)

windows = 400
per-AP detection (micro over AP-window decisions): precision=1.000, recall=1.000, F1=1.000, FP=0, FN=0
AP | precision | recall | F1 | positives | predictions
 0 | 1.000 | 1.000 | 1.000 |   50 |   50
 1 | 1.000 | 1.000 | 1.000 |   50 |   50
 2 | 1.000 | 1.000 | 1.000 |   50 |   50
 3 | 1.000 | 1.000 | 1.000 |   50 |   50
 4 | 1.000 | 1.000 | 1.000 |   50 |   50
 5 | 0.000 | 0.000 | 0.000 |    0 |    0
alarm windows = 108
attack 1 (APs (0, 1, 2), windows 100-150) detection delay = 0 windows
attack 2 (APs (3, 4), windows 250-300) detection delay = 1 windows
ticks through mitigate = 108, short path = 292
attack traffic delivered: closed loop = 120015 packets, open loop = 442458 packets, demand = 442458 packets
share of attack traffic removed by mitigation = 0.729

trace-driven compile_ok = True, verified = True, max feature replay error = 0.000e+00
figures written: docs/assets/examples/ddos_detection/ddos_detection.svg, docs/assets/examples/ddos_detection/ddos_detection-dark.svg, docs/assets/examples/ddos_detection/ddos_detection_graph.svg, docs/assets/examples/ddos_detection/ddos_detection_graph-dark.svg, docs/assets/examples/ddos_detection/ddos_detection.gif, docs/assets/examples/ddos_detection/ddos_detection-dark.gif
```

AP 5 is never attacked in this scenario, so its per-AP row has zero positives and predictions. The alarm detects the two attacks with zero and one window of delay and stays clear during the flash crowd; the closed-loop delivered attack volume falls from 442458 packets open-loop to 120015 packets with mitigation, a removed share of 0.729. The trace-driven replay reproduces the closed-loop features with zero error and the same phase graph.

## Run it

```bash
uv run --group torch python -m examples.ddos_detection.ddos_detection
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `400` | Number of observation windows. |
| `--seed` | `42` | Random seed for the traffic model and detector training. |
| `--output-dir` | `docs/assets/examples/ddos_detection` | Directory for the figure, the structure graph and the animation. |
| `--weights` | none | Optional path to load or save the MLP and LSTM state dictionaries. |

The default run trains the detectors on CPU if `--weights` is absent and regenerates `ddos_detection.svg` (light and dark), `ddos_detection_graph.svg` (light and dark), and `ddos_detection.gif` (light and dark) in the output directory.

## Source code

??? example "examples/ddos_detection/ddos_detection.py"

    ```python
    --8<-- "examples/ddos_detection/ddos_detection.py"
    ```
