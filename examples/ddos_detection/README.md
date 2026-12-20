# DDoS Detection and Mitigation

This example models a two-level DDoS detection and mitigation pipeline for
SDN-enabled mobile wireless networks as a `PhasedReactiveSystem`. Synthetic
flow statistics feed per-access-point features, a trained MLP detector, an LSTM
correlator over recent snapshots, a mitigation node with hold timers, and a
logger. The traffic node reacts to the mitigation actions of the previous tick,
so the same phase graph supports a closed-loop study and a trace-driven replay.

## What It Shows

- `TrafficModel` (`traffic`) generates benign load, flash crowds, handovers,
  and scripted coordinated attacks; it reads the previous tick's mitigation
  actions and rate-limits those APs.
- `FlowFeatures` (`flow_features`) normalises the eight per-AP features.
- `LocalDetector` (`local_detector`) applies a trained PyTorch MLP.
- `Correlator` (`correlator`) applies a trained PyTorch LSTM to recent
  snapshots and publishes a symmetric correlation matrix and Boolean `alarm`.
- `Mitigation` (`mitigation`) rate-limits flagged APs, holds a countermeasure
  for a few windows, and releases it when the AP is no longer flagged.
- `Logger` (`logger`) records features, decisions, actions, and ground truth.
- The phase graph is `measure -> detect -> correlate -> (If alarm: mitigate) ->
  log`, terminating each tick.
- `build_trace_system` replays a recorded `TrafficTrace` with the same phase
  graph and ignores mitigation in the traffic node.

## How To Run

```bash
uv run --group torch python -m examples.ddos_detection.ddos_detection
```

Optional arguments: `--steps` (default 400), `--seed` (default 42), `--output`
for the figure path, and `--weights` to save/load detector weights.

The default run trains the detectors on synthetic windows, prints compile
status and phase schedules, runs the closed-loop and open-loop scenarios, prints
detection and mitigation metrics, verifies trace replay, and writes
`docs/assets/examples/ddos_detection/ddos_detection.svg` and its dark twin
`docs/assets/examples/ddos_detection/ddos_detection-dark.svg`.
