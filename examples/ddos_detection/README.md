# DDoS Detection and Mitigation

A two-level DDoS detection and mitigation pipeline on synthetic flow statistics: per-access-point features, an MLP detector, an LSTM correlator behind an alarm guard, and a rate-limiting mitigation node.

Run from the repository root (the example needs the optional `torch` group):

```bash
uv run --group torch python -m examples.ddos_detection.ddos_detection
```

The default run trains the detectors on synthetic windows, prints the compile status and the closed-loop and open-loop metrics, verifies the trace replay, and regenerates the result figure, the structure graph and the animation under `docs/assets/examples/ddos_detection/`. See [the documentation page](../../docs/examples/ddos_detection.md).
