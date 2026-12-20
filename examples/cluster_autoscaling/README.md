# Cluster Autoscaling With Admission Control

This example models a computing cluster under a time-varying request load as
a discrete closed-loop Regelum system. One tick is one observation window. A
periodic source, an admission controller, a join-the-shortest-queue balancer,
a pool of workers with bounded queues and start-up delays, a monitor with
hysteresis flags, an autoscaler, and a load shedder are all separate nodes with
explicit state ownership.

Regelum compiles the phase graph before simulation: it derives the node order
inside each phase from declared reads (C1), checks the symbolic branch chain
with Z3 so exactly one control branch is selected in every window (C3), and
certifies that every tick terminates because the phase graph is acyclic (C2*).
The run compares the controlled cluster against a fixed four-worker cluster and
against autoscaling without load shedding.

Documentation: [cluster autoscaling walkthrough](../../docs/examples/cluster_autoscaling.md).

## What It Shows

- `RequestSource` generates a periodic arrival rate with a scripted surge and
  peak, plus seeded Poisson noise.
- `AdmissionControl` admits a fraction of arrivals and counts shed requests.
- `LoadBalancer` assigns admitted requests to the previously active workers
  using join-the-shortest-queue.
- `Workers` serves bounded queues with stochastic service and a start-up delay
  for new workers.
- `Monitor` computes aggregates and publishes the symbolic Boolean flags
  `overloaded`, `saturated`, and `underloaded`.
- `Autoscaler` and `OverloadController` act in the `scale_out`, `scale_in`,
  `shed_load`, and `relax` phases, affecting later windows through state.
- `Logger` records one sample per window for the console summary and the figure.

## What It Displays

The script prints compile status, resolved phase schedules, branch counts, and
traffic and queue totals for the controlled run, the static baseline, and the
autoscaling-only baseline. With `--output` it writes a four-panel figure of the
arrival rate, capacity, queues, workers, admitted fraction, drops, and branch
windows.

Run it from the repository root:

```bash
uv run python -m examples.cluster_autoscaling.cluster_autoscaling
```

Save the figure to a custom path:

```bash
uv run python -m examples.cluster_autoscaling.cluster_autoscaling \
  --output artifacts/cluster_autoscaling.svg
```
