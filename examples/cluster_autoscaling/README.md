# Cluster Autoscaling With Admission Control

A computing cluster serves a time-varying request load through a closed feedback loop of admission control, join-the-shortest-queue balancing, bounded worker queues, a hysteretic monitor, an autoscaler and a load shedder.

Run from the repository root:

```bash
uv run python -m examples.cluster_autoscaling.cluster_autoscaling
```

The default run prints the compile status, the phase schedules and the totals of the controlled run and two baselines, and regenerates the result figure, the structure graph and the animation under `docs/assets/examples/cluster_autoscaling/`. See [the documentation page](../../docs/examples/cluster_autoscaling.md).
