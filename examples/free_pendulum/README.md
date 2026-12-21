# Free Pendulum

A damped rigid-rod pendulum swings without torque while an observer extracts its angle features and a logger records the motion.

The example is the smallest Regelum system with a continuous phase: `FreePendulum` is an `rg.ODENode` integrated in `plant`, and `Observer` and `Logger` run in `observe`. The compile report verifies 7 checks, and the default run writes the result figure, the phase graph and an animation GIF under `docs/assets/examples/free_pendulum/`.

Run it from the repository root:

```bash
uv run python -m examples.free_pendulum.free_pendulum
```

Documentation: [free pendulum](../../docs/examples/free_pendulum.md).
