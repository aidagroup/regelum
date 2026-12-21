# Controlled Pendulum

A sampled PD controller swings a torque-driven rigid rod up from the hanging position and holds it upright.

The plant runs at `dt="0.01"` and the controller at `dt="0.05"`, so its torque is sampled and held between updates. The compile report verifies 7 checks, and the default run writes the result figure, the phase graph and an animation GIF under `docs/assets/examples/controlled_pendulum/`.

Run it from the repository root:

```bash
uv run python -m examples.controlled_pendulum.controlled_pendulum
```

Documentation: [controlled pendulum](../../docs/examples/controlled_pendulum.md).
