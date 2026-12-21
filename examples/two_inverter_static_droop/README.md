# Two Inverter Static Droop Control

A three-phase microgrid with a master voltage-forming inverter on a static direct droop controller and a slave PLL-based inverse droop inverter, sharing an AC bus and a switched load resistance.

Run from the repository root:

```bash
uv run python -m examples.two_inverter_static_droop.two_inverter_static_droop
```

The default 2000-tick run prints the compile status, the droop frequency at the end of every load segment and the largest capacitor voltage, and regenerates the result figure, the structure graph and the animation under `docs/assets/examples/two_inverter_static_droop/`. See [the documentation page](../../docs/examples/two_inverter_static_droop.md).
