# Instance Connections

Post-instantiation connections with `rg.port(...).connect(...)` for two
instances of each node class. Each `Accumulator` reads its own `NumberSource`
and its own previous total; after the default five ticks the totals are 15 and 35.

Run:

```bash
uv run python -m examples.instance_connect.instance_connect
```

Documentation: [Instance connections](../../docs/examples/instance_connect.md).
