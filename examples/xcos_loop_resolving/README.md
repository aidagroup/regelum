# Xcos Algebraic-Loop Resolution

The literal Xcos feedback loop (constant + sum + gain -1) is rejected as a C1
phase dependency cycle; splitting it into `sum` and `gain` phases resolves the
loop with a one-tick delay, the role a delay block plays in the Xcos diagram.

Run:

```bash
uv run python -m examples.xcos_loop_resolving.xcos_loop_resolving
```

Documentation: [Xcos algebraic-loop resolution](../../docs/examples/xcos_loop_resolving.md).
