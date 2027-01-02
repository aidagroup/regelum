# Instance Connections

Two accumulators each add their own constant source to their own running total; the ports are connected after the four node instances are created.

![Instance connection animation](../assets/examples/instance_connect/instance_connect.gif#only-light)
![Instance connection animation](../assets/examples/instance_connect/instance_connect-dark.gif#only-dark)

## What this example shows

A node class normally names the port it reads, as in `rg.src(NumberSource.State.value)`. With two `NumberSource` instances that reference matches two producers. Here the inputs are declared unconnected with a bare `rg.src()` and wired per instance with `rg.port(...).connect(...)`, so each `Accumulator` reads its own source and its own previous total. The example exercises post-instantiation connections and the input map the compiler resolves from them.

## Where it comes from

- The model and the wiring are written for this example. No external model or data is used.
- The language feature is described in [Post-instantiation connections](../concepts/nodes.md#post-instantiation-connections) and [What compilation resolves](../concepts/compilation.md#what-compilation-resolves).

## Structure

![Phase graph of the instance-connection example](../assets/examples/instance_connect/instance_connect_graph.svg#only-light)
![Phase graph of the instance-connection example](../assets/examples/instance_connect/instance_connect_graph-dark.svg#only-dark)

Every tick runs the single phase `accumulate` once and ends. All 4 compile checks are verified.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `accumulate` | `source_a`, `source_b`, `accumulator_a`, `accumulator_b` | Both sources publish their constants; each accumulator adds its source value to its previous total. |

## Steps

### 1. Nodes

`NumberSource` owns the state `value` and returns its constructor argument from `update`. `Accumulator` declares the inputs `value` and `total` as unconnected `rg.src()` and returns their sum as its new `total`.

### 2. Wiring

`build_system` creates `source_a = NumberSource(3)`, `source_b = NumberSource(7)` and two `Accumulator` instances, then connects them:

```python
rg.port(accumulator_a.Inputs.value).connect(source_a.State.value)
rg.port(accumulator_a.State.total).connect(accumulator_a.Inputs.total)
rg.port(source_b.State.value).connect(accumulator_b.Inputs.value)
rg.port(accumulator_b.Inputs.total).connect(accumulator_b.State.total)
```

A connection can be written from either end: the first and the last line start at the input, the two in the middle start at the state. With \(v_a = 3\), \(v_b = 7\) and \(a(0) = b(0) = 0\), the totals follow

\[
a(k) = a(k-1) + v_a, \qquad b(k) = b(k-1) + v_b.
\]

An accumulator reads its own `total` from the previous tick, so the only ordering constraints inside the phase are `source_a -> accumulator_a` and `source_b -> accumulator_b`.

### 3. Run

`run` steps the system once per tick and keeps the snapshot before and after every tick. `print_result` prints the resolved input map, the first and the last snapshot and the figure path.

## Result

What was run: the default 5-tick run, no random seed:

```bash
uv run python -m examples.instance_connect.instance_connect
```

![Instance connection run](../assets/examples/instance_connect/instance_connect.svg#only-light)
![Instance connection run](../assets/examples/instance_connect/instance_connect-dark.svg#only-dark)

```text
compile_ok = True, verified = True
phase schedules: accumulate=('source_a', 'source_b', 'accumulator_a', 'accumulator_b')
inputs: {'accumulator_a.value': 'source_a.value', 'accumulator_a.total': 'accumulator_a.total', 'accumulator_b.value': 'source_b.value', 'accumulator_b.total': 'accumulator_b.total'}
initial: {'source_a.value': 0, 'source_b.value': 0, 'accumulator_a.total': 0, 'accumulator_b.total': 0}
after 5 ticks: {'source_a.value': 3, 'source_b.value': 7, 'accumulator_a.total': 15, 'accumulator_b.total': 35}
figure = docs/assets/examples/instance_connect/instance_connect.svg
```

The `inputs` map shows that each accumulator reads its own source and its own state. After five ticks `accumulator_a.total` is \(15 = 5 \times 3\) and `accumulator_b.total` is \(35 = 5 \times 7\): the two instances of the same class stay independent.

## Run it

```bash
uv run python -m examples.instance_connect.instance_connect
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `5` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/instance_connect` | Where the result figure, the structure graph and the animation are written. |

The default run regenerates `instance_connect.svg`, `instance_connect_graph.svg` and `instance_connect.gif`, each with a dark twin, under the output directory.

## Source code

??? example "examples/instance_connect/instance_connect.py"

    ```python
    --8<-- "examples/instance_connect/instance_connect.py"
    ```
