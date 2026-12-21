# Instance Connections

This example wires two instances of each node class after construction with
`rg.port(...).connect(...)`: each `Accumulator` reads its own `NumberSource` and
its own previous total.

## What this example shows

Ports are declared unconnected with bare `rg.src()` and connected only after the
four node instances exist. A class-level reference such as
`NumberSource.State.value` would match two producers, so the wiring names each
instance explicitly. The example exercises post-instantiation connections and
shows that the two accumulators stay independent under the single phase
`accumulate` (C1 schedule, C3 unconditional transition, acyclic phase graph).

## Where it comes from

The model and wiring are written for this example to demonstrate the language
feature described in [Post-instantiation connections](../concepts/nodes.md#post-instantiation-connections)
and [What compilation resolves](../concepts/compilation.md#what-compilation-resolves).
No external model or data is used.

## Structure

![Phase graph of the instance-connection example](../assets/examples/instance_connect/instance_connect_graph.svg#only-light)
![Phase graph of the instance-connection example](../assets/examples/instance_connect/instance_connect_graph-dark.svg#only-dark)

One tick runs the single phase `accumulate` once, in the order fixed by the
resolved connections, then terminates.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `accumulate` | `source_a`, `source_b`, `accumulator_a`, `accumulator_b` | Both sources publish their constants; each accumulator adds its source value to its previous total. `Goto(rg.terminate)` ends the tick. |

## Steps

### 1. Nodes

`NumberSource` owns `value: int` (`init=0`) and returns its constructor argument
from `update`. `Accumulator` declares both inputs as unconnected `rg.src()` and
adds `inputs.value` to `inputs.total`.

### 2. Wiring

`build_system` creates `source_a = NumberSource(3)`, `source_b = NumberSource(7)`
and two `Accumulator` instances, then connects them:

```python
rg.port(accumulator_a.Inputs.value).connect(source_a.State.value)
rg.port(accumulator_a.State.total).connect(accumulator_a.Inputs.total)
rg.port(source_b.State.value).connect(accumulator_b.Inputs.value)
rg.port(accumulator_b.Inputs.total).connect(accumulator_b.State.total)
```

Each accumulator obeys

\[
a(k) = a(k-1) + v_a, \qquad b(k) = b(k-1) + v_b,
\qquad v_a = 3,\quad v_b = 7,\quad a(0) = b(0) = 0.
\]

The `State.total` connections are previous-tick reads, so they add no intra-phase
dependency edge. The compiler resolves the schedule to
`('source_a', 'source_b', 'accumulator_a', 'accumulator_b')` with edges
`source_a -> accumulator_a` and `source_b -> accumulator_b`.

### 3. Run

`main` builds the system, prints the compile summary and resolved input map,
steps the system, and saves the figure and the structure graph. `NumberSource`
initializes `value` to `0` in its state; the first tick runs the sources before
the accumulators, so the accumulators add 3 and 7 in that same tick.

## Result

Command:

```bash
uv run python -m examples.instance_connect.instance_connect
```

Default options: 5 steps, no randomness. The result figure shows the phase graph
and the two accumulator totals over ticks 0 to 5:

![Instance connection run](../assets/examples/instance_connect/instance_connect.svg#only-light)
![Instance connection run](../assets/examples/instance_connect/instance_connect-dark.svg#only-dark)

Printed output:

```text
compile_ok = True, verified = True
phase schedules: accumulate=('source_a', 'source_b', 'accumulator_a', 'accumulator_b')
inputs: {'accumulator_a.value': 'source_a.value', 'accumulator_a.total': 'accumulator_a.total', 'accumulator_b.value': 'source_b.value', 'accumulator_b.total': 'accumulator_b.total'}
initial: {'source_a.value': 0, 'source_b.value': 0, 'accumulator_a.total': 0, 'accumulator_b.total': 0}
after 3 ticks: {'source_a.value': 3, 'source_b.value': 7, 'accumulator_a.total': 9, 'accumulator_b.total': 21}
```

After three ticks `accumulator_a.total` is \(9 = 3 \times 3\) and
`accumulator_b.total` is \(21 = 3 \times 7\); the resolved `inputs` map shows each
accumulator reads its own source and its own state.

## Run it

```bash
uv run python -m examples.instance_connect.instance_connect
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `5` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/instance_connect` | Where the result figure and the structure graph are written. |

The default run regenerates the result figure and the structure graph (light
and dark); there is no animation for this language example.

## Source code

??? example "examples/instance_connect/instance_connect.py"

    ```python
    --8<-- "examples/instance_connect/instance_connect.py"
    ```
