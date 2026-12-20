# Instance Connections

This example shows how a system with several instances of the same node class
is wired. Two `NumberSource` instances publish different constant values and
two `Accumulator` instances add a source value to their own running total. The
nodes are instantiated first and their inputs are connected afterwards with
`rg.port(...).connect(...)`.

The example is in the collection because it addresses the multi-instance case:
a class-level reference such as `NumberSource.State.value` would match two
producers and be ambiguous. It shows the two explicit alternatives — an
instance-bound reference and a post-instantiation connection — and how the
compiled system keeps the two accumulators independent. See
[Inputs and state references](../concepts/nodes.md#inputs-and-state-references)
and
[Post-instantiation connections](../concepts/nodes.md#post-instantiation-connections).

## Model

There is one phase, `accumulate`. Two source instances publish constants:

\[
v_a = 3, \qquad v_b = 7.
\]

Two accumulator instances each add their source value to their own previous
total:

\[
a(k) = a(k-1) + v_a, \qquad b(k) = b(k-1) + v_b,
\qquad a(0) = b(0) = 0.
\]

After three ticks the totals are \(a(3) = 9\) and \(b(3) = 21\).

One detail worth noting is that `NumberSource.State.value` declares
`rg.var(init=0)`, while the constructor argument is stored on the node as
`self.value`. Before the first tick the snapshot therefore shows
`source_a.value = 0` and `source_b.value = 0`. The first tick runs `source_a`
and `source_b` before the accumulators in the same phase, so the accumulators
add 3 and 7 in that first tick and the sources then hold 3 and 7.

## Nodes

| Instance | Class | Phase | Role | State it owns |
| --- | --- | --- | --- | --- |
| `source_a` | `NumberSource` | `accumulate` | Publishes the constant `3`. | `value: int` (`init=0`) |
| `source_b` | `NumberSource` | `accumulate` | Publishes the constant `7`. | `value: int` (`init=0`) |
| `accumulator_a` | `Accumulator` | `accumulate` | Adds `source_a.value` to its own previous total. | `total: int` (`init=0`) |
| `accumulator_b` | `Accumulator` | `accumulate` | Adds `source_b.value` to its own previous total. | `total: int` (`init=0`) |

## Phase Graph

```mermaid
flowchart LR
    init([init]) --> accumulate["accumulate<br/>source_a + source_b + accumulator_a + accumulator_b"]
    accumulate --> done([⊥])

    classDef accumulate fill:#15803d22,stroke:#15803d,color:#111318
    class accumulate accumulate
```

## Node Graph

The solid edges carry the connections installed in `build_system`. The dashed
edges are each accumulator reading its own previous `total` state.

```mermaid
flowchart LR
    source_a["source_a"] -->|"value"| accumulator_a["accumulator_a"]
    source_b["source_b"] -->|"value"| accumulator_b["accumulator_b"]
    accumulator_a -.->|"total (previous tick)"| accumulator_a
    accumulator_b -.->|"total (previous tick)"| accumulator_b

    classDef accumulate fill:#15803d22,stroke:#15803d,color:#111318
    class source_a,source_b,accumulator_a,accumulator_b accumulate
```

## Key Code

Both node classes declare their ports without resolving a producer. In
`Accumulator`, `value` and `total` are bare `rg.src()` calls, which mean
"unconnected input; connect it later":

```python
class Accumulator(rg.Node):
    class Inputs(rg.NodeInputs):
        value: int = rg.src()
        total: int = rg.src()

    class State(rg.NodeState):
        total: int = rg.var(init=0)

    def update(self, inputs: Inputs) -> State:
        return self.State(total=inputs.total + inputs.value)
```

`NumberSource` takes a value and an optional explicit name, and forwards the
name to `Node` so the two instances keep distinct identities:

```python
class NumberSource(rg.Node):
    class State(rg.NodeState):
        value: int = rg.var(init=0)

    def __init__(self, value: int, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.value = value

    def update(self) -> State:
        return self.State(value=self.value)
```

The wiring happens after all four instances exist. `rg.port(...)` wraps an
input or a state port so `.connect(...)` can be called on it. Both directions
are used in this file: `input.connect(state)` for the first and fourth lines,
`state.connect(input)` for the second and third:

```python
def build_system() -> rg.PhasedReactiveSystem:
    source_a = NumberSource(3, name="source_a")
    source_b = NumberSource(7, name="source_b")
    accumulator_a = Accumulator(name="accumulator_a")
    accumulator_b = Accumulator(name="accumulator_b")

    rg.port(accumulator_a.Inputs.value).connect(source_a.State.value)
    rg.port(accumulator_a.State.total).connect(accumulator_a.Inputs.total)
    rg.port(source_b.State.value).connect(accumulator_b.Inputs.value)
    rg.port(accumulator_b.Inputs.total).connect(accumulator_b.State.total)
```

The connection target uses an instance-bound reference, `source_a.State.value`,
not the class-level `NumberSource.State.value`. The class-level form would match
both `source_a` and `source_b` and compilation would report an ambiguous
reference. The instance-bound form names exactly one port. The self-connections
`accumulator_a.State.total -> accumulator_a.Inputs.total` are ordinary
previous-tick reads encoded as connections to the node's own state port.

When to use which form:

| Form | Use when |
| --- | --- |
| `rg.src(Producer.State.x)` | There is exactly one producer instance of `Producer` in the compiled system. It is the shortest form. |
| `rg.src(producer_instance.State.x)` | There are several instances of the producer class and the producer is known when the consumer class or instance is defined. |
| `rg.port(input).connect(state)` or `rg.port(state).connect(input)` | Ports were declared unconnected (`rg.src()`) or the wiring depends on instances created after the classes; also the explicit way to disambiguate a class-level reference. One side must be an input and the other a state port; the direction does not matter. |
| `rg.src(lambda: ...)` | The referenced class or instance does not exist yet when the class body runs (forward reference or self-read). See [Lazy references](../concepts/nodes.md#lazy-references). |

## Compile Checks

Compilation resolves the four connections and checks that the nodes in
`accumulate` form an acyclic dependency graph:

- **C1.** The only intra-phase dependency edges are `source_a -> accumulator_a`
  and `source_b -> accumulator_b`. Both accumulators read their own `total`,
  which is state from the previous tick, not an intra-phase edge. The resolved
  schedule is `(source_a, source_b, accumulator_a, accumulator_b)`.
- **C3.** The single phase has one unconditional `Goto(rg.terminate)`, which is
  verified as a deterministic successor.
- **C2\*.** The phase graph is `accumulate -> terminate`, so it is acyclic.

The compile report for `build_system()` is:

```text
ok = True
verified = True
issues = ()
warnings = ()
not_verified = ()
checks = {'consistency': 'verified', 'C-time': 'verified', 'C3:accumulate': 'verified', 'C1:accumulate': 'verified'}
check_counts = {'verified': 4, 'not_verified': 0, 'failed': 0}
minimal_initial_state_vars = ('accumulator_a.total', 'accumulator_b.total')
state_vars_without_initial = ()
required_initial_state_vars = {'accumulator_a.total': ('accumulator_a.total',), 'accumulator_b.total': ('accumulator_b.total',)}
phase_schedules = {'accumulate': ('source_a', 'source_b', 'accumulator_a', 'accumulator_b')}
phase_dependency_edges = {'accumulate': (('source_a', 'accumulator_a'), ('source_b', 'accumulator_b'))}
```

The fully qualified names in `phase_schedules` and `inputs` show that each
class produced two distinct node identities.

## Run

```bash
uv run python -m examples.instance_connect.instance_connect
```

Output:

```text
inputs: {'accumulator_a.value': 'source_a.value', 'accumulator_a.total': 'accumulator_a.total', 'accumulator_b.value': 'source_b.value', 'accumulator_b.total': 'accumulator_b.total'}
initial: {'source_a.value': 0, 'source_b.value': 0, 'accumulator_a.total': 0, 'accumulator_b.total': 0}
after 3 ticks: {'source_a.value': 3, 'source_b.value': 7, 'accumulator_a.total': 9, 'accumulator_b.total': 21}
```

The `inputs` map is the resolved connection table from the compile report. It
shows that `accumulator_a.value` reads `source_a.value` while
`accumulator_b.value` reads `source_b.value`, and that each accumulator's
`total` input reads its own state.

## Figure

Totals of the two accumulators over five ticks, starting from the initial
snapshot and stepping the same `build_system()`. The phase graph shows the
single `accumulate` phase, and the panel shows the two running totals with the
reference levels `source_a` and `source_b`:

![Instance connection run](../assets/examples/instance_connect/instance_connect.svg#only-light)
![Instance connection run](../assets/examples/instance_connect/instance_connect-dark.svg#only-dark)

??? example "Full source: `examples/instance_connect/instance_connect.py`"

    ```python
    --8<-- "examples/instance_connect/instance_connect.py"
    ```
