# Xcos Algebraic-Loop Resolution

This example reproduces a Scilab/Xcos-style direct-feedthrough feedback diagram
in Regelum. The diagram has a constant, a sum block, and a gain of \(-1\) in
feedback. Taken literally as instantaneous blocks, the sum and gain need each
other's current output in the same evaluation step. Regelum rejects that
one-phase declaration as a C1 phase dependency cycle and then compiles a
two-phase schedule that breaks the loop with a one-tick delay.

The example is in the collection because it is the block-diagram version of the
C1 check: an algebraic loop that a block-diagram solver cannot order is rejected
at compile time instead of producing an opaque runtime error. The two-phase
model is not an algebraic solver; it is an explicit delay in the feedback path.
See [What Regelum checks](../concepts/compilation.md#what-regelum-checks) and
[Phase declarations](../concepts/phases.md).

## Xcos Diagrams

The first screenshot is the literal diagram with the sum and gain in a
direct-feedthrough feedback loop:

![Literal algebraic loop in Scilab/Xcos](../assets/examples/xcos_loop_resolving/scilab_algebraic_loop.png){ width="620" }

The second screenshot is the conventional block-diagram repair with an explicit
delay-like block in the feedback path:

![Resolved Xcos diagram with a delay block](../assets/examples/xcos_loop_resolving/scilab_resolved.png){ width="420" }

## Equations

The instantaneous equations of the literal diagram are

\[
s = 1 + g, \qquad g = -s.
\]

Substituting gives \(s = 1 - s\), whose unique solution is

\[
s = 0.5, \qquad g = -0.5.
\]

The one-phase Regelum declaration tries to compute `Sum.total` from
`Gain.output` and `Gain.output` from `Sum.total` in the same phase, so the
compiler reports a cyclic phase dependency graph and refuses the model.

The accepted two-phase model computes the sum from the previous tick's gain
output and then the gain from the current sum:

\[
s_k = 1 + g_{k-1}, \qquad g_k = -s_k, \qquad g_{-1} = 0.
\]

With \(g_{-1} = 0\) this gives \(s_1 = 1\), \(g_1 = -1\), \(s_2 = 0\),
\(g_2 = 0\), \(s_3 = 1\), and so on. This is a **different system** from the
instantaneous equations: it has a one-tick delay in the feedback path and
oscillates forever between 1 and 0 instead of converging to
\(s = 0.5,\ g = -0.5\). The phase schedule resolves the scheduling cycle; it
does not solve the instantaneous equations.

The example contains no algebraic-node variant and no closed-form solver for
the instantaneous equations. Its code defines only `Constant`, `Sum`, `Gain`,
`Trash`, one rejected one-phase system, and one accepted two-phase system. The
delay model is the only compiled model in the example.

## Nodes

| Node | Phase in valid model | Role | State / configuration |
| --- | --- | --- | --- |
| `Constant` | `sum` | Publishes the constant input 1.0. | `constant: float = 1.0`; state `value: float` (`init` from `self.constant`) |
| `Sum` | `sum` | Adds the constant and the feedback signal. | state `total: float` (`init=0.0`); reads `Constant.State.value` and `Gain.State.output` |
| `Gain` | `gain` | Multiplies the sum by the gain \(-1\). | `gain: float = -1.0`; state `output: float` (`init=0.0`); reads `Sum.State.total` |
| `Trash` | `gain` | Records the last gain output and appends it to a list of samples. | state `last: float` (`init=0.0`), `samples: list[float]` (`init=list`); reads `Gain.State.output` and its own `samples` |

In the rejected literal model all four nodes are placed in the single phase
`literal-loop`.

## Phase Graphs

The literal one-phase model is rejected because inside `literal-loop` the
dependency graph contains the cycle `Sum -> Gain -> Sum`:

```mermaid
flowchart LR
    init([init]) --> literal["literal-loop<br/>Constant + Sum + Gain + Trash"] --> done([⊥])

    classDef bad fill:#dc262622,stroke:#dc2626,color:#111318
    class literal bad
```

```mermaid
flowchart LR
    Constant --> Sum
    Sum -->|"Sum.total"| Gain
    Gain -->|"Gain.output"| Sum
    Gain --> Trash

    classDef bad fill:#dc262622,stroke:#dc2626,color:#111318
    class Sum,Gain bad
```

The accepted model splits the nodes into two phases. `sum` runs `Constant` and
then `Sum`; `gain` runs `Gain` and then `Trash`:

```mermaid
flowchart LR
    init([init]) --> sum["sum<br/>Constant + Sum"]
    sum --> gain["gain<br/>Gain + Trash"]
    gain --> done([⊥])

    classDef sumPhase fill:#2f6fed22,stroke:#2f6fed,color:#111318
    classDef gainPhase fill:#15803d22,stroke:#15803d,color:#111318
    class sum sumPhase
    class gain gainPhase
```

Because `Gain` is not active in the `sum` phase, `Sum`'s feedback input
`Gain.State.output` is read from the state carried over from the previous tick.
In the `gain` phase, `Gain` runs before `Trash` because `Trash` reads
`Gain.State.output` in the same tick.

## Key Code

`Sum` reads the constant directly and declares the feedback read lazily because
`Gain` is defined later in the module:

```python
class Sum(rg.Node):
    class State(rg.NodeState):
        total: float = rg.var(init=0.0)

    def update(
        self,
        left: float = rg.src(Constant.State.value),
        feedback: float = rg.src(lambda: Gain.State.output),
    ) -> State:
        return self.State(total=left + feedback)
```

`Gain` reads `Sum.State.total` and multiplies it by `self.gain = -1.0`; `Trash`
reads the current `Gain.State.output` and appends it to a new list:

```python
class Gain(rg.Node):
    gain: float = -1.0

    class State(rg.NodeState):
        output: float = rg.var(init=0.0)

    def update(self, signal: float = rg.src(Sum.State.total)) -> State:
        return self.State(output=self.gain * signal)
```

```python
class Trash(rg.Node):
    class State(rg.NodeState):
        last: float = rg.var(init=0.0)
        samples: list[float] = rg.var(init=list)

    def update(
        self,
        value: float = rg.src(Gain.State.output),
        samples: list[float] = rg.src(lambda: Trash.State.samples),
    ) -> State:
        return self.State(last=value, samples=samples + [value])
```

The rejected literal system puts all four nodes in one phase:

```python
    rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "literal-loop",
                nodes=(Constant(), Sum(), Gain(), Trash()),
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            )
        ],
    )
```

The accepted system separates the two halves of the loop into phases `sum` and
`gain`:

```python
def build_system() -> rg.PhasedReactiveSystem:
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "sum",
                nodes=(Constant(), Sum()),
                transitions=(rg.Goto("gain"),),
                is_initial=True,
            ),
            rg.Phase(
                "gain",
                nodes=(Gain(), Trash()),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
    )
```

## Compile Checks

For the literal one-phase model:

- **C1 fails.** The dependency graph inside `literal-loop` has the cycle
  `Sum -> Gain -> Sum`, together with the non-cyclic edges `Constant -> Sum`
  and `Gain -> Trash`. The compiler reports:

  ```text
  literal-loop: C1 violation: phase dependency graph is cyclic (Constant->Sum, Gain->Sum, Gain->Trash, Sum->Gain)
  ```

- **C3 passes** for `literal-loop` because the phase has one unconditional
  `Goto(rg.terminate)`.
- Termination is moot because the model is rejected by C1 in strict mode.

For the accepted two-phase model:

- **C1 passes.** `sum` has the dependency edge `Constant -> Sum`; `gain` has
  the dependency edge `Gain -> Trash`. Neither phase has a cycle. The schedule
  is `sum: ('Constant', 'Sum')` and `gain: ('Gain', 'Trash')`.
- **C3 passes.** Each phase has one unconditional `Goto`.
- **C2\* passes.** The phase graph is acyclic:
  `sum -> gain -> terminate`.

The compile report printed by the valid `build_system()` is:

```text
ok = True
verified = True
issues = ()
warnings = ()
not_verified = ()
checks = {'consistency': 'verified', 'C-time': 'verified', 'C3:sum': 'verified', 'C1:sum': 'verified', 'C3:gain': 'verified', 'C1:gain': 'verified'}
check_counts = {'verified': 6, 'not_verified': 0, 'failed': 0}
minimal_initial_state_vars = ('Gain.output', 'Trash.samples')
state_vars_without_initial = ()
required_initial_state_vars = {'Gain.output': ('Sum.feedback',), 'Trash.samples': ('Trash.samples',)}
phase_schedules = {'sum': ('Constant', 'Sum'), 'gain': ('Gain', 'Trash')}
phase_dependency_edges = {'sum': (('Constant', 'Sum'),), 'gain': (('Gain', 'Trash'),)}
```

`Gain.output` is in `required_initial_state_vars` because `Sum` reads it in the
first phase before `Gain` has run for the first time; it has an initial value
`0.0`, which is the \(g_{-1} = 0\) initial condition of the recurrence.

## Run

```bash
uv run python -m examples.xcos_loop_resolving.rg_reproduce_scilab
```

Output:

```text
=== literal diagram ===
literal-loop: C1 violation: phase dependency graph is cyclic (Constant->Sum, Gain->Sum, Gain->Trash, Sum->Gain)

=== phase-scheduled feedback ===
compile ok = True, verified = True
tick 1: sum=1.0, gain=-1.0, trash=-1.0
tick 2: sum=0.0, gain=-0.0, trash=-0.0
tick 3: sum=1.0, gain=-1.0, trash=-1.0
tick 4: sum=0.0, gain=-0.0, trash=-0.0
tick 5: sum=1.0, gain=-1.0, trash=-1.0
```

The first ticks are:

| Tick | `Sum.total` \(= s_k\) | `Gain.output` \(= g_k\) | `Trash.last` |
| --- | --- | --- | --- |
| 1 | 1.0 | -1.0 | -1.0 |
| 2 | 0.0 | -0.0 | -0.0 |
| 3 | 1.0 | -1.0 | -1.0 |
| 4 | 0.0 | -0.0 | -0.0 |
| 5 | 1.0 | -1.0 | -1.0 |

The `-0.0` entries come from Python floating-point multiplication
`-1.0 * 0.0`. The values match the recurrence
\(s_k = 1 + g_{k-1}\), \(g_k = -s_k\) with \(g_{-1} = 0\).

## Figure

The figure below steps the valid system for ten ticks. The phase graph shows
the `sum -> gain` schedule; the upper panel shows `Sum.total` and `Gain.output`
and the lower panel shows the recorded `Trash.last`:

![Xcos phase-scheduled loop ticks](../assets/examples/xcos_loop_resolving/xcos_loop_resolving.svg#only-light)
![Xcos phase-scheduled loop ticks](../assets/examples/xcos_loop_resolving/xcos_loop_resolving-dark.svg#only-dark)

??? example "Full source: `examples/xcos_loop_resolving/rg_reproduce_scilab.py`"

    ```python
    --8<-- "examples/xcos_loop_resolving/rg_reproduce_scilab.py"
    ```
