# Compile Checks

Nine small systems isolate the compile checks C1, C3 and C2\*: each check is shown on a model that fails it and on a model that passes.

![Bounded loop animation](../assets/examples/compile_checks/compile_checks.gif#only-light)
![Bounded loop animation](../assets/examples/compile_checks/compile_checks-dark.gif#only-dark)

The animation runs one tick of the accepted system of `bounded_loop.py`: the counter grows by one in each phase and the tick ends when it reaches the threshold of 3.

## What this example shows

Each file isolates one structural compile check. C1 requires every phase to have
an acyclic node dependency graph, C3 requires the outgoing guards of a phase to
partition the state space, and C2\* bounds internal paths in cyclic phase
components. A failing model raises `CompileError` in strict mode; its module
catches the error, prints the diagnostic and exits with code 0.
`compile_report.ok` means there are no issues; `compile_report.verified`
additionally requires no `not_verified` entries.

| File | Check exercised | Verdict |
| --- | --- | --- |
| `bounded_loop.py` | C1, C3; C2\* vacuous (acyclic chain) | pass |
| `c1_violation.py` | C1 | fail |
| `c2star_cycle.py` | C2\* | verified (dead cycle), not verified (live cycle) |
| `c2star_split_writes.py` | C2\* | pass |
| `c3_c2star_checks.py` | C3 and C2\* | fail (C3), pass (C2\*) |
| `c3_violation.py` | C3 | fail |
| `complex_c3_partition.py` | C3 | pass (ok partition), fail (overlap) |
| `complex_safety_loop.py` | C1 | pass (phased loop), fail (coupled phase) |
| `unconditional_cycle.py` | C2\* | not verified |

## Where it comes from

- [Compile-time guarantees and their boundaries](../concepts/guarantees.md) -
  the definitions of the checks, their assumptions, the three check outcomes and
  the strictness rules.
- [Tick termination with C2\*(n)](../concepts/termination.md) - the path check
  on cyclic phase components, the stopping bound \(N_S\) and the meaning of
  `not_verified`.
- The nine systems are written for this example. No external model or data is
  used.

## Structure

The figure shows the accepted bounded-loop system of `bounded_loop.py` with
`max_steps=8`: an acyclic chain of phases with two guards per phase.

![Phase graph of the bounded-loop compile check](../assets/examples/compile_checks/compile_checks_graph.svg#only-light)
![Phase graph of the bounded-loop compile check](../assets/examples/compile_checks/compile_checks_graph-dark.svg#only-dark)

Every tick starts in `step_0`; each phase runs `Accumulator` once and then either
ends the tick or continues to the next phase. All 18 compile checks are verified.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `step_0` | `Accumulator` | Initial phase; `early-exit` terminates, `continue` goes to `step_1`. |
| `step_1` .. `step_6` | `Accumulator` | Same body; `continue` goes to the next `step_i`. |
| `step_7` | `Accumulator` | Last phase; both `early-exit` and `continue` go to `terminate`. |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `early-exit` | `Accumulator.counter >= threshold` | `terminate` |
| `continue` | `Accumulator.counter < threshold` | next `step_i`, or `terminate` on `step_7` |

## Steps

### 1. C1: acyclic phase dependency graph

Failing example: `c1_violation.py` puts `First` and `Second` in the phase
`coupled`; `First` reads `Second.State.b` and `Second` reads `First.State.a`, so
no schedule exists. The compiler prints:

```text
coupled: C1 violation: phase dependency graph is cyclic (First->Second, Second->First)
```

`complex_safety_loop.py` has the same failure on a larger loop: its coupled
phase mixes `SensorFusion`, `Supervisor` and `Plant`:

```text
bad-coupled-control: C1 violation: phase dependency graph is cyclic (Plant->SensorFusion, SensorFusion->Supervisor, Supervisor->Plant)
```

Fixed example: `complex_safety_loop.py` (`build_ok_system`) splits the loop into
`sense -> decide -> apply` or `alarm`, carrying the feedback across ticks:

```text
compile_ok = True, verified = True
phase schedules: sense=('SensorFusion',) | decide=('Supervisor', 'SafetyMonitor') | apply=('Plant', 'TraceLogger') | alarm=('Alarm', 'TraceLogger')
```

### 2. C3: unique and exhaustive guards

Failing example: `c3_violation.py` declares two identical `If` guards in phase
`phi`; the compiler returns a witness state:

```text
phi: C3 violation: transitions 'if' and 'if' overlap at state {'X.x': 'False'}
```

`complex_c3_partition.py` (`build_bad_overlap_system`) shows overlapping guards
over three boolean variables:

```text
diagnose: C3 violation: transitions 'fault' and 'degraded-or-override' overlap at state {'Diagnostics.degraded': 'True', 'Diagnostics.fault': 'True', 'Diagnostics.operator_override': 'False'}
```

Fixed example: `complex_c3_partition.py` (`build_ok_system`) uses three disjoint
and exhaustive guards `hard-fault`, `degraded-or-override` and `normal`; it
compiles verified:

```text
compile_ok = True, verified = True
phase schedules: diagnose=('Diagnostics',) | normal=('NormalMode',) | degraded=('DegradedMode',) | shutdown=('ShutdownMode',)
```

`c3_c2star_checks.py` prints the same C3 violation for `build_c3_violation()`
and then the outcome of the C2\* check of an accepted cycle:

```text
verified = True
C2*:{0, 1} = verified
```

### 3. C2\*: bounded internal paths in cyclic components

Failing example: `unconditional_cycle.py` has two empty phases `a <-> b`. The
component `{a, b}` has no writable guard variables, so \(N_S = 2 \times 1 = 2\);
the C2\* check reports `not_verified` (no issue, `ok=True, verified=False`):

```text
SCC {a, b}: C2*: path of length N_S=2 exists in the declared-interface abstraction; termination not certified
```

`c2star_cycle.py` (`build_live_cycle_system`) has the same outcome at
\(N_S = 2 \times 2 = 4\) because both phases may write `Mode.flag`:

```text
live cycle: compile=True, verified=False
SCC {a, b}: C2*: path of length N_S=4 exists in the declared-interface abstraction; termination not certified
```

Fixed examples: `c2star_cycle.py` (`build_dead_cycle_system`) owns `Mode.flag`
only in phase `a`, so the return guard from `b` to `a` is dead; it is accepted:

```text
dead cycle: compile=True, verified=True
compile_ok = True, verified = True
phase schedules: a=('Mode',) | b=()
```

`c2star_split_writes.py` writes `X.x` in `phi0` and `Y.y` in `phi1`; the cycle
is dead after one traversal, and the C2\* check of the component verifies it:

```text
compile_ok = True, verified = True
phase schedules: phi0=('X',) | phi1=('Y',)
verified = True
C2*:{phi0, phi1} = verified
```

`bounded_loop.py` avoids the cyclic check entirely by unrolling the loop into
the acyclic chain of phases shown in the Structure section.

## Result

What was run: the default run of `bounded_loop.py`, one tick of each of its two
cases, no random seed. The first case (`max_steps=8, threshold=3`) leaves the
chain early; the second (`max_steps=4, threshold=999`) runs the whole chain:

```bash
uv run python -m examples.compile_checks.bounded_loop
```

![Bounded loop counter per executed phase](../assets/examples/compile_checks/compile_checks.svg#only-light)
![Bounded loop counter per executed phase](../assets/examples/compile_checks/compile_checks-dark.svg#only-dark)

```text
=== bounded loop, max_steps=8, threshold=3 ===
compile_ok = True, verified = True
phase schedules: step_0=('Accumulator',) | step_1=('Accumulator',) | step_2=('Accumulator',) | step_3=('Accumulator',) | step_4=('Accumulator',) | step_5=('Accumulator',) | step_6=('Accumulator',) | step_7=('Accumulator',)
issues = 0
trace      = step_0 -> step_1 -> step_2 -> stop
final c    = 3
steps run  = 3, early exit = True

=== bounded loop, max_steps=4, threshold=999 ===
compile_ok = True, verified = True
phase schedules: step_0=('Accumulator',) | step_1=('Accumulator',) | step_2=('Accumulator',) | step_3=('Accumulator',)
issues = 0
trace      = step_0 -> step_1 -> step_2 -> step_3 -> stop
final c    = 4
steps run  = 4, early exit = False

figure = docs/assets/examples/compile_checks/compile_checks.svg
```

Both systems compile verified. The first ends its tick at the threshold after
three phases; the second runs all four phases of its chain. The diagnostics
quoted in the Steps section are the output of the other eight modules.

## Run it

```bash
uv run python -m examples.compile_checks.bounded_loop
```

Other check modules run the same way:

```bash
uv run python -m examples.compile_checks.<module>
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--output-dir` | `docs/assets/examples/compile_checks` | Where the result figure, the structure graph and the animation are written (`bounded_loop.py` only). |

Only `bounded_loop.py` defines options. Its default run regenerates
`compile_checks.svg`, `compile_checks_graph.svg` and `compile_checks.gif`, each
with a dark twin, under the output directory.

## Source code

The other modules are small and listed in the table at the top under
`examples/compile_checks/`. The module that produces the figure and the graph:

??? example "examples/compile_checks/bounded_loop.py"

    ```python
    --8<-- "examples/compile_checks/bounded_loop.py"
    ```
