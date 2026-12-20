# Compile Checks

This folder contains small scripts whose main output is the compile report.
Some scripts are valid systems; others are deliberately invalid and show the
diagnostic that Regelum produces when a structural property fails. The scripts
are written to be read in isolation: each one isolates one condition and prints
either the compile status or the exact issue.

Regelum checks three structural conditions before running a system:

- **C1** — inside every phase, the graph of active nodes connected by state
  reads must be acyclic, so the phase has a topological schedule.
- **C3** — for every phase, the outgoing transition guards must form a
  partition of the relevant state space: no two guards may overlap and no state
  may leave all guards false, so exactly one next phase (or `terminate`) is
  selected.
- **C2\*** — for cyclic strongly connected components of the phase graph, a
  bounded internal path of length \(N_S\) must be unsatisfiable in the
  declared-interface abstraction. An acyclic phase graph passes directly. A
  cyclic component that is proved dead is accepted; an uncertified component is
  recorded as `not_verified`, not as a compile issue, and default strict mode
  still refuses to build the system.

The formal definitions and guarantees are in
[What Regelum checks](../concepts/compilation.md#what-regelum-checks),
[Tick termination with C2\*(n)](../concepts/termination.md), and
[Compile-time guarantees and their boundaries](../concepts/guarantees.md).
In short, `compile_report.ok` means there are no issues (no C1/C3 failure),
while `compile_report.verified` also requires `not_verified` to be empty; the
default strict constructor raises `CompileError` for either, as described in
[Strictness](../concepts/guarantees.md#strictness).

## Summary

| Script | Condition exercised | Outcome |
| --- | --- | --- |
| `bounded_loop.py` | C1/C3 on an unrolled bounded loop; acyclic graph, no C2\* search needed | Accepted: `compile ok = True, verified = True`; early exit after 3 phases and cap after 4 |
| `c1_violation.py` | C1 | Rejected: `CompileError` with cyclic phase dependency graph |
| `c2star_cycle.py` | C2\* | Dead cycle accepted (`verified=True`); live cycle rejected (`ok=True, verified=False`, `not_verified` path length \(N_S=4\)) |
| `c2star_split_writes.py` | C2\* | Accepted: `compile ok = True, verified = True`; cycle is dead after one traversal |
| `c3_c2star_checks.py` | C3 and C2\* | First system rejected for overlapping guards; second accepted for C2\* |
| `c3_violation.py` | C3 | Rejected: `CompileError` with overlapping guards |
| `complex_c3_partition.py` | C3 | Exhaustive disjoint partition accepted; overlapping partition rejected with a witness state |
| `complex_safety_loop.py` | C1 | Valid sense/decide/apply/alarm loop accepted and runs 3 ticks; coupled control phase rejected for C1 |
| `unconditional_cycle.py` | C2\* (unconditional cycle) | Rejected: `CompileError` with `not_verified` path length \(N_S=2\) |

Run one script with:

```bash
uv run python -m examples.compile_checks.<script>
```

---

## `bounded_loop.py`

### What the system is

The script unrolls a bounded conditional loop of length `max_steps` into a
linear chain of phases `step_0`, `step_1`, ..., `step_{N-1}`. Every phase runs
the same `Accumulator` node instance, which adds `step_size` to its own counter.
Each phase evaluates the same symbolic guard
`early_exit = rg.V("Accumulator.counter") >= threshold`:

- if `early_exit` is true, the transition terminates the tick;
- if `~early_exit` is true, the transition goes to the next phase; on the last
  phase `next_target` is `rg.terminate`, which ends the tick as well.

```mermaid
flowchart LR
    init([init]) --> step_0
    step_0 -->|"early exit"| done([⊥])
    step_0 -->|"not early exit"| step_1
    step_1 -->|"early exit"| done
    step_1 -->|"not early exit"| step_2
    step_2 -->|"early exit"| done
    step_2 -->|"not early exit"| step_3
    step_3 -->|"early exit"| done
    step_3 -->|"not early exit"| step_4
    step_4 -->|"early exit"| done
    step_4 -->|"not early exit"| step_5
    step_5 -->|"early exit"| done
    step_5 -->|"not early exit"| step_6
    step_6 -->|"early exit"| done
    step_6 -->|"not early exit"| step_7
    step_7 -->|"early exit"| done
    step_7 -->|"not early exit"| done

    classDef step fill:#2f6fed22,stroke:#2f6fed,color:#111318
    class step_0,step_1,step_2,step_3,step_4,step_5,step_6,step_7 step
```

### Condition exercised

C1 is trivial because each phase has one node. C3 checks the two guards
`early_exit` and `~early_exit` in every phase: they are symbolic, disjoint, and
exhaustive for any integer counter, so each phase has exactly one successor.
C2\* is vacuous because the phase graph is acyclic: the maximum number of phases
in a tick is bounded by the chain length `max_steps`, purely from graph
topology. The node update body increments the counter, but the termination
guarantee does not inspect that body; see
[How the SMT formula works](../concepts/termination.md#how-the-smt-formula-works).

The script demonstrates two runs:

- `max_steps=8, threshold=3`: early exit dominates; the tick runs
  `step_0 -> step_1 -> step_2` and stops with counter 3.
- `max_steps=4, threshold=999`: the threshold is never reached; the chain cap
  dominates and the tick runs `step_0 -> step_1 -> step_2 -> step_3` with
  counter 4.

### Outcome

Both systems compile in strict mode with `ok=True` and `verified=True`. The
8-step system has 18 verified checks (consistency, C-time, and C1/C3 for each of
the 8 phases).

### Real output

```text
=== bounded loop, max_steps=8, threshold=3 ===
compile ok = True, verified = True, issues = 0
trace      = step_0 -> step_1 -> step_2 -> stop
final c    = 3
steps run  = 3  (early exit at threshold=3)

=== bounded loop, max_steps=4, threshold=999 (cap dominates) ===
compile ok = True, verified = True
trace      = step_0 -> step_1 -> step_2 -> step_3 -> stop
final c    = 4
steps run  = 4  (no early exit, cap = 4)
```

The figure shows the unrolled phase chain and the counter after each executed
phase for both runs.

![Bounded loop counter per executed phase](../assets/examples/compile_checks/bounded_loop.svg#only-light)
![Bounded loop counter per executed phase](../assets/examples/compile_checks/bounded_loop-dark.svg#only-dark)

### Lesson

A bounded loop is made structurally terminating by unrolling it into an acyclic
phase chain. The cap on the number of iterations comes from the graph topology,
independent of the node semantics. Putting a counter increment inside a cyclic
phase graph would not be certified by C2\*, because the checker does not execute
or reason about `update` bodies.

??? example "Full source: `examples/compile_checks/bounded_loop.py`"

    ```python
    --8<-- "examples/compile_checks/bounded_loop.py"
    ```

---

## `c1_violation.py`

### What the system is

Two nodes, `First` and `Second`, read each other's current state in one phase:

```python
class First(rg.Node):
    class Inputs(rg.NodeInputs):
        b: float = rg.src("Second.State.b")

class Second(rg.Node):
    class Inputs(rg.NodeInputs):
        a: float = rg.src(First.State.a)
```

Both are placed in the single phase `coupled`, which terminates immediately:

```mermaid
flowchart LR
    init([init]) --> coupled["coupled<br/>First + Second"] --> done([⊥])

    classDef bad fill:#dc262622,stroke:#dc2626,color:#111318
    class coupled bad
```

Inside `coupled`, `First` reads `Second.b` and `Second` reads `First.a`, giving
a two-node cycle in the phase dependency graph.

### Condition exercised

C1 requires the active nodes of a phase to be topologically orderable from the
read relation. This phase has the cycle `First -> Second -> First`, so no
schedule exists.

### Outcome

Rejected in strict mode with `CompileError`. The script catches the exception
and prints the issue; the process still exits with status 0.

### Real output

```text
coupled: C1 violation: phase dependency graph is cyclic (First->Second, Second->First)
```

### Lesson

An instantaneous mutual dependency cannot be scheduled inside one phase. The
model must either split the two computations across phases so one reads the
previous tick's value, or redesign the nodes so the read graph is acyclic. The
diagnostic lists the dependency cycle that failed.

??? example "Full source: `examples/compile_checks/c1_violation.py`"

    ```python
    --8<-- "examples/compile_checks/c1_violation.py"
    ```

---

## `c2star_cycle.py`

### What the system is

The script builds two variants of a two-phase system with a cycle between phases
`a` and `b`, both using a boolean state `Mode.flag` initialized to `False`.

- **Dead cycle.** `Mode` is only active in phase `a`; phase `b` has no nodes.
  Phase `a` goes to `b` if `flag` is true, else terminates. Phase `b` goes back
  to `a` if `~flag`, else terminates. Because `b` cannot write `flag`, after
  `a -> b` the flag is true and the guard `~flag` that returns to `a` is false.

  ```mermaid
  flowchart LR
      init([init]) --> a["a<br/>Mode writes flag"]
      a -->|"flag"| b["b<br/>no nodes"]
      a -->|"not flag"| done([⊥])
      b -->|"not flag"| a
      b -->|"flag"| done

      classDef phase fill:#2f6fed22,stroke:#2f6fed,color:#111318
      class a,b phase
  ```

- **Live cycle.** Both phases `a` and `b` contain the `Mode` instance, so each
  phase can write `flag`. Phase `a` goes to `b` if `flag`, else terminates;
  phase `b` goes to `a` if `flag`, else terminates. Under the compile-time
  abstraction each phase may assign any boolean value to `flag`, so a path can
  keep the guard true.

  ```mermaid
  flowchart LR
      init([init]) --> a["a<br/>Mode writes flag"]
      a -->|"flag"| b["b<br/>Mode writes flag"]
      a -->|"not flag"| done([⊥])
      b -->|"flag"| a
      b -->|"not flag"| done

      classDef phase fill:#2f6fed22,stroke:#2f6fed,color:#111318
      class a,b phase
  ```

### Condition exercised

C2\* for the SCC `{a, b}`. Both components contain two phases and have one
writable guard variable `R_S = ['Mode.flag']` with a Boolean domain, so the
finite stopping bound is \(N_S = 2 \times 2 = 4\).

- In the dead system, the observed write ownership blocks the return edge; no
  long internal path exists, so the component is certified and marked
  `verified`.
- In the live system, the declared-interface abstraction admits a path of
  length 4 inside the SCC: every traversal can choose `flag = True`, so C2\*
  reports `not_verified` with the bound witness. This is not a compile issue
  (`issues=()`), but strict mode rejects the unverified system.

### Outcome

Dead cycle: accepted with `ok=True, verified=True`. Live cycle: rejected in
strict mode (`CompileError`) with `ok=True, verified=False` and one
`not_verified` entry.

### Real output

```text
dead cycle: compile=True, verified=True
live cycle: compile=True, verified=False
SCC {a, b}: C2*: path of length N_S=4 exists in the declared-interface abstraction; termination not certified
```

### Lesson

A syntactic cycle is not automatically a nonterminating tick, and `ok=True`
does not mean the system is accepted in strict mode. The differential is which
phases own the state read by internal guards. When the phase that can break the
cycle owns the relevant state, the SCC can be certified; when every phase in
the SCC can keep the guard true, C2\* cannot certify termination and strict
compilation refuses the system. See
[Understand the result](../concepts/termination.md#understand-the-result).

??? example "Full source: `examples/compile_checks/c2star_cycle.py`"

    ```python
    --8<-- "examples/compile_checks/c2star_cycle.py"
    ```

---

## `c2star_split_writes.py`

### What the system is

Two phases with two different state variables:

- `phi0` runs `X`, which sets `X.x` to a seeded Bernoulli draw with probability
  `p_x` (default 0.5); under the compile-time abstraction `x` may become any
  Boolean.
- `phi1` runs `Y`, which sets `Y.y` to a seeded Bernoulli draw with probability
  `p_y` (default 0.5) and a seed derived from `seed + 1`.

The guards use both variables:

```python
            rg.Phase(
                "phi0",
                nodes=(X(),),
                transitions=(
                    rg.If(~rg.V(X.State.x) & ~rg.V(Y.State.y), "phi1"),
                    rg.Else(rg.terminate),
                ),
                is_initial=True,
            ),
            rg.Phase(
                "phi1",
                nodes=(Y(),),
                transitions=(
                    rg.If(~rg.V(X.State.x) & rg.V(Y.State.y), "phi0"),
                    rg.Else(rg.terminate),
                ),
            ),
```

```mermaid
flowchart LR
    init([init]) --> phi0["phi0<br/>X writes x"]
    phi0 -->|"not x and not y"| phi1["phi1<br/>Y writes y"]
    phi0 -->|"Else"| done([⊥])
    phi1 -->|"not x and y"| phi0
    phi1 -->|"Else"| done

    classDef phase fill:#2f6fed22,stroke:#2f6fed,color:#111318
    class phi0,phi1 phase
```

### Condition exercised

C2\* for the two-phase SCC `{phi0, phi1}`. The cycle `phi0 -> phi1 -> phi0`
exists. After `phi1` writes `y`, the return guard to `phi0` requires `y = True`.
Once inside `phi0`, `x` may be written arbitrarily, but `phi0` does not write
`y`, so `y` stays `True`. The `phi0 -> phi1` guard requires `~y`, which is now
false, so no second traversal is possible. The cycle is dead after one
traversal; the longest internal path has two transitions, and the checker
certifies the component.

### Outcome

Accepted in strict mode with `compile ok = True, verified = True`.

### Real output

```text
compile ok = True, verified = True
C2* status = pass
cycle phi0 -> phi1 -> phi0 is dead after one traversal
```

The last two lines are printed by the script itself; the first line is the
compile report's `ok` and `verified` flags.

### Lesson

C2\* keeps cyclic phase graphs whose loops are provably dead because writes to
different state variables prevent re-entry. The relevant question is not
whether a cycle exists in the graph, but whether the declared ownership and
guards permit an internal path of length \(N_S\). See the matching example in
[Tick termination](../concepts/termination.md#example-a-cyclic-graph-that-passes).

??? example "Full source: `examples/compile_checks/c2star_split_writes.py`"

    ```python
    --8<-- "examples/compile_checks/c2star_split_writes.py"
    ```

---

## `c3_c2star_checks.py`

### What the system is

The script builds two separate systems in one process:

1. `build_c3_violation()` has one phase `phi` with node `X` (`State.x: bool`,
   `init=False`) and two identical transitions
   `rg.If(~rg.V(X.State.x), rg.terminate)`. The names of both transitions default
   to `"if"`.

   ```mermaid
   flowchart LR
       init([init]) --> phi["phi<br/>X"]
       phi -->|"if not x (transition 1)"| done([⊥])
       phi -->|"if not x (transition 2)"| done

       classDef bad fill:#dc262622,stroke:#dc2626,color:#111318
       class phi bad
   ```

2. `build_c2star_system()` is the split-write cycle from the previous section,
   with phase names `0` and `1` instead of `phi0` and `phi1`: phase `0` runs
   `X`, phase `1` runs `Y`, and the guards are
   `~x & ~y -> 1`, `Else terminate` in phase `0`, and
   `~x & y -> 0`, `Else terminate` in phase `1`.

   ```mermaid
   flowchart LR
       init([init]) --> p0["0<br/>X writes x"]
       p0 -->|"not x and not y"| p1["1<br/>Y writes y"]
       p0 -->|"Else"| done([⊥])
       p1 -->|"not x and y"| p0
       p1 -->|"Else"| done

       classDef phase fill:#2f6fed22,stroke:#2f6fed,color:#111318
       class p0,p1 phase
   ```

### Condition exercised

- The first system exercises C3: the two symbolic guards `~X.x` and `~X.x`
  overlap whenever `x = False`. Z3 produces the witness state
  `{'X.x': 'False'}` and the phase check fails. (The diagnostic names the two
  transitions by their default kind `'if'`; their explicit `name` labels are not
  set in this script.)
- The second system exercises C2\*: it is a cyclic phase graph certified as dead
  after one traversal, as in `c2star_split_writes.py`.

### Outcome

The overlapping-guard system raises `CompileError`; the script catches it and
prints the first issue. The split-write system compiles with
`ok=True, verified=True`.

### Real output

```text
phi: C3 violation: transitions 'if' and 'if' overlap at state {'X.x': 'False'}
compile ok = True, verified = True
C2* status = pass
```

### Lesson

C3 finds concrete witness states where the outgoing guards fail to partition the
state space. Giving transitions explicit names (`name=...`) makes the diagnostic
readable when several guards belong to one chain. The contrast with the second
system shows that a C3 rejection and a C2\* acceptance are independent checks on
different properties.

??? example "Full source: `examples/compile_checks/c3_c2star_checks.py`"

    ```python
    --8<-- "examples/compile_checks/c3_c2star_checks.py"
    ```

---

## `c3_violation.py`

### What the system is

One phase `phi` with node `X` (`State.x: bool`, `init=False`) and two identical
transitions:

```python
            rg.Phase(
                "phi",
                nodes=(X(),),
                transitions=(
                    rg.If(~rg.V(X.State.x), rg.terminate),
                    rg.If(~rg.V(X.State.x), rg.terminate),
                ),
                is_initial=True,
            )
```

```mermaid
flowchart LR
    init([init]) --> phi["phi<br/>X"]
    phi -->|"if not x (transition 1)"| done([⊥])
    phi -->|"if not x (transition 2)"| done

    classDef bad fill:#dc262622,stroke:#dc2626,color:#111318
    class phi bad
```

### Condition exercised

C3. Both guards are true at `X.x = False`, so the next transition is ambiguous.
The witness state reported is `{'X.x': 'False'}`. At `X.x = True` neither guard
is true either, so the partition also has a coverage gap; the reported
diagnostic is the overlap pair the checker finds first.

### Outcome

Rejected in strict mode with `CompileError`; the script catches it and prints
the issue.

### Real output

```text
phi: C3 violation: transitions 'if' and 'if' overlap at state {'X.x': 'False'}
```

### Lesson

Transition guards must both be disjoint and cover every reachable state. A
single `Else` closes an `If`/`Elif` chain with the negated union of the earlier
guards; two separate `rg.If` transitions are separate chains and are checked for
mutual overlap. See [Branch chains](../concepts/phases.md#branch-chains).

??? example "Full source: `examples/compile_checks/c3_violation.py`"

    ```python
    --8<-- "examples/compile_checks/c3_violation.py"
    ```

---

## `complex_c3_partition.py`

### What the system is

The script compares two diagnostic routing systems. `Diagnostics` owns three
Boolean state variables: `fault`, `degraded`, `operator_override` (all
`init=False`). Three target phases `normal`, `degraded`, `shutdown` each run a
mode node (`entered: bool`) and terminate. The initial phase `diagnose` has
three symbolic transitions.

The accepted partitioning:

```python
                    rg.If(
                        rg.V("Diagnostics.fault") & ~rg.V("Diagnostics.operator_override"),
                        "shutdown",
                        name="hard-fault",
                    ),
                    rg.If(
                        (rg.V("Diagnostics.degraded") | rg.V("Diagnostics.operator_override"))
                        & ~(rg.V("Diagnostics.fault") & ~rg.V("Diagnostics.operator_override")),
                        "degraded",
                        name="degraded-or-override",
                    ),
                    rg.If(
                        ~rg.V("Diagnostics.fault")
                        & ~rg.V("Diagnostics.degraded")
                        & ~rg.V("Diagnostics.operator_override"),
                        "normal",
                        name="normal",
                    ),
```

```mermaid
flowchart LR
    init([init]) --> diagnose["diagnose<br/>Diagnostics"]
    diagnose -->|"hard-fault"| shutdown["shutdown<br/>ShutdownMode"]
    diagnose -->|"degraded-or-override"| degraded["degraded<br/>DegradedMode"]
    diagnose -->|"normal"| normal["normal<br/>NormalMode"]
    shutdown --> done([⊥])
    degraded --> done
    normal --> done

    classDef phase fill:#7c3aed22,stroke:#7c3aed,color:#111318
    class diagnose phase
```

The rejected system keeps the same phases but declares three overlapping
guards:

```python
                    rg.If(rg.V("Diagnostics.fault"), "shutdown", name="fault"),
                    rg.If(
                        rg.V("Diagnostics.degraded") | rg.V("Diagnostics.operator_override"),
                        "degraded",
                        name="degraded-or-override",
                    ),
                    rg.If(~rg.V("Diagnostics.degraded"), "normal", name="not-degraded"),
```

```mermaid
flowchart LR
    init([init]) --> diagnose["diagnose<br/>overlapping guards"]
    diagnose -->|"fault"| shutdown["shutdown"]
    diagnose -->|"degraded-or-override"| degraded["degraded"]
    diagnose -->|"not-degraded"| normal["normal"]
    shutdown --> done([⊥])
    degraded --> done
    normal --> done

    classDef bad fill:#dc262622,stroke:#dc2626,color:#111318
    class diagnose bad
```

### Condition exercised

C3 over three Boolean state variables. The accepted guards partition all 8
combinations of `(fault, degraded, operator_override)`: `shutdown` takes
`fault & ~override`; `degraded` takes the remaining states where
`degraded | override`; `normal` takes the states where all three are false. Z3
verifies that they are disjoint and exhaustive.

The rejected guards overlap. In the reported witness
`{'Diagnostics.degraded': 'True', 'Diagnostics.fault': 'True',
'Diagnostics.operator_override': 'False'}`, both `fault` and
`degraded-or-override` are true. The `degraded-or-override` and `not-degraded`
guards also overlap when `operator_override=True`, and the accepted-vs-rejected
contrast shows how an explicit subtraction of the earlier case repairs the
partition.

### Outcome

Accepted system: `compile=True, verified=True`. Rejected system: `CompileError`
and the diagnostic naming the first overlapping pair found by Z3.

### Real output

```text
ok system: compile=True, verified=True
bad system: compile=False
diagnose: C3 violation: transitions 'fault' and 'degraded-or-override' overlap at state {'Diagnostics.degraded': 'True', 'Diagnostics.fault': 'True', 'Diagnostics.operator_override': 'False'}
```

### Lesson

With several Boolean conditions, the guard partition is easiest to check with
symbolic expressions and Z3 rather than by hand. The compiler returns a concrete
state witness, which can be pasted into a test or used to fix the priority
logic. Note that these are three separate `rg.If` chains, so the later guards
are not automatically narrowed by the earlier ones; each guard must explicitly
exclude the cases already taken.

??? example "Full source: `examples/compile_checks/complex_c3_partition.py`"

    ```python
    --8<-- "examples/compile_checks/complex_c3_partition.py"
    ```

---

## `complex_safety_loop.py`

### What the system is

The script builds a small safety-monitored closed loop and an intentionally
invalid one-phase version of its control chain.

The accepted system has six node classes:

- `SensorFusion` reads `Plant.State.position` and `Plant.State.velocity` and
  publishes `position_estimate`, `velocity_estimate`, and `target`.
- `Supervisor` implements a clipped PD force from the estimates and the target:
  `raw = kp * (target - position) - kd * velocity`,
  `force = clip(raw, -limit, limit)`, and `saturated = abs(raw) > limit`
  (`kp=4.0`, `kd=1.2`, `limit=8.0`).
- `Plant` is an explicit-Euler point mass: with `dt=0.05`,
  `velocity = velocity + dt * force`, `position = position + dt * velocity`.
- `SafetyMonitor` reads plant position and `Supervisor.State.saturated` and
  sets `fault` and `reason` (`position_limit` if `abs(position) > 2.5`, else
  `saturated` if saturated, else `ok`).
- `Alarm` reads the reason and sets `active=True` and `message="fault:<reason>"`.
- `TraceLogger` reads plant state, force, fault, alarm, and its own trace tuple,
  and appends a five-field sample.

The phases are:

```mermaid
flowchart LR
    init([init]) --> sense["sense<br/>SensorFusion"]
    sense --> decide["decide<br/>Supervisor + SafetyMonitor"]
    decide -->|"fault"| alarm["alarm<br/>Alarm + TraceLogger"]
    decide -->|"not fault"| apply["apply<br/>Plant + TraceLogger"]
    apply --> done([⊥])
    alarm --> done

    classDef sense fill:#2f6fed22,stroke:#2f6fed,color:#111318
    classDef decide fill:#7c3aed22,stroke:#7c3aed,color:#111318
    classDef apply fill:#15803d22,stroke:#15803d,color:#111318
    classDef alarm fill:#d9770622,stroke:#d97706,color:#111318
    class sense sense
    class decide decide
    class apply apply
    class alarm alarm
```

`TraceLogger` is the same node instance in both the `apply` and `alarm` phases;
listing a node instance in more than one phase is allowed, and the compiled
schedules are `sense: ('SensorFusion',)`,
`decide: ('Supervisor', 'SafetyMonitor')`,
`apply: ('Plant', 'TraceLogger')`, and
`alarm: ('Alarm', 'TraceLogger')`.

The invalid system `build_bad_c1_system()` puts `SensorFusion`, `Supervisor`, and
`Plant` in one initial phase `bad-coupled-control` that terminates:

```mermaid
flowchart LR
    init([init]) --> bad["bad-coupled-control<br/>SensorFusion + Supervisor + Plant"] --> done([⊥])

    classDef bad fill:#dc262622,stroke:#dc2626,color:#111318
    class bad bad
```

Its dependency graph has a cycle because `SensorFusion` reads `Plant` state,
`Supervisor` reads `SensorFusion` state, and `Plant` reads `Supervisor.State.force`:

```mermaid
flowchart LR
    SensorFusion -->|"estimates"| Supervisor
    Supervisor -->|"force"| Plant
    Plant -->|"position, velocity"| SensorFusion

    classDef bad fill:#dc262622,stroke:#dc2626,color:#111318
    class SensorFusion,Supervisor,Plant bad
```

### Condition exercised

- The accepted system exercises C1 over the full loop: each phase's read graph
  is acyclic, and the physical feedback is carried across phases by state
  (the plant reads `Supervisor.State.force` in `apply`, after `Supervisor` ran
  in `decide`; `SensorFusion` reads the plant position and velocity from the
  previous tick in `sense`). C3 checks the symbolic `SafetyMonitor.fault` branch
  in `decide` with complementary guards `fault` and `~fault`. C2\* passes
  because the phase graph is acyclic.
- The invalid system exercises C1 on the coupled control chain: putting the
  sensor, controller, and plant in one phase creates the cycle
  `SensorFusion -> Supervisor -> Plant -> SensorFusion`.

### Outcome

The accepted system compiles in strict mode with `verified=True`, and after
three ticks the trace has three samples. The invalid system raises
`CompileError` with the C1 diagnostic.

### Real output

```text
ok system: compile=True, verified=True
ok trace length: 3
bad system: compile=False
bad-coupled-control: C1 violation: phase dependency graph is cyclic (Plant->SensorFusion, SensorFusion->Supervisor, Supervisor->Plant)
```

### Lesson

Feedback loops are modelled as state carried from tick to tick across phases.
A phase may only contain an acyclic slice of the computation; placing sensors,
control law, and plant update in one phase tries to solve the loop
instantaneously and C1 rejects it. C1 guarantees a phase schedule, not anything
about the control law or the physical feedback across ticks; see
[What C1 guarantees](../concepts/guarantees.md#checks-assumptions-and-limits).

??? example "Full source: `examples/compile_checks/complex_safety_loop.py`"

    ```python
    --8<-- "examples/compile_checks/complex_safety_loop.py"
    ```

---

## `unconditional_cycle.py`

### What the system is

Two phases `a` and `b` with no nodes at all, connected by unconditional `Goto`
transitions: `a -> b` and `b -> a`. Phase `a` is initial.

```mermaid
flowchart LR
    init([init]) --> a["a<br/>no nodes"]
    a -->|"Goto b"| b["b<br/>no nodes"]
    b -->|"Goto a"| a

    classDef bad fill:#dc262622,stroke:#dc2626,color:#111318
    class a,b bad
```

### Condition exercised

C2\* on the cyclic SCC `{a, b}`. There are no state variables, so the set of
writable guard variables is empty (`R_S = []`). The finite stopping bound is
\(N_S = 2 \times 1 = 2\): two phases and an empty product. The unconditional
edges admit an internal path of length 2 in the declared-interface abstraction,
so termination is not certified. Under the legacy syntactic C2 view the graph
is cyclic as well.

### Outcome

Rejected in strict mode with `CompileError`. As with other C2\* failures, the
report keeps `issues=()` and records the result in `not_verified` with check
`C2*:{a, b} = not_verified` and `ok=True, verified=False`. The script prints
both `issues` and `not_verified`; only the `not_verified` entry appears.

### Real output

```text
SCC {a, b}: C2*: path of length N_S=2 exists in the declared-interface abstraction; termination not certified
```

### Lesson

An unconditional cycle has no guard that can ever stop it; every tick would
loop between `a` and `b` forever. Regelum reports the C2\* outcome as
`not_verified` rather than as a compile issue, because C2\* establishes
sufficient termination and a local witness is not a proof of nontermination.
Default strict compilation refuses the system either way. At runtime a separate
limit `max_phase_steps` (default 64) guards against an unbounded tick, but a
valid model should pass compilation without relying on that runtime error. See
[Understand the result](../concepts/termination.md#understand-the-result).

??? example "Full source: `examples/compile_checks/unconditional_cycle.py`"

    ```python
    --8<-- "examples/compile_checks/unconditional_cycle.py"
    ```
