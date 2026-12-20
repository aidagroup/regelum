# Compile-Time Guarantees and Their Boundaries

Regelum compiles a `PhasedReactiveSystem` before the first tick and records the
result in `system.compile_report`. This page states what each compile-time
check proves, which assumptions it relies on, and what it does **not** prove.
The compiler analyzes declarations and interfaces; it does not verify the
behavior of node `update` or `dstate` bodies.

## Checks, assumptions, and limits

| Check | What it guarantees | Under which assumptions | What is not guaranteed |
| --- | --- | --- | --- |
| Node and phase consistency | State paths and explicit node names are unique; inputs are connected, known, and unambiguous; instance-bound input and guard sources belong to nodes assigned to a phase; phase names, targets, and initial-phase declarations are valid; every non-initial phase is reachable; transition chains have valid structure; required tick-zero state variables have an initial value or runtime override, including state variables read before their writer runs in the tick, state variables read through a previous-State `update` parameter, and self-read inputs; `Clock` is reserved; a phase does not mix `ODESystem` nodes with ordinary nodes. | Declared ports, connections, state namespaces, `update` signatures (including previous-State parameters), transition declarations, and initial values. These checks do not inspect `update` or `dstate` method bodies or the bodies of callable guards. | Runtime correctness of node bodies, dynamic state references created inside methods or through `state_snapshot`, reads performed only inside callable guard bodies, or values produced by updates. Initial-value callables and callable guards may execute during compilation. |
| C1 phase acyclicity | Within each phase, the dependency graph over active nodes (an edge exists when one active node's resolved input reads another active node's state) has a topological order. The order is stored in `compile_report.phase_schedules`. | Dependencies are taken from the resolved input/connection map. Node bodies and indirect dependencies are not traced. | Correctness of the scheduled computation, absence of cross-phase feedback cycles, or equivalence to an instantaneous algebraic solution when a feedback loop is resolved by phase order. |
| C3 guard partition — symbolic `Expr` guards | For effective `If` / `ElseIf` / `Else` guards built with symbolic expressions (`rg.V(...)` and `rg.Expr` operators), Z3 proves that no two effective transitions overlap and that the union of effective guards covers the relevant state space. Domains are constrained when declared or inferred for Boolean/enum values. | Guard expressions use supported z3 encodings (`bool` as Bool, `int` as Int, `float` as Real, enums as Int, etc.). An unresolvable type annotation on `State`, `Inputs`, `update` parameters, or `ODENode.dstate` is a `consistency` issue, and checks that need the types of its variables are `not_verified`. A solver `SAT` on an overlap or on the negated disjunction is a genuine counterexample in that encoding. | Guard behavior outside the declared state variables (for example, external mutable state, randomness, or side effects), runtime evaluation errors, and correctness of node update bodies. |
| C3 guard partition — callable guards | For Python callable guards, the compiler evaluates the effective guards as a black box on the Cartesian product of the finite state domains of all node state variables and checks that exactly one transition is enabled at every sampled state. | Every variable a guard reads has a finite domain (from `domain=...`, a `bool` initial value, or an enum type annotation); the product of the finite domains is at most the internal sample limit of 4096 states; every guard can be evaluated on the sampled snapshots. A `bool` field needs a declared finite domain to be sampled: `rg.var(init=False)` gives `(False, True)` and `domain=(False, True)` declares it explicitly; an annotation-only `bool` field has no finite domain. The compile-time snapshot passed to a callable guard is a read-only `Mapping`, not a `dict`; reads are recorded through the mapping interface: item access, `get`, membership, `setdefault`, iteration, `keys`/`items`/`values`, `copy`, and `dict(state)` conversion all record key accesses in the proxy itself, even when the guard catches the resulting `KeyError`. Any recorded read of a variable without a finite domain, a `Clock` output, or an unknown variable, any guard exception, and a product above the sample limit make the check `not_verified`, never passed. | Guards whose behavior depends on information outside the sampled state snapshot (external variables, time, randomness, side effects), guards that access state through mechanisms other than the mapping interface, non-deterministic guards, and exactness over an incomplete or infinite state space. |
| C2* tick termination over SCCs | For every cyclic strongly connected component of the phase graph, Z3 checks incremental internal paths up to a depth budget. `UNSAT` at some checked depth certifies that no internal path of that length exists in the component, so residence is bounded; together with C1 and C3 this supports tick termination of the finite phase graph. | Internal transitions have symbolic guards; state writes are over-approximated by allowing each active phase to assign any domain-valid value to variables it writes; read-only guard variables stay fixed. The depth budget defaults to 64 (`c2star_max_depth`, further capped by `c2star_depth` when provided). `SAT` at the local bound describes an arbitrary SCC entry state, not necessarily a state reachable from the initial phase. | Termination from actually reachable entries when only local `SAT` is observed; behavior of Python update bodies; callable internal guards. `SAT` at the finite stopping bound `N_S` means a path of length `N_S` exists in the declared-interface (havoc) abstraction, so termination is not certified; like `SAT` below the bound, solver `UNKNOWN`, unsupported encodings, non-symbolic internal guards, and exhausted depth budgets it is a `not_verified` outcome, not a proof of nontermination and not a certificate. |
| Time-base check (`C-time`) | Every ordinary node's effective period is an integer multiple of `base_dt`: an explicit node `dt`, or `base_dt` when no `dt` is declared. An `ODESystem.dt` is checked as an integer multiple of `base_dt` for time-grid compatibility and contributes to `base_dt="auto"`, but it is not the integration period: each continuous phase integrates over `base_dt` every tick. A mismatch is reported as a `C-time` issue at the node id (for example, `C-time: node dt=1/2 is not an integer multiple of base_dt=1; base_dt="auto" resolves to 1/2`) rather than raising a constructor `ValueError`. | Time steps are positive `Fraction`, `int`, or decimal string values (floats are rejected). `base_dt` alignment is purely a time-grid property. | Numerical validity of the chosen step sizes for ODE integration or control stability. |
| Continuous-phase contract | When exactly one phase contains `ODESystem` nodes, the compiler explores feasible paths from the initial phase (up to `max_phase_steps` depth) and checks that every feasible path reaches a continuous phase exactly once before terminating. It treats each phase's node writes as arbitrary over declared domains and uses symbolic guard feasibility. Violations are reported as issues with a witness. | Transition guards are symbolic `Expr` guards; phase writes are abstracted (havoc); the check is bounded by `max_phase_steps` (default 64). Non-symbolic guards, solver `UNKNOWN`, encoding failures, or an exhausted exploration budget produce `not_verified`, never a pass. | Runtime behavior of node bodies, precise timing inside a tick, and continuation of paths beyond the depth budget. The runtime separately enforces `max_phase_steps` with a `RuntimeError`. |
| At most one continuous phase | At most one phase may contain `ODESystem` nodes. A phase containing `ODESystem` nodes may not mix in ordinary nodes. Multiple `ODESystem` instances in the same continuous phase are accepted only if they are independent; cross-system coupling inside one continuous phase is rejected with an issue. | Static phase composition and resolved inputs. | Integration accuracy, or semantics for multiple coupled ODE systems across an `ODESystem` boundary (not supported; put coupled ODE nodes in the same `ODESystem`). |

A previous-State parameter in `update` receives every state variable of that
node from the start of the tick. If one of those state variables has no
`rg.var(init=...)` and no `initial_state` override, compilation reports a
consistency issue whose location is the state variable path and whose message
names the node, the state variable, the reading parameter, and how to declare
an initial value. Inputs that read a state variable before its writer runs
along a reachable phase schedule are reported the same way. State reads hidden
inside `state_snapshot` access or callable guard bodies are not analyzed; a
symbolic guard is not part of this required-initial analysis because its
short-circuit evaluation can avoid reading a missing variable.

## Three check outcomes

Each check instance reports one of three statuses in `compile_report.checks`:

- **`verified`** — the check completed and established its guarantee under the
  documented assumptions.
- **`not_verified`** — the check could not be completed, so its property is
  unknown. The reason is recorded in `compile_report.not_verified`. Examples
  include a callable guard that cannot be evaluated, an incomplete finite
  state sample (a state variable without a finite domain, or the 4096-state
  sample limit), a Z3 `UNKNOWN` result, an unsupported symbolic encoding, a
  non-symbolic guard where symbolic analysis is required, or an exhausted
  depth budget. A `not_verified` outcome is **never** reported as `verified`.
- **`failed`** — the check completed and found a violation of the property.
  The violation is recorded in `compile_report.issues`.

The keys of `checks` identify check instances such as `C1:<phase>`,
`C3:<phase>`, `C2*:{<phase>, ...}`, `C-time`, `continuous-phase-contract`
(when a continuous phase is present), and `consistency` (all node and phase
consistency checks of the first table row). A check with
both a detected violation and an incomplete earlier/later sub-check has status
`failed`, because a detected violation takes precedence.

`compile_report.ok` means only that `compile_report.issues` is empty;
`compile_report.verified` additionally requires that `not_verified` is empty.
`compile_report.summary()` lists every check with its outcome, followed by the
issues, `not_verified` entries, and warnings.

## Strictness

A strict system runs only when every check is verified: with `strict=True` (the
default), the constructor raises `CompileError` when `compile_report.issues` or
`compile_report.not_verified` is non-empty. Pass `require_verified=False` to
accept `not_verified` checks while still rejecting issues, or `strict=False` to
build the system for inspection. `strict=False, require_verified=True` raises
`ValueError` in the constructor.
A system built with `strict=False` refuses `step()` while its report has issues.

Before the three-valued report existed, strict mode already rejected the
inconclusive C2* results, the continuous-phase contract with non-symbolic
guards, and the C3 sample limit; these cases are now `not_verified` and strict
mode still rejects them. Cases that previously passed silently (a callable
guard reading a variable without a finite domain, solver UNKNOWN in the C3 and
continuous-phase checks, an exhausted continuous-phase exploration budget) are
now reported as `not_verified` as well.

## Base time (`base_dt`) rules

- `base_dt="auto"` resolves to the greatest common divisor of all explicit
  time steps. In a purely discrete system those are the explicit node `dt`
  values; with no explicit `dt` values the result is `1`. A node without an
  explicit `dt` runs on every base tick, so its period follows the resolved
  `base_dt`. When the system
  contains `ODESystem` nodes, the GCD also includes every `ODESystem.dt`.
  Fractional GCDs are exact (for example, `1/2` and `3/4` give `1/4`, and
  `1/3` and `1/4` give `1/12`).
- When `base_dt="auto"` resolves to a value other than 1 in a system that has
  ordinary nodes without an explicit `dt`, compilation emits a warning that
  those nodes run every `base_dt=...` and advises setting `dt` explicitly to
  keep the previous schedule.
- An explicit `base_dt` is used as given. If it does not divide some node's
  `dt` or `ODESystem.dt`, compilation records a `C-time` issue with location
  set to the node id and message naming the node `dt` and `base_dt`; it does
  not raise `ValueError` from the constructor for an alignment mismatch.
- An `ODESystem.dt` that differs from `base_dt` emits a warning at the
  `ODESystem` node id: `ODESystem.dt` only contributes to the time grid,
  while the continuous phase integrates over `base_dt` every tick. The
  runtime integration semantics do not change.
- For a discrete-only system, an explicit `base_dt` smaller than the GCD of
  explicit node `dt` values emits an idle-tick warning suggesting the GCD.
  With `base_dt="auto"` the resolved GCD itself avoids idle ticks, so no
  idle-tick warning is emitted in that case.
- Every discrete node runs on ticks divisible by its resolved period; between
  updates its state is held. Each `ODESystem` in a continuous phase integrates
  on every base tick over `base_dt`.

## ODE tolerances and out-of-scope guarantees

- ODE solver tolerances are per-`ODESystem` `options`, not global settings.
  With the SciPy backend they are passed to `solve_ivp` (for example `rtol`
  and `atol`); with the CasADi backend they are passed to `casadi.integrator`
  (for example solver options such as `abstol` and `reltol`). `method` and
  `backend` are also chosen per `ODESystem`.
- Compilation does **not** guarantee numerical accuracy of ODE integration.
  Integration error depends on the chosen method, per-system tolerances, step
  size, and the dynamics themselves.
- Resolving an algebraic loop by phase schedule/feedback delay is a modeling
  choice. The compiler checks that the phase-local dependency order is acyclic
  (C1), but it does not prove equivalence between a delay-resolved loop and an
  instantaneous algebraic model.
- The compiler does not analyze or prove properties of node `update` or
  `dstate` bodies.
- Differential-algebraic equations (DAEs) with algebraic constraints are not
  supported. `ODESystem` integrates explicit ODEs with `dstate` returning time
  derivatives of its state fields.
