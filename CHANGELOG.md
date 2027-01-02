# Changelog

## 0.5.1 (2027-01-02)

### Added

- `examples/rl/calf.py` and `examples/rl/nominal.py`: CALF (Critic Monotone
  Envelope) on top of TD3 as a phased reactive system with a nominal policy,
  a critic certificate and a guarded choice between the learned and nominal
  actions; the nominal policies, goal distances, fallback sets and task
  constants of the seven benchmarks are ported from `aidagroup/calf-envelope`,
  and every run logs the share of steps on which the nominal policy acted.
  New documentation page `docs/examples/rl_calf.md`.
- `examples/rl/presets.py`: one per-benchmark table of budgets, seeds and
  hyperparameters selected by `--benchmark` for TD3, TD3-JAX, SAC, PPO and
  CALF; command-line flags override any field and `--smoke` keeps the short
  smoke run.
- `examples/rl/report.py --paper-pdf`: the single-column 3.45 in vector PDF
  with the seven learning-curve panels (return and success, four algorithms)
  and the 7 x 4 success matrix.
- `examples/robots/underwater_vehicle.py`: a vehicle that detours around a
  contaminated zone and surfaces under a boat, with a documentation page.
- `examples/paper_benchmarks`: the measurements of the paper with a lock file
  and one command, and a documentation page.
- `examples/utils/scenery.py`: backdrops, vehicles and trails shared by the
  animations.

### Changed

- `examples/rl`: CALF joins TD3, SAC and PPO on the seven benchmarks; the
  benchmark report, results table, learning curves (return over the last 50
  episodes and frozen-learner goal-reaching rate; 7 x 4) and rollout gallery
  cover the four algorithms. The runs use the settings of the Critic Monotone
  Envelope paper (TD3/SAC/CALF 1.5e6 steps, SAC fixed `alpha = 0.2`, PPO 5e6
  steps, TD3 warm-up 25 000) for the cells where the paper settings reach the
  goal, and the tuned successful runs for the others, marked `(tuned)`.
  Training evaluates the frozen learner at every checkpoint (50 fixed initial
  states, 10x longer episodes, CALF with the frozen-critic decision rule) and
  logs the nominal-policy share of steps; the nominal policy alone is evaluated
  on 500 episodes and shown as a row of the table and a dashed line in the
  return panels. PPO gains options for observation and reward normalisation,
  reward standardisation, hidden size, activation, initial
  log-standard-deviation, action squashing and bootstrapping through
  truncation.
- Animations: illustrated scenes for the pendulums, the robots and the seven
  learning benchmarks. Every loop plays at a stated speed (for example "4x slow
  motion") and ends soon after the motion does.
- `examples/rl`: the contaminated zone of the underwater vehicle is drawn as the
  parabola of the model.

- Examples: one layout for every example (numbered sections: nodes, then
  `build_system`, then a short `main`), with figures and animations in a
  per-package `figures.py` and shared helpers in `examples/utils/`
  (`figstyle`, `animation`, `console`, `cli`). `examples/figstyle.py` moved to
  `examples/utils/figstyle.py`.
- Examples take their options through `tyro` dataclasses; `tyro` and `pillow`
  are in the new `examples` dependency group.
- Every example writes a light and a dark GIF, shown at the top of its
  documentation page, the language examples (`instance_connect`,
  `xcos_loop_resolving`, `compile_checks`) included; pages follow one story
  (what and why, sources, structure, steps, result), and every Result section
  states what was run.
- `xcos_loop_resolving`: the option `--ticks` is now `--steps`, as in the other
  examples.
- `two_inverter_static_droop`: the three-phase and PI helper math moved to
  `three_phase.py`; the run prints the droop frequency of every load segment.
- `examples/robots`: the angle and bound helpers shared by the robot modules are
  in `geometry.py`.
- `examples/rl`: shared modules under `examples/rl/common/`; TD3, SAC and PPO
  are node listings plus `build_system`.
- Compile-check examples print outcomes from `system.compile_report` instead of
  literal strings.
- Renamed `free_pendulum/standalone.py`, `controlled_pendulum/standalone.py`,
  `two_inverter_static_droop/standalone.py` and
  `xcos_loop_resolving/rg_reproduce_scilab.py` after their packages.

## 0.5.0 (2026-12-21)

### Added

- Examples with documentation pages under `docs/examples/` and a gallery page:
  - `examples/robots`: parking of a three-wheeled robot with four guarded
    controller modes, an omnibot waypoint mission with a drift observer, and a
    fleet of robots that swap places under a safety monitor;
  - `examples/rl`: TD3 (PyTorch and JAX), SAC, and PPO as phased reactive
    systems on seven control benchmarks, after CleanRL and Stable-Baselines3;
  - `examples/ddos_detection`: a DDoS detection and mitigation pipeline on
    synthetic flow statistics;
  - `examples/cluster_autoscaling`: a cluster under load with an autoscaler and
    an overload controller.
- `examples/figstyle.py`: shared figure style of the examples, with the phase
  graph rendered from the compiled system and light and dark variants of every
  figure.
- Support for Python 3.10 through 3.15. Annotation handling is PEP 649/749
  aware, so node classes and methods resolve annotations on Python 3.14 and
  3.15 without eager evaluation.
- Three-valued compile check outcomes: `CompileReport.not_verified` lists
  checks that could not be completed, and `CompileReport.checks` maps each
  check instance (`consistency`, `C-time`, `continuous-phase-contract`,
  `C2*:{...}`, `C3:<phase>`, `C1:<phase>`) to `verified`, `not_verified`, or
  `failed`. Duplicate phase names get distinct, collision-free check keys
  (`name#2`, ...) instead of overwriting earlier entries, even when another
  phase is literally named like a suffixed key (`a#2`).
- `CompileReport.verified` is true only when there are no issues and no
  `not_verified` entries; `compile_report.ok` still means only "no issues".
  `CompileReport.check_counts` and `CompileReport.summary()` give a compact
  per-check account, and `format()` now prints `verified` as well.
- `PhasedReactiveSystem(require_verified=...)`: `require_verified=False`
  accepts `not_verified` checks while still rejecting issues.
  `strict=False` together with `require_verified=True` is rejected with a
  `ValueError` in the constructor.
- Compile warnings for scheduling ambiguities:
  - when `base_dt="auto"` resolves to a value other than 1 while some ordinary
    nodes have no explicit `dt`, warning that those nodes run every `base_dt`
    and advising an explicit `dt`;
  - when `ODESystem.dt` differs from `base_dt`, warning that `ODESystem.dt`
    only contributes to the time grid while the continuous phase integrates
    over `base_dt` every tick.
- Unresolvable type annotations on `State`, `Inputs`, `update` parameters
  (including inherited `update` methods), and `ODENode.dstate` are reported as
  `consistency` issues naming the field, annotation, and resolution error.
  Annotations are resolved per field in the globals of their declaring module,
  so resolvable annotation-only ports and cross-module subclasses keep working.
- Compile-time detection of missing initial values for state read through a
  previous-State `update` parameter (for example `def update(self, prev_state:
  State)`), which previously failed only on the first tick with a runtime
  error. Such a state variable is also listed in `required_initial_state_vars`
  with the reading parameter, and the issue names the node, state variable and
  parameter and advises `rg.var(init=...)` or `initial_state`. The same issue
  message now explicitly names the variable and how to declare an initial
  value for inputs read before their writer runs across phases or from the
  node itself.

- `PhasedReactiveSystem(history_limit=...)` bounds the step records kept in
  `system.history`: `None` (the default) keeps every record, a non-negative
  integer keeps the most recent records, and `0` keeps none. Long runs use it
  to keep their memory constant.
- Optional dependency groups `torch` and `jax` for the reinforcement-learning
  and network examples in `examples/`; the library itself imports neither.

### Changed

- `base_dt="auto"` resolves to the greatest common divisor of explicit node
  `dt` values (and `ODESystem.dt` values), or 1 when none are explicit.
  Explicit `base_dt` alignment mismatches are reported as `C-time` issues
  instead of constructor `ValueError`s.
- Strict mode (`strict=True`, the default) rejects `not_verified` checks as
  well as issues by raising `CompileError`.
- `step()` refuses to run while the compile report has issues; `run()` fails
  the same way. `strict=False` only defers the error to `step()`/`run()`.
- Callable C3 guards are evaluated on the finite state sample with a
  read-only `Mapping` proxy that records key accesses through item access,
  `get`, membership, `setdefault`, iteration, `keys`/`items`/`values`,
  `copy()`, and `dict()` conversion, even when the guard catches the
  `KeyError`. Any read of a variable without a finite domain, a `Clock`
  output, or an unknown variable makes C3 `not_verified` with the variable
  name.
- Symbolic, continuous-contract, and C2* checks report `not_verified` (with a
  reason) instead of passing when the solver returns `UNKNOWN`, encoding
  fails, a guard is non-symbolic where required, or a depth/budget is
  exhausted.
- C2* `SAT` at the finite stopping bound `N_S` is reported as `not_verified`
  (`C2*: path of length N_S=... exists in the declared-interface abstraction;
  termination not certified`) instead of a failed check issue.
- C3 is marked `not_verified` when the transition structure has warnings or
  issues (for example a lone `Else`), with the reason recorded.
- Mixed symbolic/callable transition chains name the callable guard in
  `not_verified` messages. The advice to use a symbolic `rg.V(...)` guard is
  given only when the failing guard is actually callable; a symbolic branch in
  a mixed chain reports that it has no finite domain, and `Else` does not
  repeat a previous guard's reason as a separate entry.
- Examples that printed `compile ok` now also print `verified`; rejected C2*
  examples print their `not_verified` diagnostics.

### Migration from 0.4.x

- **Annotations must be resolvable from the declaring module.** Class and
  method annotations, including an inherited `update`, are resolved in the
  globals of the module that declares them (PEP 649/749 aware). Import the
  names used in annotations in the module that declares the field or method;
  an annotation that cannot be resolved from its declaring module is a
  `consistency` issue.
- **`base_dt="auto"` is now the GCD** of explicit node `dt`/`ODESystem.dt`
  values (1 if none). Nodes without an explicit `dt` run every resolved
  `base_dt`; set `dt` explicitly on those nodes or pass an explicit `base_dt`
  to keep the previous schedule. Watch for the new warning when `auto`
  resolves above 1.
- **Strict mode rejects `not_verified`.** A system with any check that could
  not be completed now raises `CompileError` by default. Pass
  `require_verified=False` to accept `not_verified` checks while still
  rejecting issues. `strict=False, require_verified=True` is no longer
  allowed and raises `ValueError`.
- **`step()` refuses when issues exist.** Even with `strict=False`, the
  system will not run until the reported issues are fixed; `run()` raises
  the same `RuntimeError`.
- **`ok` vs `verified`.** `compile_report.ok` means only that
  `compile_report.issues` is empty. Use `compile_report.verified` (no issues
  and no `not_verified` entries), `compile_report.checks`, and
  `compile_report.summary()` to audit check outcomes. C2* `SAT` at `N_S` is
  now `not_verified` (not a failed check issue); `require_verified=False`
  accepts it and `step()` runs it, while strict mode still rejects it.
- **New report fields and output.** `CompileReport` gains `not_verified`,
  `checks`, `check_counts`, `verified`, and `summary()`; `format()` prints
  `verified` and `check_counts`. Look for `consistency` and per-phase check
  keys in `checks`, including `#2` suffixes for duplicate phase names.
- **Stricter compile checks.** Unresolvable annotations are now consistency
  issues (not warnings), callable guard reads through the mapping interface
  are tracked, malformed transition structures leave C3 `not_verified`, and
  `ODESystem.dt` differing from `base_dt` is warned about while the
  continuous phase still integrates over `base_dt` every tick.
