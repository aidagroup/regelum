# Cluster Autoscaling With Admission Control

A computing cluster serves a load that varies over time, and a controller
reacts to overload. The model uses only NumPy and the framework. One tick is one
observation window of \(1\) second. All state is per-window aggregates: arrival
rates, queue lengths, served and dropped counts, and a smoothed latency estimate.

![Phase graph, request outcomes and signals of the cluster run](../assets/examples/cluster_autoscaling/cluster_autoscaling.svg#only-light)
![Phase graph, request outcomes and signals of the cluster run](../assets/examples/cluster_autoscaling/cluster_autoscaling-dark.svg#only-dark)

The model has three parts. The **plant** is a pool of up to eight worker slots
with bounded queues and a start-up delay for new workers. The **load path**
generates time-varying arrivals, optionally sheds a fraction at admission, and
balances accepted requests across the active workers. The **controller** reads
monitor flags with hysteresis and cool-down, then either scales out, scales in,
lowers the admitted fraction, or relaxes it back. Every controller action is
written to state and read in later windows, so the behavior comes from a closed
feedback loop rather than from code inside the simulation loop.

## Setting

The default run lasts \(600\) windows. The arrival rate has a slow periodic
baseline and two scripted load events:

- a **surge**: the rate is multiplied by \(4\) for windows \(160 \le t < 320\);
- a **peak** inside the surge: the rate is multiplied by another factor of \(2\)
  for windows \(210 \le t < 255\), so the peak rate is about eight times the
  baseline and exceeds the capacity of all eight workers.

The baseline rate is \(30 + 5\sin(2\pi t / 180)\) requests per window. With a
service rate of \(20\) requests per window per worker, the two initially active
workers have capacity \(40\), the full eight-worker pool has capacity \(160\),
and the peak rate reaches about \(250\) to \(300\) requests per window.

The default worker pool has `n_min = 2`, `n_max = 8`, queue capacity `60` per
worker, and a start-up delay of `4` windows. Admission control can lower the
admitted fraction from \(1.0\) to \(0.5\) in steps of \(0.1\).

## Per-Window Model

Let \(t\) be the window index. The expected arrival rate is

\[
\lambda_t = g_t\left(\lambda_0 + A\sin\left(\frac{2\pi t}{T}\right)\right),
\qquad
g_t = s_t p_t,
\qquad
\lambda_0 = 30,\quad A = 5,\quad T = 180,
\]

where \(s_t = 4\) on the surge interval and \(1\) otherwise, and \(p_t = 2\) on
the peak interval and \(1\) otherwise. The number of arrivals is a seeded
Poisson draw

\[
a_t^{\mathrm{arr}} \sim \operatorname{Poisson}(\lambda_t).
\]

With the current admitted fraction \(f_t\) (the state written by the overload
controller in the previous window), admission control admits

\[
a_t = \min\left(a_t^{\mathrm{arr}}, \left\lfloor a_t^{\mathrm{arr}} f_t + \tfrac12 \right\rfloor\right),
\qquad
a_t^{\mathrm{shed}} = a_t^{\mathrm{arr}} - a_t.
\]

The balancer splits \(a_t\) over the workers that were active in the previous
window using join-the-shortest-queue. It starts from the previous queue vector
\(q_{t-1}\) and repeatedly assigns each request to the active worker with the
smallest anticipated load:

\[
b_{i,t} = \text{number of assignments to worker } i,
\qquad
\sum_{i=1}^{n_{\max}} b_{i,t} = a_t.
\]

Each worker \(i\) has a queue \(q_{i,t}\), bounded by \(C = 60\). When a worker
is active and its queue would exceed \(C\), the overflow is dropped at the
queue; a worker that is stopped drops its remaining backlog too. Let
\(d_{i,t}\) be the total dropped count for worker \(i\). Service completions
are Poisson around the worker service rate \(\mu = 20\), capped by the queue
content:

\[
r_{i,t} \sim \operatorname{Poisson}(\mu),
\qquad
\operatorname{served}_{i,t} = \min\left(q_{i,t}^{\mathrm{bounded}}, r_{i,t}\right).
\]

Conservation holds for every worker in every window:

\[
q_{i,t} =
q_{i,t-1} + b_{i,t} - \operatorname{served}_{i,t} - d_{i,t}.
\]

Only active workers serve. A worker being started is not active for
`startup_delay` windows; scaling in first cancels a start-up, otherwise it
stops the least-loaded active worker. The active count stays within
\([n_{\min}, n_{\max}] = [2, 8]\).

The monitor computes the window aggregates

\[
Q_t = \sum_i q_{i,t},
\qquad
K_t = M_t \mu,
\qquad
U_t = \frac{\sum_i \operatorname{served}_{i,t}}{K_t},
\qquad
D_t = \frac{\sum_i d_{i,t}}{\max(1, a_t^{\mathrm{arr}})},
\]

where \(M_t\) is the number of active workers and \(K_t\) the total service
capacity of the active pool. The smoothed queue and latency estimate use an
exponential filter with \(\alpha = 0.25\):

\[
\hat q_t = \alpha Q_t + (1-\alpha)\hat q_{t-1},
\qquad
\hat \ell_t = \alpha\frac{Q_t}{\max(1, \sum_i \operatorname{served}_{i,t})}
  + (1-\alpha)\hat\ell_{t-1}.
\]

The Boolean guard flags are built from these aggregates:

- `overloaded` turns on when \(\hat q_t \ge 40\) or \(\hat\ell_t \ge 0.5\), and
  turns off only when \(\hat q_t \le 15\) and \(\hat\ell_t \le 0.2\). The
  different on and off thresholds provide hysteresis.
- `saturated = overloaded and (active + starting >= n_max)`: the cluster is
  overloaded and has no unused worker slot to start.
- `underloaded` is a one-window pulse after `12` consecutive calm windows with
  \(\hat q_t \le 10\), \(\hat\ell_t \le 0.25\), \(U_t \le 0.5\), more than
  \(n_{\min}\) active workers, and zero cool-down. Taking the pulse resets the
  streak and starts an `8`-window cool-down, so scale-in does not flap.

The autoscaler owns the target worker count \(m^\*_t\). In `scale_out` it
increments \(m^\*\) by one, clamped to \(n_{\max}\); in `scale_in` it
decrements by one, clamped to \(n_{\min}\). The overload controller owns the
admitted fraction \(f_t\):

\[
f_t =
\begin{cases}
\max(0.5, f_{t-1} - 0.1) & \text{in } \texttt{shed\_load},\\
\min(1.0, f_{t-1} + 0.1) & \text{in } \texttt{relax}.
\end{cases}
\]

Both actions are stored in state and read by the workers and admission nodes in
the following window.

## Nodes

| Node | Phase(s) | Role | State it owns |
| --- | --- | --- | --- |
| `RequestSource` | `arrive` | Periodic rate, surge, peak, seeded Poisson arrivals. | `arrival_rate`, `arrivals` |
| `AdmissionControl` | `arrive` | Admits a fraction and counts shed requests. | `admitted`, `shed` |
| `LoadBalancer` | `balance` | Join-the-shortest-queue split over previous active workers. | `assignments` |
| `Workers` | `serve` | Bounded queues, stochastic service, start-up and scale-in handling. | `queue`, `active`, `starting`, `startup_left`, `served`, `dropped` |
| `Monitor` | `monitor` | Window aggregates, smoothing, and Boolean guard flags. | `total_queue`, `queue_smoothed`, `capacity`, `utilization`, `drop_rate`, `latency`, `overloaded`, `saturated`, `underloaded`, `underload_streak`, `cooldown` |
| `Autoscaler` | `scale_out`, `scale_in` | Moves the target worker count by one step in the selected direction. | `target_workers` |
| `OverloadController` | `shed_load`, `relax` | Lowers or raises the admitted fraction by one step. | `admitted_fraction` |
| `Logger` | `log` | Appends one per-window record. | `history` |

`Autoscaler` and `OverloadController` each appear in two branch phases. Their
`update` method is the same in both phases: it reads the monitor flag that
selected the branch and moves its state in the corresponding direction. This
keeps state ownership unique while letting the phase graph express the action.

## Phase Graph

```mermaid
flowchart LR
    init([init]) --> arrive["arrive<br/>RequestSource + AdmissionControl"]
    arrive --> balance["balance<br/>LoadBalancer"]
    balance --> serve["serve<br/>Workers"]
    serve --> monitor["monitor<br/>Monitor"]
    monitor -->|"saturated"| shedLoad["shed_load<br/>OverloadController"]
    monitor -->|"overloaded"| scaleOut["scale_out<br/>Autoscaler"]
    monitor -->|"underloaded"| scaleIn["scale_in<br/>Autoscaler"]
    monitor -->|"else"| relax["relax<br/>OverloadController"]
    shedLoad --> log["log<br/>Logger"]
    scaleOut --> log
    scaleIn --> log
    relax --> log
    log --> done([⊥])

    classDef arrive fill:#2f6fed22,stroke:#2f6fed,color:#111318
    classDef balance fill:#7c3aed22,stroke:#7c3aed,color:#111318
    classDef serve fill:#15803d22,stroke:#15803d,color:#111318
    classDef monitor fill:#0891b222,stroke:#0891b2,color:#111318
    classDef control fill:#d9770622,stroke:#d97706,color:#111318
    classDef relaxPhase fill:#d9770622,stroke:#d97706,color:#111318
    classDef log fill:#64748b22,stroke:#64748b,color:#111318
    class arrive arrive
    class balance balance
    class serve serve
    class monitor monitor
    class shedLoad,scaleOut,scaleIn control
    class relax relaxPhase
    class log log
```

The control chain is one `If` / `Elif` / `Elif` / `Else` chain over the three
symbolic flags:

```python
transitions=(
    rg.If(rg.V(monitor.State.saturated), "shed_load", name="saturated"),
    rg.Elif(rg.V(monitor.State.overloaded), "scale_out", name="overloaded"),
    rg.Elif(rg.V(monitor.State.underloaded), "scale_in", name="underloaded"),
    rg.Else("relax", name="calm"),
)
```

The flags are mutually consistent: `saturated` implies `overloaded`, and
`underloaded` is only set when `overloaded` is false. The branch priority makes
saturation take precedence over plain overload, so a full pool sheds load
instead of requesting another worker it cannot start.

A useful dataflow view of the previous-window reads that close the loop:

```mermaid
flowchart LR
    source["RequestSource"] --> admission["AdmissionControl"]
    admission --> balancer["LoadBalancer"]
    balancer --> workers["Workers"]
    workers --> monitor["Monitor"]
    admission --> logger["Logger"]
    monitor --> logger
    workers --> logger
    monitor -->|"overloaded / underloaded"| autoscaler["Autoscaler"]
    monitor -->|"saturated"| shedder["OverloadController"]
    autoscaler -.->|"target, next window"| workers
    shedder -.->|"fraction, next window"| admission
    workers -.->|"queues / active, next window"| balancer

    classDef state fill:#94a3b822,stroke:#94a3b8,stroke-dasharray:3 3,color:#111318
    class autoscaler,shedder state
```

## What Compilation Verifies

The default system compiles in strict mode with
`compile_ok = True, verified = True`.

- **C1, phase schedulability.** Within each phase the compiler builds edges
  from active nodes to active nodes that read their state in the same phase and
  requires an acyclic graph. The only multi-node phase here is `arrive`:
  `AdmissionControl` reads `RequestSource.State.arrivals`, so the resolved
  order is `('RequestSource', 'AdmissionControl')`; the same declared-read
  ordering gives the single-entry schedules for `balance`, `serve`, `monitor`,
  the four branch phases, and `log`. The report lists
  `phase_dependency_edges['arrive'] = (('RequestSource', 'AdmissionControl'),)`
  and no other intra-phase edges.
- **C3, guarded-transition determinism.** The monitor guards are symbolic
  `rg.V(...)` expressions over Boolean state variables, so C3 is checked
  exactly with Z3 before the first tick. Because `If` / `Elif` / `Elif` /
  `Else` compiles to the effective predicates `saturated`,
  `~saturated & overloaded`, `~saturated & ~overloaded & underloaded`, and
  `~saturated & ~overloaded & ~underloaded`, exactly one branch is selected
  for every assignment of the flags, with no overlap and no missing case.
  Every phase reports `C3:<phase> = verified` in the compile report.
- **C2*, tick termination.** The phase graph is acyclic: every path goes
  `arrive -> balance -> serve -> monitor -> one control phase -> log ->
  terminate`. There is no SCC with an internal cycle, so C2 holds immediately
  and C2* has no cyclic component to certify; a tick always ends after six
  phase executions. The phase graph is not a loop, so no counter or update
  body is asked to prove termination.

## Run The Example

Run from the repository root:

```bash
uv run python -m examples.cluster_autoscaling.cluster_autoscaling
```

Options are `--steps` (default `600`), `--seed` (default `0`), and `--output`
(default `docs/assets/examples/cluster_autoscaling/cluster_autoscaling.svg`; a
dark twin `cluster_autoscaling-dark.svg` is written next to it).
The script prints the output below and saves the figure.

```text
compile_ok = True, verified = True
phase schedules:
  arrive: ('RequestSource', 'AdmissionControl')
  balance: ('LoadBalancer',)
  serve: ('Workers',)
  monitor: ('Monitor',)
  shed_load: ('OverloadController',)
  scale_out: ('Autoscaler',)
  scale_in: ('Autoscaler',)
  relax: ('OverloadController',)
  log: ('Logger',)

[controlled autoscaling + load shedding]
  branches: shed_load=53, scale_out=6, scale_in=6, none=535
  traffic : arrived=39365, served=32498, dropped=559, shed_admission=6306
  queues  : peak=321, mean=11.89, peak_latency=1.98, max_active_workers=8
[static baseline (4 workers, no controller)]
  branches: shed_load=0, scale_out=0, scale_in=0, none=600
  traffic : arrived=39365, served=26452, dropped=12913, shed_admission=0
  queues  : peak=184, mean=41.81, peak_latency=2.37, max_active_workers=4
[autoscaling without load shedding]
  branches: shed_load=75, scale_out=6, scale_in=6, none=513
  traffic : arrived=39365, served=34019, dropped=5344, shed_admission=0
  queues  : peak=349, mean=29.86, peak_latency=2.21, max_active_workers=8

figures written: docs/assets/examples/cluster_autoscaling/cluster_autoscaling.svg, docs/assets/examples/cluster_autoscaling/cluster_autoscaling-dark.svg
```

The phase schedule is printed from `compile_report.phase_schedules`; every
number in the results tables is computed from the logged history, not
hard-coded.

## Figure

The figure at the top of the page is drawn by the example itself from the
compiled system and the logged history.

- **Phase graph.** The graph of one tick is rendered from the compiled system.
  The three coloured phases are the guarded control branches; `relax` is the
  branch of calm windows. The line under the graph is the verdict of the compile
  report.
- **Where the requests went.** Shares of served, shed and dropped requests for
  the controlled cluster, for autoscaling without admission control and for the
  static cluster of four workers. All three runs receive the same arrival
  sequence.
- **Branch ribbon.** One cell per window in the colour of the branch that the
  guards selected; the same colours shade the windows behind the signals.
- **Load and capacity.** Expected arrival rate and the total service capacity
  of the active workers. Capacity rises after the surge starts, stays at eight
  workers during the peak and steps down after the load falls.
- **Total queue.** Queue length of the controlled cluster and of the static
  baseline, with the overload and release thresholds of the monitor.
- **Workers.** Target and active worker counts. The target moves in unit
  steps; active workers follow after the start-up delay of four windows.
- **Admitted fraction.** The fraction falls to \(0.5\) while the cluster is
  saturated and returns to \(1.0\) in calm windows.
- **Lost requests.** Requests shed at admission and requests dropped at full
  worker queues.

## Comparison With Baselines

All three runs use the same seed and the same arrival sequence, and the two
baselines are built by calling `build_system` with different constructor
parameters rather than by a separate simulation.

| Run | Arrived | Served | Dropped at queues | Shed at admission | Mean queue | Peak latency estimate | Max active workers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Controlled autoscaling + shedding | 39365 | 32498 | 559 | 6306 | 11.89 | 1.98 | 8 |
| Static baseline (4 workers, no controller) | 39365 | 26452 | 12913 | 0 | 41.81 | 2.37 | 4 |
| Autoscaling without load shedding | 39365 | 34019 | 5344 | 0 | 29.86 | 2.21 | 8 |

The static baseline disables the controller through constructor parameters:
`n_min = n_max = 4`, both overload and release thresholds are set to
\(10^{12}\), the underload thresholds are set to \(-10^{12}\), and the admitted
fraction is fixed at \(1.0\) with zero step. Its flags never fire, so all
\(600\) windows take the calm path and none of the three control branches is
entered. It drops `12913` requests at queues because four workers cannot absorb
the surge or the peak.

The autoscaling-only baseline keeps the same monitor thresholds and scaling
rules but sets the admitted-fraction floor to \(1.0\) and the step to \(0\), so
it still enters the saturated branch yet never sheds. It drops `5344` requests
at queues and has a higher mean queue than the controlled run, showing that
scaling alone is not enough during the peak.

The controlled run drops `559` requests at queues — `23` times fewer than the
static baseline — and keeps the mean queue near `12`. It also sheds `6306`
requests at admission by design; those requests are rejected early instead of
overflowing worker queues. `scale_out` is taken six times at surge onset,
`shed_load` fifty-three times through the surge and peak, and `scale_in` six
times after the load falls; the remaining `535` windows are calm.

## Tests

The tests in `tests/examples/cluster_autoscaling/` compile the system with
`ok` and `verified`, check per-window conservation and queue capacity and worker
bounds, check every tick's returned phase path against the four documented
paths, check that all four branches occur in the default scenario, and check
that the controlled cluster drops fewer requests than the static baseline with
identical arrivals.

```bash
uv run pytest tests/examples/cluster_autoscaling -q
```

```text
6 passed
```

## Extending The Model

**Heterogeneous workers.** Replace the scalar `service_rate` and
`queue_capacity` in `Workers` and `Monitor` with per-slot tuples (for example
`service_rates = (20, 25, 25, 30, ...)`) and use slot \(i\)'s own capacity in
the queue-overflow and service steps. The total capacity for the figure becomes
a sum over active slots instead of `active_count * service_rate`, and the
balancer can prefer the slot with the largest free capacity. The monitor
thresholds and guard flags do not need to change; they still read aggregate
state and Boolean flags.

**Another balancing policy as a replacement node.** `LoadBalancer` exposes a
small interface: it reads `admitted`, `Workers.State.queue`, and
`Workers.State.active`, and owns a list `assignments` with one count per slot
summing to `admitted`. To replace join-the-shortest-queue with weighted
routing, round-robin, or a power-of-two-choices policy, write another
`rg.Node` with the same state name and ports, keep it in the `balance` phase,
and point `Workers.Inputs.assignments` and `Logger.Inputs.assigned` at the new
node's state. The rest of the phase graph, the monitor flags, and the
conservation tests remain unchanged.

??? example "Full source listing: `examples/cluster_autoscaling/cluster_autoscaling.py`"

    ```python
    --8<-- "examples/cluster_autoscaling/cluster_autoscaling.py"
    ```
