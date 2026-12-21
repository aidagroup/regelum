# Cluster Autoscaling With Admission Control

A computing cluster serves a time-varying request load through a closed feedback loop of admission control, join-the-shortest-queue balancing, bounded worker queues, a hysteretic monitor, an autoscaler and a load shedder.

![Cluster autoscaling animation](../assets/examples/cluster_autoscaling/cluster_autoscaling.gif#only-light)
![Cluster autoscaling animation](../assets/examples/cluster_autoscaling/cluster_autoscaling-dark.gif#only-dark)

## What this example shows

One tick is one observation window of one second. Requests arrive from a periodic source with a scripted surge and peak, admission control may shed a fraction, the balancer spreads admitted requests over the active workers, and the workers serve bounded queues with a start-up delay. The monitor turns window aggregates into three symbolic Boolean flags, and an `If` / `Elif` / `Elif` / `Else` chain selects `shed_load`, `scale_out`, `scale_in`, or `relax`. Every action is written to state and read in later windows, so the model is a closed loop; the run compares the controlled cluster against a fixed four-worker cluster and against autoscaling without load shedding.

## Where it comes from

- Written for this example: the periodic arrival profile, the scripted surge and peak, the queueing model, the hysteretic monitor thresholds, and the autoscaler and admission rules. The arrivals and service completions are synthetic seeded draws.
- No external dataset, simulator, or published autoscaler is used.

## Structure

![Phase graph of cluster autoscaling](../assets/examples/cluster_autoscaling/cluster_autoscaling_graph.svg#only-light)
![Phase graph of cluster autoscaling](../assets/examples/cluster_autoscaling/cluster_autoscaling_graph-dark.svg#only-dark)

One tick arrives, balances, serves, monitors, runs one control branch, and logs. In schedule order:

| Phase | Nodes | What happens |
| --- | --- | --- |
| `arrive` | `RequestSource`, `AdmissionControl` | Draws arrivals from the rate profile and admits a fraction of them. |
| `balance` | `LoadBalancer` | Join-the-shortest-queue split over the previously active workers. |
| `serve` | `Workers` | Starts or stops slots, applies bounded queues, draws completions, counts drops. |
| `monitor` | `Monitor` | Computes aggregates, smoothed queue and latency, and the guard flags. |
| `shed_load` | `OverloadController` | Lowers the admitted fraction by one step. |
| `scale_out` | `Autoscaler` | Raises the target worker count by one. |
| `scale_in` | `Autoscaler` | Lowers the target worker count by one. |
| `relax` | `OverloadController` | Raises the admitted fraction by one step. |
| `log` | `Logger` | Appends one per-window record. |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `saturated` | `Monitor.State.saturated == True` | `shed_load` |
| `overloaded` | `Elif` `Monitor.State.overloaded == True` | `scale_out` |
| `underloaded` | `Elif` `Monitor.State.underloaded == True` | `scale_in` |
| `calm` | `Else` | `relax` |

The compiler reports `compile_ok = True, verified = True`. The `arrive` phase has the only intra-phase edge (`RequestSource -> AdmissionControl`); the four guard predicates form an exact partition over the three flags (Z3-verified); the phase graph is acyclic, so every tick terminates after `log`.

## Steps

### 1. Load

`RequestSource` draws the expected arrival rate per window \(t\) and the number of arrivals:

\[
\lambda_t = g_t\left(\lambda_0 + A\sin\left(\frac{2\pi t}{T}\right)\right),
\qquad
g_t = s_t p_t,
\]

with \(\lambda_0 = 30\), \(A = 5\), \(T = 180\), surge factor \(s_t = 4\) on \(160 \le t < 320\), and peak factor \(p_t = 2\) on \(210 \le t < 255\). The arrivals are a seeded draw \(a_t^{\mathrm{arr}} \sim \operatorname{Poisson}(\lambda_t)\). `AdmissionControl` rounds the current admitted fraction \(f_t\) and keeps

\[
a_t = \min\left(a_t^{\mathrm{arr}}, \left\lfloor a_t^{\mathrm{arr}} f_t + \tfrac12 \right\rfloor\right),
\qquad
a_t^{\mathrm{shed}} = a_t^{\mathrm{arr}} - a_t.
\]

The fraction \(f_t\) is the state written by `OverloadController` in the previous window; it starts at \(1.0\). `AdmissionControl` reads `RequestSource.State.arrivals` in the same phase, so the compiler orders `arrive` as `('RequestSource', 'AdmissionControl')`.

### 2. Balancer and workers

`LoadBalancer` uses the previous queue and active mask and repeatedly assigns each admitted request to the active worker with the smallest anticipated load (join-the-shortest-queue), producing assignments \(b_{i,t}\) with \(\sum_i b_{i,t} = a_t\).

`Workers` owns up to `n_max = 8` slots (`n_min = 2`), each with queue capacity \(C = 60\) and service rate \(\mu = 20\) requests per window. A starting worker becomes active after `startup_delay = 4` windows; scaling in cancels a start-up first, otherwise it stops the least-loaded active worker and drops its backlog. For an active worker the queue is bounded and overflow is dropped; completions are drawn \(r_{i,t} \sim \operatorname{Poisson}(\mu)\) and capped by the queue:

\[
\operatorname{served}_{i,t} = \min\left(q_{i,t}^{\mathrm{bounded}}, r_{i,t}\right),
\qquad
q_{i,t} = q_{i,t-1} + b_{i,t} - \operatorname{served}_{i,t} - d_{i,t},
\]

where \(d_{i,t}\) is the number of requests dropped at worker \(i\).

### 3. Autoscaler and overload control

`Monitor` computes the per-window aggregates

\[
Q_t = \sum_i q_{i,t}, \quad
K_t = M_t \mu, \quad
U_t = \frac{\sum_i \operatorname{served}_{i,t}}{K_t}, \quad
D_t = \frac{\sum_i d_{i,t}}{\max(1, a_t^{\mathrm{arr}})},
\]

where \(M_t\) is the number of active workers, and smooths the queue and latency estimate with \(\alpha = 0.25\):

\[
\hat q_t = \alpha Q_t + (1-\alpha)\hat q_{t-1},
\qquad
\hat \ell_t = \alpha\frac{Q_t}{\max(1, \sum_i \operatorname{served}_{i,t})}
  + (1-\alpha)\hat\ell_{t-1}.
\]

`overloaded` turns on when \(\hat q_t \ge 40\) or \(\hat\ell_t \ge 0.5\), and turns off only when \(\hat q_t \le 15\) and \(\hat\ell_t \le 0.2\). `saturated = overloaded and (active + starting >= n_max)`. `underloaded` is a one-window pulse after 12 consecutive calm windows with \(\hat q_t \le 10\), \(\hat\ell_t \le 0.25\), \(U_t \le 0.5\), more than \(n_{\min}\) active workers, and zero cool-down; taking it starts an 8-window cool-down.

`Autoscaler` moves the target worker count one step toward \([n_{\min}, n_{\max}]\) in `scale_out` and `scale_in`. `OverloadController` moves the admitted fraction by \(0.1\) per tick, clamped to \([0.5, 1.0]\):

\[
f_t =
\begin{cases}
\max(0.5, f_{t-1} - 0.1) & \text{in } \texttt{shed\_load},\\
\min(1.0, f_{t-1} + 0.1) & \text{in } \texttt{relax}.
\end{cases}
\]

Both nodes appear in two branch phases; the monitor flag that selected the branch decides the direction.

### 4. Logging

`Logger` records one `Sample` per window: arrivals, admitted and shed counts, per-worker assigned, queue, served, dropped, active and starting flags, target workers, admitted fraction, monitor aggregates and flags, and the branch name.

## Result

What was run: the default 600-window run with seed 0, plus the static and autoscaling-only baselines with the same seed:

```bash
uv run python -m examples.cluster_autoscaling.cluster_autoscaling
```

![Cluster autoscaling run](../assets/examples/cluster_autoscaling/cluster_autoscaling.svg#only-light)
![Cluster autoscaling run](../assets/examples/cluster_autoscaling/cluster_autoscaling-dark.svg#only-dark)

Printed output:

```text
compile_ok = True, verified = True
phase schedules: arrive=('RequestSource', 'AdmissionControl') | balance=('LoadBalancer',) | serve=('Workers',) | monitor=('Monitor',) | shed_load=('OverloadController',) | scale_out=('Autoscaler',) | scale_in=('Autoscaler',) | relax=('OverloadController',) | log=('Logger',)

[controlled autoscaling + load shedding]
  branches: shed_load=53, scale_out=6, scale_in=6, relax=535
  traffic : arrived=39365, served=32498, dropped=559, shed_admission=6306
  queues  : peak=321, mean=11.89, peak_latency=1.98, max_active_workers=8
[static baseline (4 workers, no controller)]
  branches: shed_load=0, scale_out=0, scale_in=0, relax=600
  traffic : arrived=39365, served=26452, dropped=12913, shed_admission=0
  queues  : peak=184, mean=41.81, peak_latency=2.37, max_active_workers=4
[autoscaling without load shedding]
  branches: shed_load=75, scale_out=6, scale_in=6, relax=513
  traffic : arrived=39365, served=34019, dropped=5344, shed_admission=0
  queues  : peak=349, mean=29.86, peak_latency=2.21, max_active_workers=8

figures written: docs/assets/examples/cluster_autoscaling/cluster_autoscaling.svg, docs/assets/examples/cluster_autoscaling/cluster_autoscaling-dark.svg, docs/assets/examples/cluster_autoscaling/cluster_autoscaling_graph.svg, docs/assets/examples/cluster_autoscaling/cluster_autoscaling_graph-dark.svg, docs/assets/examples/cluster_autoscaling/cluster_autoscaling.gif, docs/assets/examples/cluster_autoscaling/cluster_autoscaling-dark.gif
```

All three runs receive the same arrival sequence. The controlled cluster drops 559 requests at queues versus 12913 for the static four-worker baseline, sheds 6306 requests at admission, and keeps the mean queue at 11.89; the autoscaling-only baseline drops 5344 because scaling alone cannot absorb the peak.

## Run it

```bash
uv run python -m examples.cluster_autoscaling.cluster_autoscaling
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `600` | Number of observation windows. |
| `--seed` | `0` | Random seed of the arrival and service processes. |
| `--output-dir` | `docs/assets/examples/cluster_autoscaling` | Directory for the figure, the structure graph and the animation. |

The default run regenerates `cluster_autoscaling.svg` (light and dark), `cluster_autoscaling_graph.svg` (light and dark), and `cluster_autoscaling.gif` (light and dark) in the output directory.

## Source code

??? example "examples/cluster_autoscaling/cluster_autoscaling.py"

    ```python
    --8<-- "examples/cluster_autoscaling/cluster_autoscaling.py"
    ```
