# Underwater Vehicle

An underwater vehicle with two thrusters goes around a contaminated zone and surfaces under a boat; guards select the guidance law of every tick.

![Underwater vehicle animation](../assets/examples/underwater_vehicle/underwater_vehicle.gif#only-light)
![Underwater vehicle animation](../assets/examples/underwater_vehicle/underwater_vehicle-dark.gif#only-dark)

## What this example shows

The vehicle starts near the bottom, to the left of the opening in the surface. The straight way up leads through a contaminated zone. A `Navigator` latches two flags, "the zone is passed" and "the vehicle is in the opening", and the guards choose one of three guidance phases: `detour`, `ascend` or `dock`. Each phase runs its own `Guidance` node, and one `Actuator` turns the demanded force into the two thrusts. The same system without the detour gives the comparison: it surfaces earlier and crosses the zone.

The red arrow in the animation is the main thrust along the body axis, the blue arrow is the lateral thrust.

## Where it comes from

- G. Malaniya, A. Bolychev, P. Osinenko, "A Universal Policy Wrapper With Guarantees", IEEE Access, 2026. [DOI](https://doi.org/10.1109/ACCESS.2026.3747895) - the vehicle, its parameters, the contaminated zone and the opening in the surface.
- The numbers are read from the benchmark `auv` of [`examples/rl/benchmarks`](rl_benchmarks.md#the-seven-environments), where TD3, SAC and PPO are trained on the same vehicle.
- The navigator, the guidance laws, the attitude loop, the gains and the detour point are written for this example.

## Structure

![Phase graph of the underwater vehicle](../assets/examples/underwater_vehicle/underwater_vehicle_graph.svg#only-light)
![Phase graph of the underwater vehicle](../assets/examples/underwater_vehicle/underwater_vehicle_graph-dark.svg#only-dark)

| Phase | Nodes | What happens |
| --- | --- | --- |
| `sense` | `Navigator` | Latches `clear` and `surfaced` from the position. |
| `detour` | `DetourGuidance`, `Actuator` | Pulls the vehicle to the point right of the zone. |
| `ascend` | `AscendGuidance`, `Actuator` | Pulls the vehicle up to the opening. |
| `dock` | `DockGuidance`, `Actuator` | Holds the vehicle in the opening. |
| `plant` | `ODESystem(VehicleODE)` | Integrates the motion under the held thrusts. |
| `log` | `Logger` | Appends one sample per tick. |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `surfaced` | `surfaced` | `dock` |
| `zone-passed` | `clear & ~surfaced` | `ascend` |
| `zone-ahead` | else | `detour` |

## Steps

### 1. Plant

`VehicleODE` is a planar rigid body with position \((x, y)\), attitude \(\theta\), velocities \((v_x, v_y, \omega)\), main thrust \(F_\parallel \in [-1, 1]\) N along the body axis and lateral thrust \(F_\perp \in [-0.5, 0.5]\) N:

\[
m\dot v = R(\theta)\begin{pmatrix}F_\parallel\\ F_\perp\end{pmatrix} - c\,\lVert v\rVert v - \begin{pmatrix}0\\ g\end{pmatrix},
\qquad I\dot\omega = \ell F_\perp,
\]

with \(m = 1\) kg, \(I = 0.1\) kg m², \(c = 0.05\), the sinking force \(g = 0.5\) N and the lever arm \(\ell = 0.2\) m. The contaminated zone is \(x/0.81 + (y-2)^2/0.36 \le 1\); the opening is \(\lvert x\rvert \le 0.4\) at \(y = 4\) m.

### 2. Guidance and control

A `Guidance` node demands the force that pulls the vehicle to its target \(p^*\), damps the motion and carries the weight:

\[
F = \operatorname{sat}_{0.75}\bigl(0.6\,(p^* - p)\bigr) - 1.3\,v + (0, g)^\top .
\]

The `Actuator` turns the nose along \(F\) with the lateral thrust and applies the projection of \(F\) on the body axis as the main thrust:

\[
F_\perp = \frac{I}{\ell}\Bigl(12\,\operatorname{wrap}(\angle F - \theta) - 6\,\omega\Bigr), \qquad F_\parallel = F_x\cos\theta + F_y\sin\theta,
\]

both saturated at the thrust bounds.

### 3. Scenario

| Part | Value |
| --- | --- |
| Initial state | \((-1.1, 0.45)\) m, nose up, at rest |
| Detour point | \((1.7, 1.1)\) m |
| The zone counts as passed | \(x \ge 1.15\) m and \(y \ge 0.9\) m |
| Default run | 800 ticks (16 s) |

### 4. Logging

`Logger` appends the time, the state, the thrusts, the mode and whether the vehicle is inside the zone.

## Result

What was run: the default 800-tick run (16 s of simulated time), once with and once without the detour, no random seed:

```bash
uv run python -m examples.robots.underwater_vehicle
```

![Underwater vehicle result figure](../assets/examples/underwater_vehicle/underwater_vehicle.svg#only-light)
![Underwater vehicle result figure](../assets/examples/underwater_vehicle/underwater_vehicle-dark.svg#only-dark)

```text
compile_ok = True, verified = True
phase schedules: sense=('Navigator',) | detour=('DetourGuidance', 'Actuator') | ascend=('AscendGuidance', 'Actuator') | dock=('DockGuidance', 'Actuator') | plant=('ODESystem',) | log=('Logger',)

with the detour:
  surfaced at t = 13.24 s
  time in the contaminated zone = 0.00 s
  final position = (0.029, 4.071) m
  ticks per mode: detour 270, ascend 391, dock 139
straight ascent:
  surfaced at t = 9.02 s
  time in the contaminated zone = 3.06 s
  final position = (-0.000, 4.051) m
  ticks per mode: detour 0, ascend 450, dock 350
figure = docs/assets/examples/underwater_vehicle/underwater_vehicle.svg
```

With the detour the vehicle surfaces in the opening after 13.24 s and spends no time in the contaminated zone. The straight ascent takes 9.02 s, of which 3.06 s are inside the zone.

## Run it

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `800` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/underwater_vehicle` | Where the figure, the structure graph and the animation are written. |

The default run regenerates `underwater_vehicle.svg`, `underwater_vehicle_graph.svg` and `underwater_vehicle.gif`, each with a dark twin, under the output directory.

## Source code

??? example "examples/robots/underwater_vehicle.py"

    ```python
    --8<-- "examples/robots/underwater_vehicle.py"
    ```
