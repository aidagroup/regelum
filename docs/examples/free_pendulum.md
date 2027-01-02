# Free Pendulum

A damped rigid-rod pendulum swings without torque while an observer extracts its angle features and a logger records the motion.

![Free pendulum animation](../assets/examples/free_pendulum/free_pendulum.gif#only-light)
![Free pendulum animation](../assets/examples/free_pendulum/free_pendulum-dark.gif#only-dark)

## What this example shows

A continuous plant described by an ordinary differential equation is wrapped in an `ODESystem`, and a discrete phase runs an `Observer` and a `Logger` that read the plant state. The tick is `plant` then `observe`. This is the smallest Regelum system with a continuous phase: one integrator, two discrete nodes and no guards. It exercises node state and input declarations, the continuous/discrete phase split, and the compile checks on phase schedules and tick termination.

## Where it comes from

- M. Towers, A. Kwiatkowski, J. Terry, J. U. Balis, G. De Cola, T. Deleu, M. Goulão, A. Kallinteris, M. Krimmel, A. KG, R. Perez-Vicente, A. Pierré, S. Schulhoff, J. J. Tai, H. Tan, O. G. Younis, "Gymnasium: A Standard Interface for Reinforcement Learning Environments", arXiv:2407.17032, 2024. [https://arxiv.org/abs/2407.17032](https://arxiv.org/abs/2407.17032) and the Gymnasium Pendulum documentation, [https://gymnasium.farama.org/environments/classic_control/pendulum/](https://gymnasium.farama.org/environments/classic_control/pendulum/) - the uniform-rod pendulum model and its gravity coefficient \(3g/(2\ell)\).
- The damping term, the downward angle convention, gravity, the rod length, the initial angle and the step size are written for this example.

## Structure

![Phase graph of the free pendulum](../assets/examples/free_pendulum/free_pendulum_graph.svg#only-light)
![Phase graph of the free pendulum](../assets/examples/free_pendulum/free_pendulum_graph-dark.svg#only-dark)

Every tick integrates the rod in `plant`, then runs `Observer` and `Logger` in `observe`, and ends. All 7 compile checks are verified.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `plant` | `ODESystem(FreePendulum)` | Integrates the angle and angular velocity over one base tick of \(0.01\) s. |
| `observe` | `Observer`, `Logger` | Publishes the angle features and appends one sample. |

## Steps

### 1. Plant

The plant is a uniform rigid rod of mass \(m\), length \(\ell\), pivoting at one end, so its moment of inertia is \(I = m\ell^2/3\). The angle \(\theta\) is measured from the downward vertical and \(\omega = \dot\theta\) is the angular velocity. With no input torque and linear angular damping \(d\),

\[
\dot{\theta} = \omega, \qquad
\dot{\omega} = -\frac{3g}{2\ell}\sin\theta - d\omega.
\]

`FreePendulum` is an `rg.ODENode` with state `theta` and `omega`. With \(g = 9.81\ \mathrm{m/s^2}\), \(\ell = 1.0\ \mathrm{m}\) and \(d = 0.08\ \mathrm{s^{-1}}\), its `dstate` method returns the right-hand side above and `rg.ODESystem` integrates it at `BASE_DT = "0.01"` s.

### 2. Observer

`Observer` is a discrete `rg.Node` that reads `FreePendulum.State.theta` and `FreePendulum.State.omega` and publishes `sin_angle`, `cos_angle` and `angular_velocity`. It shows how a node can expose derived quantities as state ports for later nodes in the same phase.

### 3. Scenario

The rod is released from rest at \(\theta_0 = 0.85\) rad from the downward vertical with angular velocity \(\omega_0 = 0.0\) rad/s. With no torque it swings and damps toward the downward equilibrium. The default run lasts 700 ticks (7 s).

| Part | Value |
| --- | --- |
| Initial angle | 0.85 rad from the downward vertical |
| Initial angular velocity | 0 rad/s |
| Default run | 700 ticks (7 s) |

### 4. Logging

`Logger` reads `rg.Clock.time`, the plant angle and the three observer ports, and appends one sample `(time, theta, sin_angle, cos_angle, angular_velocity)` to its own `samples` state.

## Result

What was run: the default 700-tick run (7 s of simulated time), no random seed:

```bash
uv run python -m examples.free_pendulum.free_pendulum
```

![Free pendulum result figure](../assets/examples/free_pendulum/free_pendulum.svg#only-light)
![Free pendulum result figure](../assets/examples/free_pendulum/free_pendulum-dark.svg#only-dark)

```text
compile_ok = True, verified = True
phase schedules: plant=('ODESystem',) | observe=('Observer', 'Logger')
time=7.00
theta=0.352454
sin(theta)=0.345202
cos(theta)=0.938528
omega=-1.627680
figure = docs/assets/examples/free_pendulum/free_pendulum.svg
```

The angle starts at \(0.85\) rad and oscillates toward the downward equilibrium with decreasing amplitude while the angular velocity changes sign every swing. The final sample is at \(t = 7.00\) s with \(\theta = 0.352454\) rad and \(\omega = -1.627680\) rad/s.

## Run it

```bash
uv run python -m examples.free_pendulum.free_pendulum
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `700` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/free_pendulum` | Where the figure, the structure graph and the animation are written. |

The default run regenerates `free_pendulum.svg`, `free_pendulum_graph.svg` and `free_pendulum.gif`, each with a dark twin, under the output directory.

The same model is available as a marimo notebook: [Open in molab](https://molab.marimo.io/github/aidagroup/regelum/blob/main/examples/free_pendulum/rg-examples-free-pendulum.py){ .md-button target="_blank" }

## Source code

??? example "examples/free_pendulum/free_pendulum.py"

    ```python
    --8<-- "examples/free_pendulum/free_pendulum.py"
    ```
