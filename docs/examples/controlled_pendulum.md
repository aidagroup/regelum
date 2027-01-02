# Controlled Pendulum

A sampled PD controller swings a torque-driven rigid rod up from the hanging position and holds it upright.

![Controlled pendulum animation](../assets/examples/controlled_pendulum/controlled_pendulum.gif#only-light)
![Controlled pendulum animation](../assets/examples/controlled_pendulum/controlled_pendulum-dark.gif#only-dark)

## What this example shows

A continuous rod plant runs at \(100\) Hz while a discrete controller updates its torque at \(20\) Hz, so the plant reads the held torque between controller updates. The phase graph is `observe_and_control` then `plant`: in the first phase an observer extracts angle features, the controller computes a saturated PD torque, and the logger records the state; the second phase integrates the rod. The example exercises a mixed continuous/discrete phase schedule, sampled-and-held controller state, and the compile checks on phase order and tick termination.

## Where it comes from

- M. Towers, A. Kwiatkowski, J. Terry, J. U. Balis, G. De Cola, T. Deleu, M. Goulão, A. Kallinteris, M. Krimmel, A. KG, R. Perez-Vicente, A. Pierré, S. Schulhoff, J. J. Tai, H. Tan, O. G. Younis, "Gymnasium: A Standard Interface for Reinforcement Learning Environments", arXiv:2407.17032, 2024. [https://arxiv.org/abs/2407.17032](https://arxiv.org/abs/2407.17032) and the Gymnasium Pendulum documentation, [https://gymnasium.farama.org/environments/classic_control/pendulum/](https://gymnasium.farama.org/environments/classic_control/pendulum/) - the uniform-rod pendulum model with the angle normalized so that \(0\) is upright, a positive counter-clockwise torque, and the gravity and torque coefficients.
- The gravity value \(9.81\ \mathrm{m/s^2}\), the gains, the torque limit, the \(100\) Hz plant and \(20\) Hz controller steps, and the initial hanging state are written for this example.

## Structure

![Phase graph of the controlled pendulum](../assets/examples/controlled_pendulum/controlled_pendulum_graph.svg#only-light)
![Phase graph of the controlled pendulum](../assets/examples/controlled_pendulum/controlled_pendulum_graph-dark.svg#only-dark)

Every tick runs `Observer`, `Controller` and `Logger` in `observe_and_control`, then integrates the rod in `plant`. All 7 compile checks are verified.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `observe_and_control` | `Observer`, `Controller`, `Logger` | Computes angle features, the clipped PD torque and one sample. |
| `plant` | `ODESystem(PendulumODE)` | Integrates the rod with the latest committed torque over \(0.01\) s. |

## Steps

### 1. Plant

`PendulumODE` is a uniform rod of mass \(m\) and length \(\ell\) around the upright position \(\theta = 0\). Its moment of inertia is \(I = m\ell^2/3\); \(\omega = \dot\theta\) is the angular velocity and \(\tau\) is the pivot torque:

\[
\dot{\theta} = \omega, \qquad
\dot{\omega} = \frac{3g}{2\ell}\sin\theta + \frac{3}{m\ell^2}\tau.
\]

With \(m = 1.0\ \mathrm{kg}\), \(\ell = 1.0\ \mathrm{m}\) and \(g = 9.81\ \mathrm{m/s^2}\), the node is an `rg.ODENode` that reads `Controller.State.tau`; `rg.ODESystem` integrates it at `PLANT_DT = "0.01"` s.

### 2. Controller

`Observer` publishes `sin_theta = sin(theta)`, `cos_theta = cos(theta)` and `omega`. `Controller` runs at `CONTROL_DT = "0.05"` s, recovers the wrapped angle with `atan2(sin_theta, cos_theta)`, and computes the clipped PD torque with `KP = 14.0` N m/rad, `KD = 4.0` N m s/rad and `TORQUE_MAX = 4.0` N m:

\[
\tau = \operatorname{clip}_{[-\tau_{\max},\ \tau_{\max}]}
\left(-k_p \operatorname{atan2}(\sin\theta, \cos\theta) - k_d \omega\right).
\]

`Controller.State.tau` is sampled and held for five plant ticks at a time, giving the step-shaped torque trace in the result figure.

### 3. Scenario

The rod starts hanging down at \(\theta_0 = \pi\) rad with zero angular velocity and is driven upright. The default run lasts 700 ticks.

| Part | Value |
| --- | --- |
| Initial angle | \(\pi\) rad from the upright position (hanging down) |
| Initial angular velocity | 0 rad/s |
| Default run | 700 ticks |

### 4. Logging

`Logger` reads `rg.Clock.time`, the plant angle and angular velocity, and the held controller torque, and appends `(time, theta, omega, tau)` every tick.

## Result

What was run: the default 700-tick run (7 s of simulated time), no random seed:

```bash
uv run python -m examples.controlled_pendulum.controlled_pendulum
```

![Controlled pendulum result figure](../assets/examples/controlled_pendulum/controlled_pendulum.svg#only-light)
![Controlled pendulum result figure](../assets/examples/controlled_pendulum/controlled_pendulum-dark.svg#only-dark)

```text
compile_ok = True, verified = True
phase schedules: observe_and_control=('Observer', 'Controller', 'Logger') | plant=('ODESystem',)
time=6.99
theta=0.000000
omega=-0.000000
tau=-0.000000
figure = docs/assets/examples/controlled_pendulum/controlled_pendulum.svg
```

The rod starts hanging at \(\theta = \pi\), the torque saturates at \(-4\) N m and swings it upright, and the controller then holds \(\theta \approx 0\) with zero torque. The final sample has `theta = 0.000000`, `omega = -0.000000` and `tau = -0.000000` (zero to six decimal places).

## Run it

```bash
uv run python -m examples.controlled_pendulum.controlled_pendulum
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--theta0` | `pi` (`3.141592653589793`) | Initial angle from the upright position, in radians. |
| `--omega0` | `0.0` | Initial angular velocity, in radians per second. |
| `--kp` | `14.0` | Proportional gain of the PD controller. |
| `--kd` | `4.0` | Derivative gain of the PD controller. |
| `--steps` | `700` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/controlled_pendulum` | Where the figure, the structure graph and the animation are written. |

The default run regenerates `controlled_pendulum.svg`, `controlled_pendulum_graph.svg` and `controlled_pendulum.gif`, each with a dark twin, under the output directory.

The same model is available as a marimo notebook: [Open in molab](https://molab.marimo.io/github/aidagroup/regelum/blob/main/examples/controlled_pendulum/rg-examples-controlled-pendulum.py){ .md-button target="_blank" }

## Source code

??? example "examples/controlled_pendulum/controlled_pendulum.py"

    ```python
    --8<-- "examples/controlled_pendulum/controlled_pendulum.py"
    ```
