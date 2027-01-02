# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "casadi>=3.7.2",
#     "marimo>=0.23.5",
#     "matplotlib>=3.10.0",
#     "numpy>=2.3.0",
#     "regelum>=0.3.1",
# ]
# ///
import marimo

__generated_with = "0.23.5"
app = marimo.App(width="full")


@app.cell
def _():
    import math
    from typing import cast

    import casadi as ca
    import matplotlib.pyplot as plt
    import numpy as np

    import regelum as rg

    return ca, cast, math, np, plt, rg


@app.cell
def _(ca, cast, math, np, rg):
    class PendulumODE(rg.ODENode):
        mass: float = 1.0
        length: float = 1.0
        gravity: float = 9.81

        def __init__(self, theta0: float, omega0: float):
            self.theta0 = theta0
            self.omega0 = omega0

        class State(rg.NodeState):
            theta: float = rg.var(init=lambda self: cast(PendulumODE, self).theta0)
            omega: float = rg.var(init=lambda self: cast(PendulumODE, self).omega0)

        def dstate(
            self,
            state: State,
            tau: float = rg.src(lambda: Controller.State.tau),
        ) -> State:
            tau_c = 3.0 / (self.mass * self.length**2)
            g_c = (3.0 * self.gravity) / (2.0 * self.length)
            return self.State(
                theta=state.omega,
                omega=g_c * ca.sin(state.theta) + tau_c * tau,
            )

    class Observer(rg.Node):
        class State(rg.NodeState):
            sin_theta: float
            cos_theta: float
            omega: float

        class Inputs(rg.NodeInputs):
            theta: float = rg.src(PendulumODE.State.theta)
            omega: float = rg.src(PendulumODE.State.omega)

        def update(self, inputs: Inputs) -> State:
            return self.State(
                sin_theta=math.sin(inputs.theta),
                cos_theta=math.cos(inputs.theta),
                omega=inputs.omega,
            )

    class Controller(rg.Node):
        dt: str = "0.05"
        tau_max: float = 4.0

        def __init__(self, kp: float, kd: float):
            self.kp = kp
            self.kd = kd

        class State(rg.NodeState):
            tau: float

        def update(
            self,
            sin_theta: float = rg.src(Observer.State.sin_theta),
            cos_theta: float = rg.src(Observer.State.cos_theta),
            omega: float = rg.src(Observer.State.omega),
        ) -> State:
            theta = math.atan2(sin_theta, cos_theta)
            raw = -self.kp * theta - self.kd * omega
            tau = float(np.clip(raw, -self.tau_max, self.tau_max))
            return self.State(tau=tau)

    class Logger(rg.Node):
        class State(rg.NodeState):
            samples: list[tuple[float, float, float, float]] = rg.var(init=list)

        def update(
            self,
            state: State,
            time: float = rg.src(rg.Clock.time),
            theta: float = rg.src(PendulumODE.State.theta),
            omega: float = rg.src(PendulumODE.State.omega),
            tau: float = rg.src(Controller.State.tau),
        ) -> State:
            state.samples.append((time, theta, omega, tau))
            return self.State(samples=state.samples)

    def run(
        theta0: float = math.pi,
        omega0: float = 0.0,
        kp: float = 14.0,
        kd: float = 4.0,
        steps: int = 700,
    ) -> list[tuple[float, float, float, float]]:
        pendulum = PendulumODE(theta0=theta0, omega0=omega0)
        plant = rg.ODESystem(nodes=(pendulum,), dt="0.01")
        observer = Observer()
        controller = Controller(kp=kp, kd=kd)
        logger = Logger()

        system = rg.PhasedReactiveSystem(
            phases=[
                rg.Phase(
                    "observe_and_control",
                    nodes=(observer, controller, logger),
                    transitions=(rg.Goto("plant"),),
                    is_initial=True,
                ),
                rg.Phase(
                    "plant",
                    nodes=(plant,),
                    transitions=(rg.Goto(rg.terminate),),
                ),
            ],
        )
        system.run(steps)
        return cast(
            list[tuple[float, float, float, float]],
            system.read(Logger.State.samples),
        )

    return (run,)


@app.cell
def _(run):
    import sys
    from pathlib import Path

    root = Path.cwd()
    while not (root / "examples" / "figstyle.py").exists() and root.parent != root:
        root = root.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from examples.controlled_pendulum.controlled_pendulum import build_system, draw

    samples = run()
    fig = draw(build_system(), samples)
    fig
    return


if __name__ == "__main__":
    app.run()
