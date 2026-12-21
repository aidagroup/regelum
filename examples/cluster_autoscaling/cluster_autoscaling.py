"""Cluster autoscaling with admission control as a phased reactive system.

Each tick is one observation window of ``TICK_SECONDS``.  Requests arrive from
a time-varying source, admission control may shed a fraction, the load balancer
splits admitted requests over the active workers, the workers serve them from
bounded queues, and the monitor turns the window aggregates into Boolean flags.
The flags select one control branch: scale out, scale in, shed load, or relax
the admission fraction.  Every control action is written to state and takes
effect in the following windows, so the model is a closed feedback loop.

Phase graph of one tick::

    arrive (init) -> balance -> serve -> monitor -+-[saturated]---> shed_load --+
                                                  +-[overloaded]--> scale_out --+
                                                  +-[underloaded]-> scale_in ---+--> log -> terminate
                                                  +-[else]---------> relax ------+
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import NamedTuple, cast

import numpy as np
from matplotlib.figure import Figure

import regelum as rg
from examples.utils import figstyle

TICK_SECONDS = 1.0
DEFAULT_N_MIN = 2
DEFAULT_N_MAX = 8
DEFAULT_QUEUE_CAPACITY = 60
DEFAULT_SERVICE_RATE = 20.0
DEFAULT_STARTUP_DELAY = 4
DEFAULT_MIN_ADMITTED_FRACTION = 0.5
DEFAULT_ADMITTED_STEP = 0.1
DEFAULT_QUEUE_OVERLOAD_THRESHOLD = 40.0
DEFAULT_QUEUE_RELEASE_THRESHOLD = 15.0
DEFAULT_LATENCY_OVERLOAD_THRESHOLD = 0.5
DEFAULT_LATENCY_RELEASE_THRESHOLD = 0.2
DEFAULT_UNDERLOAD_QUEUE_THRESHOLD = 10.0
DEFAULT_UNDERLOAD_LATENCY_THRESHOLD = 0.25
DEFAULT_UNDERLOAD_UTILIZATION_THRESHOLD = 0.5
DEFAULT_UNDERLOAD_PATIENCE = 12
DEFAULT_SCALE_IN_COOLDOWN = 8
DEFAULT_STEPS = 600
DEFAULT_SEED = 0
DEFAULT_OUTPUT = Path("docs/assets/examples/cluster_autoscaling/cluster_autoscaling.svg")


class RequestSource(rg.Node):
    """Time-varying arrival rate with a periodic profile, a surge and noise.

    The expected per-window rate is a slow periodic baseline, multiplied by a
    scripted surge factor and by a shorter peak factor.  The published number
    of arrivals is a Poisson sample around that rate with a seeded generator.
    """

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)

    class State(rg.NodeState):
        arrival_rate: float = rg.var(init=0.0)
        arrivals: int = rg.var(init=0)

    def __init__(
        self,
        *,
        seed: int = DEFAULT_SEED,
        base_rate: float = 30.0,
        seasonal_amplitude: float = 5.0,
        seasonal_period: float = 180.0,
        surge_start: int = 160,
        surge_end: int = 320,
        surge_factor: float = 4.0,
        peak_start: int = 210,
        peak_end: int = 255,
        peak_factor: float = 2.0,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.base_rate = base_rate
        self.seasonal_amplitude = seasonal_amplitude
        self.seasonal_period = seasonal_period
        self.surge_start = surge_start
        self.surge_end = surge_end
        self.surge_factor = surge_factor
        self.peak_start = peak_start
        self.peak_end = peak_end
        self.peak_factor = peak_factor
        self.rng = np.random.default_rng(seed)

    def update(self, inputs: Inputs) -> State:
        phase = 2.0 * math.pi * inputs.tick / self.seasonal_period
        rate = self.base_rate + self.seasonal_amplitude * math.sin(phase)
        if self.surge_start <= inputs.tick < self.surge_end:
            rate *= self.surge_factor
        if self.peak_start <= inputs.tick < self.peak_end:
            rate *= self.peak_factor
        rate = max(rate, 0.0)
        arrivals = int(self.rng.poisson(rate))
        return self.State(arrival_rate=rate, arrivals=arrivals)


class AdmissionControl(rg.Node):
    """Admits a fraction of the arrivals and counts the shed ones."""

    class Inputs(rg.NodeInputs):
        arrivals: int = rg.src(lambda: RequestSource.State.arrivals)
        admitted_fraction: float = rg.src(lambda: OverloadController.State.admitted_fraction)

    class State(rg.NodeState):
        admitted: int = rg.var(init=0)
        shed: int = rg.var(init=0)

    def update(self, inputs: Inputs) -> State:
        fraction = min(1.0, max(0.0, inputs.admitted_fraction))
        admitted = int(math.floor(inputs.arrivals * fraction + 0.5))
        admitted = min(inputs.arrivals, max(0, admitted))
        return self.State(admitted=admitted, shed=inputs.arrivals - admitted)


class LoadBalancer(rg.Node):
    """Join-the-shortest-queue split of admitted requests over active workers.

    The routing decision uses the queue lengths and the active mask from the
    previous window, because the workers node runs later in the same tick.
    """

    class Inputs(rg.NodeInputs):
        admitted: int = rg.src(AdmissionControl.State.admitted)
        queues: list[int] = rg.src(lambda: Workers.State.queue)
        active: list[bool] = rg.src(lambda: Workers.State.active)

    class State(rg.NodeState):
        assignments: list[int] = rg.var(
            init=lambda self: [0] * cast(LoadBalancer, self).n_max,
        )

    def __init__(self, *, n_max: int = DEFAULT_N_MAX, name: str | None = None) -> None:
        super().__init__(name=name)
        self.n_max = n_max

    def update(self, inputs: Inputs) -> State:
        assignments = [0] * self.n_max
        active_indices = [index for index, is_active in enumerate(inputs.active) if is_active]
        if active_indices:
            loads = [int(queue) for queue in inputs.queues]
            for _ in range(max(0, inputs.admitted)):
                chosen = min(active_indices, key=lambda index: (loads[index], index))
                assignments[chosen] += 1
                loads[chosen] += 1
        return self.State(assignments=assignments)


class Workers(rg.Node):
    """A pool of worker slots with bounded queues and a start-up delay.

    Each active worker serves a stochastic number of requests per window (a
    Poisson sample capped by its queue).  Workers outside the target start up
    after ``startup_delay`` windows; scaling in cancels a start-up first and
    otherwise stops the least-loaded active worker, dropping its backlog.
    """

    class Inputs(rg.NodeInputs):
        assignments: list[int] = rg.src(LoadBalancer.State.assignments)
        target_workers: int = rg.src(lambda: Autoscaler.State.target_workers)
        prev_queue: list[int] = rg.src(lambda: Workers.State.queue)
        prev_active: list[bool] = rg.src(lambda: Workers.State.active)
        prev_starting: list[bool] = rg.src(lambda: Workers.State.starting)
        prev_startup_left: list[int] = rg.src(lambda: Workers.State.startup_left)

    class State(rg.NodeState):
        queue: list[int] = rg.var(
            init=lambda self: [0] * cast(Workers, self).n_max,
        )
        active: list[bool] = rg.var(
            init=lambda self: [
                index < cast(Workers, self).n_min for index in range(cast(Workers, self).n_max)
            ],
        )
        starting: list[bool] = rg.var(
            init=lambda self: [False] * cast(Workers, self).n_max,
        )
        startup_left: list[int] = rg.var(
            init=lambda self: [0] * cast(Workers, self).n_max,
        )
        served: list[int] = rg.var(
            init=lambda self: [0] * cast(Workers, self).n_max,
        )
        dropped: list[int] = rg.var(
            init=lambda self: [0] * cast(Workers, self).n_max,
        )

    def __init__(
        self,
        *,
        n_max: int = DEFAULT_N_MAX,
        n_min: int = DEFAULT_N_MIN,
        queue_capacity: int = DEFAULT_QUEUE_CAPACITY,
        service_rate: float = DEFAULT_SERVICE_RATE,
        startup_delay: int = DEFAULT_STARTUP_DELAY,
        seed: int = DEFAULT_SEED,
        name: str | None = None,
    ) -> None:
        if not 1 <= n_min <= n_max:
            raise ValueError("worker bounds must satisfy 1 <= n_min <= n_max")
        super().__init__(name=name)
        self.n_max = n_max
        self.n_min = n_min
        self.queue_capacity = queue_capacity
        self.service_rate = service_rate
        self.startup_delay = startup_delay
        self.rng = np.random.default_rng(seed + 1009)

    def update(self, inputs: Inputs) -> State:
        queue = [int(value) for value in inputs.prev_queue]
        active = [bool(value) for value in inputs.prev_active]
        starting = [bool(value) for value in inputs.prev_starting]
        startup_left = [int(value) for value in inputs.prev_startup_left]
        served = [0] * self.n_max
        dropped = [0] * self.n_max

        for index in range(self.n_max):
            if starting[index]:
                startup_left[index] -= 1
                if startup_left[index] <= 0:
                    starting[index] = False
                    startup_left[index] = 0
                    active[index] = True

        target = min(self.n_max, max(self.n_min, int(inputs.target_workers)))
        slots = sum(1 for index in range(self.n_max) if active[index] or starting[index])

        while slots < target:
            index = next(i for i in range(self.n_max) if not active[i] and not starting[i])
            starting[index] = True
            startup_left[index] = self.startup_delay
            slots += 1

        while slots > target:
            starting_indices = [i for i in range(self.n_max) if starting[i]]
            if starting_indices:
                index = starting_indices[-1]
                starting[index] = False
                startup_left[index] = 0
            else:
                active_indices = [i for i in range(self.n_max) if active[i]]
                index = min(active_indices, key=lambda i: (queue[i], -i))
                active[index] = False
                dropped[index] += queue[index]
                queue[index] = 0
            slots -= 1

        for index in range(self.n_max):
            assigned = int(inputs.assignments[index]) if index < len(inputs.assignments) else 0
            if not active[index]:
                dropped[index] += assigned
                if queue[index] > 0:
                    dropped[index] += queue[index]
                    queue[index] = 0
                continue
            total = queue[index] + assigned
            overflow = max(0, total - self.queue_capacity)
            if overflow:
                dropped[index] += overflow
                total -= overflow
            queue[index] = total

        for index in range(self.n_max):
            if not active[index]:
                continue
            completions = int(self.rng.poisson(self.service_rate))
            done = min(queue[index], completions)
            served[index] = done
            queue[index] -= done

        return self.State(
            queue=queue,
            active=active,
            starting=starting,
            startup_left=startup_left,
            served=served,
            dropped=dropped,
        )


class Monitor(rg.Node):
    """Computes window aggregates and symbolic-guard-friendly control flags.

    The queue length and latency estimate are exponentially smoothed.  The
    ``overloaded`` flag uses opposite thresholds to turn on and off, and
    ``underloaded`` requires a run of calm windows plus a cool-down after each
    scale-in pulse.  ``saturated`` is a stricter ``overloaded`` with no unused
    worker slots left.
    """

    class Inputs(rg.NodeInputs):
        queues: list[int] = rg.src(lambda: Workers.State.queue)
        active: list[bool] = rg.src(lambda: Workers.State.active)
        starting: list[bool] = rg.src(lambda: Workers.State.starting)
        served: list[int] = rg.src(lambda: Workers.State.served)
        dropped: list[int] = rg.src(lambda: Workers.State.dropped)
        arrivals: int = rg.src(lambda: RequestSource.State.arrivals)
        prev_queue_smoothed: float = rg.src(lambda: Monitor.State.queue_smoothed)
        prev_latency: float = rg.src(lambda: Monitor.State.latency)
        prev_overloaded: bool = rg.src(lambda: Monitor.State.overloaded)
        prev_underload_streak: int = rg.src(lambda: Monitor.State.underload_streak)
        prev_cooldown: int = rg.src(lambda: Monitor.State.cooldown)

    class State(rg.NodeState):
        total_queue: int = rg.var(init=0)
        queue_smoothed: float = rg.var(init=0.0)
        capacity: float = rg.var(init=0.0)
        utilization: float = rg.var(init=0.0)
        drop_rate: float = rg.var(init=0.0)
        latency: float = rg.var(init=0.0)
        overloaded: bool = rg.var(init=False)
        saturated: bool = rg.var(init=False)
        underloaded: bool = rg.var(init=False)
        underload_streak: int = rg.var(init=0)
        cooldown: int = rg.var(init=0)

    def __init__(
        self,
        *,
        n_min: int = DEFAULT_N_MIN,
        n_max: int = DEFAULT_N_MAX,
        service_rate: float = DEFAULT_SERVICE_RATE,
        smoothing: float = 0.25,
        queue_overload_threshold: float = DEFAULT_QUEUE_OVERLOAD_THRESHOLD,
        queue_release_threshold: float = DEFAULT_QUEUE_RELEASE_THRESHOLD,
        latency_overload_threshold: float = DEFAULT_LATENCY_OVERLOAD_THRESHOLD,
        latency_release_threshold: float = DEFAULT_LATENCY_RELEASE_THRESHOLD,
        underload_queue_threshold: float = DEFAULT_UNDERLOAD_QUEUE_THRESHOLD,
        underload_latency_threshold: float = DEFAULT_UNDERLOAD_LATENCY_THRESHOLD,
        underload_utilization_threshold: float = DEFAULT_UNDERLOAD_UTILIZATION_THRESHOLD,
        underload_patience: int = DEFAULT_UNDERLOAD_PATIENCE,
        scale_in_cooldown: int = DEFAULT_SCALE_IN_COOLDOWN,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.n_min = n_min
        self.n_max = n_max
        self.service_rate = service_rate
        self.smoothing = smoothing
        self.queue_overload_threshold = queue_overload_threshold
        self.queue_release_threshold = queue_release_threshold
        self.latency_overload_threshold = latency_overload_threshold
        self.latency_release_threshold = latency_release_threshold
        self.underload_queue_threshold = underload_queue_threshold
        self.underload_latency_threshold = underload_latency_threshold
        self.underload_utilization_threshold = underload_utilization_threshold
        self.underload_patience = underload_patience
        self.scale_in_cooldown = scale_in_cooldown

    def update(self, inputs: Inputs) -> State:
        active_count = sum(1 for is_active in inputs.active if is_active)
        starting_count = sum(1 for is_starting in inputs.starting if is_starting)
        total_queue = sum(int(value) for value in inputs.queues)
        served_total = sum(int(value) for value in inputs.served)
        dropped_total = sum(int(value) for value in inputs.dropped)
        capacity = active_count * self.service_rate
        utilization = served_total / capacity if capacity > 0.0 else 0.0
        drop_rate = dropped_total / max(1, inputs.arrivals)

        alpha = self.smoothing
        queue_smoothed = alpha * total_queue + (1.0 - alpha) * inputs.prev_queue_smoothed
        instant_latency = total_queue / max(1.0, float(served_total))
        latency = alpha * instant_latency + (1.0 - alpha) * inputs.prev_latency

        if inputs.prev_overloaded:
            overloaded = not (
                queue_smoothed <= self.queue_release_threshold
                and latency <= self.latency_release_threshold
            )
        else:
            overloaded = (
                queue_smoothed >= self.queue_overload_threshold
                or latency >= self.latency_overload_threshold
            )

        saturated = overloaded and (active_count + starting_count >= self.n_max)

        cooldown = max(0, inputs.prev_cooldown - 1)
        streak = inputs.prev_underload_streak
        below_low = (
            queue_smoothed <= self.underload_queue_threshold
            and latency <= self.underload_latency_threshold
            and utilization <= self.underload_utilization_threshold
        )
        can_scale_in = active_count > self.n_min
        if not overloaded and below_low and can_scale_in and cooldown == 0:
            streak += 1
        else:
            streak = 0

        underloaded = False
        if streak >= self.underload_patience:
            underloaded = True
            streak = 0
            cooldown = self.scale_in_cooldown

        return self.State(
            total_queue=total_queue,
            queue_smoothed=queue_smoothed,
            capacity=capacity,
            utilization=utilization,
            drop_rate=drop_rate,
            latency=latency,
            overloaded=overloaded,
            saturated=saturated,
            underloaded=underloaded,
            underload_streak=streak,
            cooldown=cooldown,
        )


class Autoscaler(rg.Node):
    """Owns the target number of worker slots.

    The same update runs in ``scale_out`` and ``scale_in``; the monitor flag
    selected by the branch decides the direction.  The new target is read by
    the workers node in the following window.
    """

    class Inputs(rg.NodeInputs):
        previous: int = rg.src(lambda: Autoscaler.State.target_workers)
        overloaded: bool = rg.src(Monitor.State.overloaded)
        underloaded: bool = rg.src(Monitor.State.underloaded)

    class State(rg.NodeState):
        target_workers: int = rg.var(
            init=lambda self: cast(Autoscaler, self).initial_workers,
        )

    def __init__(
        self,
        *,
        n_min: int = DEFAULT_N_MIN,
        n_max: int = DEFAULT_N_MAX,
        initial_workers: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.n_min = n_min
        self.n_max = n_max
        self.initial_workers = n_min if initial_workers is None else initial_workers

    def update(self, inputs: Inputs) -> State:
        target = int(inputs.previous)
        if inputs.underloaded:
            target = max(self.n_min, target - 1)
        elif inputs.overloaded:
            target = min(self.n_max, target + 1)
        return self.State(target_workers=target)


class OverloadController(rg.Node):
    """Owns the admitted fraction.

    In ``shed_load`` the monitor is saturated, so the fraction is lowered by
    one step down to the floor.  In ``relax`` the monitor is calm, so it is
    raised back by one step up to one.
    """

    class Inputs(rg.NodeInputs):
        previous: float = rg.src(lambda: OverloadController.State.admitted_fraction)
        saturated: bool = rg.src(Monitor.State.saturated)

    class State(rg.NodeState):
        admitted_fraction: float = rg.var(
            init=lambda self: cast(OverloadController, self).initial_fraction,
        )

    def __init__(
        self,
        *,
        initial_fraction: float = 1.0,
        min_fraction: float = DEFAULT_MIN_ADMITTED_FRACTION,
        max_fraction: float = 1.0,
        step: float = DEFAULT_ADMITTED_STEP,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.initial_fraction = initial_fraction
        self.min_fraction = min_fraction
        self.max_fraction = max_fraction
        self.step = step

    def update(self, inputs: Inputs) -> State:
        fraction = float(inputs.previous)
        if inputs.saturated:
            fraction -= self.step
        else:
            fraction += self.step
        fraction = min(self.max_fraction, max(self.min_fraction, fraction))
        fraction = round(fraction, 6)
        return self.State(admitted_fraction=fraction)


class Sample(NamedTuple):
    """One logged observation window."""

    tick: int
    arrival_rate: float
    arrivals: int
    admitted: int
    shed: int
    assigned: tuple[int, ...]
    queue: tuple[int, ...]
    served: tuple[int, ...]
    dropped: tuple[int, ...]
    active: tuple[bool, ...]
    starting: tuple[bool, ...]
    target_workers: int
    admitted_fraction: float
    total_queue: int
    queue_smoothed: float
    capacity: float
    utilization: float
    drop_rate: float
    latency: float
    overloaded: bool
    saturated: bool
    underloaded: bool
    branch: str


class Logger(rg.Node):
    """Appends one record per window to the history carried in state."""

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        arrival_rate: float = rg.src(RequestSource.State.arrival_rate)
        arrivals: int = rg.src(RequestSource.State.arrivals)
        admitted: int = rg.src(AdmissionControl.State.admitted)
        shed: int = rg.src(AdmissionControl.State.shed)
        assigned: list[int] = rg.src(LoadBalancer.State.assignments)
        queue: list[int] = rg.src(lambda: Workers.State.queue)
        served: list[int] = rg.src(lambda: Workers.State.served)
        dropped: list[int] = rg.src(lambda: Workers.State.dropped)
        active: list[bool] = rg.src(lambda: Workers.State.active)
        starting: list[bool] = rg.src(lambda: Workers.State.starting)
        target_workers: int = rg.src(lambda: Autoscaler.State.target_workers)
        admitted_fraction: float = rg.src(lambda: OverloadController.State.admitted_fraction)
        total_queue: int = rg.src(Monitor.State.total_queue)
        queue_smoothed: float = rg.src(Monitor.State.queue_smoothed)
        capacity: float = rg.src(Monitor.State.capacity)
        utilization: float = rg.src(Monitor.State.utilization)
        drop_rate: float = rg.src(Monitor.State.drop_rate)
        latency: float = rg.src(Monitor.State.latency)
        overloaded: bool = rg.src(Monitor.State.overloaded)
        saturated: bool = rg.src(Monitor.State.saturated)
        underloaded: bool = rg.src(Monitor.State.underloaded)
        history: list[Sample] = rg.src(lambda: Logger.State.history)

    class State(rg.NodeState):
        history: list[Sample] = rg.var(init=lambda: [])

    def update(self, inputs: Inputs) -> State:
        if inputs.saturated:
            branch = "shed_load"
        elif inputs.overloaded:
            branch = "scale_out"
        elif inputs.underloaded:
            branch = "scale_in"
        else:
            branch = "none"
        sample = Sample(
            tick=inputs.tick,
            arrival_rate=inputs.arrival_rate,
            arrivals=inputs.arrivals,
            admitted=inputs.admitted,
            shed=inputs.shed,
            assigned=tuple(inputs.assigned),
            queue=tuple(inputs.queue),
            served=tuple(inputs.served),
            dropped=tuple(inputs.dropped),
            active=tuple(inputs.active),
            starting=tuple(inputs.starting),
            target_workers=inputs.target_workers,
            admitted_fraction=inputs.admitted_fraction,
            total_queue=inputs.total_queue,
            queue_smoothed=inputs.queue_smoothed,
            capacity=inputs.capacity,
            utilization=inputs.utilization,
            drop_rate=inputs.drop_rate,
            latency=inputs.latency,
            overloaded=inputs.overloaded,
            saturated=inputs.saturated,
            underloaded=inputs.underloaded,
            branch=branch,
        )
        inputs.history.append(sample)
        return self.State(history=inputs.history)


def build_system(
    *,
    seed: int = DEFAULT_SEED,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
    queue_capacity: int = DEFAULT_QUEUE_CAPACITY,
    service_rate: float = DEFAULT_SERVICE_RATE,
    startup_delay: int = DEFAULT_STARTUP_DELAY,
    initial_admitted_fraction: float = 1.0,
    min_admitted_fraction: float = DEFAULT_MIN_ADMITTED_FRACTION,
    admitted_step: float = DEFAULT_ADMITTED_STEP,
    smoothing: float = 0.25,
    queue_overload_threshold: float = DEFAULT_QUEUE_OVERLOAD_THRESHOLD,
    queue_release_threshold: float = DEFAULT_QUEUE_RELEASE_THRESHOLD,
    latency_overload_threshold: float = DEFAULT_LATENCY_OVERLOAD_THRESHOLD,
    latency_release_threshold: float = DEFAULT_LATENCY_RELEASE_THRESHOLD,
    underload_queue_threshold: float = DEFAULT_UNDERLOAD_QUEUE_THRESHOLD,
    underload_latency_threshold: float = DEFAULT_UNDERLOAD_LATENCY_THRESHOLD,
    underload_utilization_threshold: float = DEFAULT_UNDERLOAD_UTILIZATION_THRESHOLD,
    underload_patience: int = DEFAULT_UNDERLOAD_PATIENCE,
    scale_in_cooldown: int = DEFAULT_SCALE_IN_COOLDOWN,
) -> rg.PhasedReactiveSystem:
    """Build the cluster model with the given worker and controller settings."""
    source = RequestSource(seed=seed)
    admission = AdmissionControl()
    balancer = LoadBalancer(n_max=n_max)
    workers = Workers(
        n_max=n_max,
        n_min=n_min,
        queue_capacity=queue_capacity,
        service_rate=service_rate,
        startup_delay=startup_delay,
        seed=seed,
    )
    monitor = Monitor(
        n_min=n_min,
        n_max=n_max,
        service_rate=service_rate,
        smoothing=smoothing,
        queue_overload_threshold=queue_overload_threshold,
        queue_release_threshold=queue_release_threshold,
        latency_overload_threshold=latency_overload_threshold,
        latency_release_threshold=latency_release_threshold,
        underload_queue_threshold=underload_queue_threshold,
        underload_latency_threshold=underload_latency_threshold,
        underload_utilization_threshold=underload_utilization_threshold,
        underload_patience=underload_patience,
        scale_in_cooldown=scale_in_cooldown,
    )
    autoscaler = Autoscaler(n_min=n_min, n_max=n_max)
    shedder = OverloadController(
        initial_fraction=initial_admitted_fraction,
        min_fraction=min_admitted_fraction,
        step=admitted_step,
    )
    logger = Logger()

    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "arrive",
                nodes=(source, admission),
                transitions=(rg.Goto("balance"),),
                is_initial=True,
            ),
            rg.Phase(
                "balance",
                nodes=(balancer,),
                transitions=(rg.Goto("serve"),),
            ),
            rg.Phase(
                "serve",
                nodes=(workers,),
                transitions=(rg.Goto("monitor"),),
            ),
            rg.Phase(
                "monitor",
                nodes=(monitor,),
                transitions=(
                    rg.If(rg.V(monitor.State.saturated), "shed_load", name="saturated"),
                    rg.Elif(rg.V(monitor.State.overloaded), "scale_out", name="overloaded"),
                    rg.Elif(rg.V(monitor.State.underloaded), "scale_in", name="underloaded"),
                    rg.Else("relax", name="calm"),
                ),
            ),
            rg.Phase(
                "shed_load",
                nodes=(shedder,),
                transitions=(rg.Goto("log"),),
            ),
            rg.Phase(
                "scale_out",
                nodes=(autoscaler,),
                transitions=(rg.Goto("log"),),
            ),
            rg.Phase(
                "scale_in",
                nodes=(autoscaler,),
                transitions=(rg.Goto("log"),),
            ),
            rg.Phase(
                "relax",
                nodes=(shedder,),
                transitions=(rg.Goto("log"),),
            ),
            rg.Phase(
                "log",
                nodes=(logger,),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
    )


def static_baseline_kwargs(seed: int = DEFAULT_SEED) -> dict[str, object]:
    """Constructor settings for the fixed four-worker cluster without control."""
    return {
        "seed": seed,
        "n_min": 4,
        "n_max": 4,
        "queue_overload_threshold": 1.0e12,
        "queue_release_threshold": 1.0e12,
        "latency_overload_threshold": 1.0e12,
        "latency_release_threshold": 1.0e12,
        "underload_queue_threshold": -1.0e12,
        "underload_latency_threshold": -1.0e12,
        "underload_utilization_threshold": -1.0e12,
        "initial_admitted_fraction": 1.0,
        "min_admitted_fraction": 1.0,
        "admitted_step": 0.0,
    }


def autoscale_only_kwargs(seed: int = DEFAULT_SEED) -> dict[str, object]:
    """Constructor settings for autoscaling with load shedding disabled."""
    return {
        "seed": seed,
        "initial_admitted_fraction": 1.0,
        "min_admitted_fraction": 1.0,
        "admitted_step": 0.0,
    }


def history(system: rg.PhasedReactiveSystem) -> list[Sample]:
    """Read the logged window history from a system that has run."""
    return cast(list[Sample], system.read(Logger.State.history))


def run(
    steps: int = DEFAULT_STEPS,
    seed: int = DEFAULT_SEED,
    **system_kwargs: object,
) -> list[Sample]:
    """Build and run the system, returning the per-window records."""
    system = build_system(seed=seed, **system_kwargs)  # type: ignore[arg-type]
    system.run(steps)
    return history(system)


def summarize(samples: list[Sample]) -> dict[str, float]:
    """Compute the totals and peaks printed for one run."""
    branches = {name: 0 for name in ("shed_load", "scale_out", "scale_in", "none")}
    for sample in samples:
        branches[sample.branch] += 1
    total_queue_values = [sample.total_queue for sample in samples]
    active_values = [sum(1 for flag in sample.active if flag) for sample in samples]
    return {
        "windows": float(len(samples)),
        "shed_load": float(branches["shed_load"]),
        "scale_out": float(branches["scale_out"]),
        "scale_in": float(branches["scale_in"]),
        "none": float(branches["none"]),
        "arrived": float(sum(sample.arrivals for sample in samples)),
        "served": float(sum(sum(sample.served) for sample in samples)),
        "dropped": float(sum(sum(sample.dropped) for sample in samples)),
        "shed": float(sum(sample.shed for sample in samples)),
        "peak_queue": float(max(total_queue_values, default=0)),
        "mean_queue": float(np.mean(total_queue_values)) if samples else 0.0,
        "peak_latency": float(max((sample.latency for sample in samples), default=0.0)),
        "max_active": float(max(active_values, default=0)),
    }


def print_results(name: str, totals: dict[str, float]) -> None:
    """Print one scenario's branch counts and traffic totals."""
    print(f"[{name}]")
    print(
        "  branches: "
        f"shed_load={int(totals['shed_load'])}, "
        f"scale_out={int(totals['scale_out'])}, "
        f"scale_in={int(totals['scale_in'])}, "
        f"none={int(totals['none'])}"
    )
    print(
        "  traffic : "
        f"arrived={int(totals['arrived'])}, "
        f"served={int(totals['served'])}, "
        f"dropped={int(totals['dropped'])}, "
        f"shed_admission={int(totals['shed'])}"
    )
    print(
        "  queues  : "
        f"peak={int(totals['peak_queue'])}, "
        f"mean={totals['mean_queue']:.2f}, "
        f"peak_latency={totals['peak_latency']:.2f}, "
        f"max_active_workers={int(totals['max_active'])}"
    )


BRANCHES = ("shed_load", "scale_out", "scale_in")


def branch_colors() -> dict[str, str]:
    """Colours of the guarded branches, shared by the phase graph and the ribbon."""
    series = figstyle.theme().series
    return {"shed_load": series[7], "scale_out": series[1], "scale_in": series[2]}


def draw(
    system: rg.PhasedReactiveSystem,
    scenarios: dict[str, list[Sample]],
    *,
    queue_overload_threshold: float = DEFAULT_QUEUE_OVERLOAD_THRESHOLD,
    queue_release_threshold: float = DEFAULT_QUEUE_RELEASE_THRESHOLD,
    n_max: int = DEFAULT_N_MAX,
) -> Figure:
    """Phase graph, request outcomes of the scenarios and the signals of the run.

    ``scenarios`` maps a label to the window records of a run; the first entry is
    the controlled run whose signals are drawn, the last one the static baseline.
    """
    th = figstyle.theme()
    colors = branch_colors()
    blue, violet, red = th.series[0], th.series[6], th.series[7]
    controlled = next(iter(scenarios.values()))
    static = list(scenarios.values())[-1]
    ticks = [sample.tick for sample in controlled]
    branches = [sample.branch for sample in controlled]

    board = figstyle.storyboard(system, side="top", aside=True, plot_height=4.6, colors=colors)
    assert board.aside is not None

    outcome_ax = board.aside.subplots()
    rows = [
        (
            label,
            (
                sum(sum(sample.served) for sample in samples),
                sum(sample.shed for sample in samples),
                sum(sum(sample.dropped) for sample in samples),
            ),
        )
        for label, samples in scenarios.items()
    ]
    handles = figstyle.share_bars(
        outcome_ax, rows, ("served", "shed at admission", "dropped at queues"), (blue, red, violet)
    )
    figstyle.title(outcome_ax, "Where the requests went", unit="share of arrivals")
    figstyle.legend(
        outcome_ax,
        where="below",
        handles=handles,
        ncol=1,
        borderaxespad=0.4,
    )

    ribbon, load, queue, workers, admitted, lost = board.plots.subplots(
        6, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.72, 0.6, 0.85]
    )
    patches = figstyle.phase_ribbon(ribbon, ticks, branches, colors)
    figstyle.legend(ribbon, handles=patches)
    signal_axes = (load, queue, workers, admitted, lost)
    figstyle.phase_bands(signal_axes, ticks, branches, colors)

    load.plot(ticks, [sample.arrival_rate for sample in controlled], color=blue, label="arrivals")
    load.step(
        ticks,
        [sample.capacity for sample in controlled],
        where="post",
        color=th.ink,
        linewidth=1.1,
        label="capacity of the active workers",
    )
    figstyle.title(load, "Load and capacity", unit="requests per window")
    figstyle.legend(load)

    queue.plot(
        ticks,
        [sample.total_queue for sample in static],
        color=th.ink2,
        linewidth=1.0,
        label="static baseline",
    )
    queue.plot(ticks, [sample.total_queue for sample in controlled], color=blue, label="controlled")
    figstyle.reference_line(queue, queue_overload_threshold, "overload")
    figstyle.reference_line(queue, queue_release_threshold, "release", above=False)
    figstyle.title(queue, "Total queue", unit="requests waiting at the end of the window")
    figstyle.legend(queue)

    workers.step(
        ticks,
        [sample.target_workers for sample in controlled],
        where="post",
        color=th.ink,
        linewidth=1.1,
        label="target",
    )
    workers.step(
        ticks,
        [sum(1 for flag in sample.active if flag) for sample in controlled],
        where="post",
        color=blue,
        label="active",
    )
    workers.set_ylim(0, n_max + 1)
    workers.set_yticks(range(0, n_max + 1, 4))
    figstyle.title(workers, "Workers")
    figstyle.legend(workers)

    admitted.step(
        ticks, [sample.admitted_fraction for sample in controlled], where="post", color=blue
    )
    admitted.set_ylim(0.0, 1.1)
    admitted.set_yticks([0.0, 0.5, 1.0])
    figstyle.title(admitted, "Admitted fraction", unit="share of arrivals let in")

    lost.plot(ticks, [sample.shed for sample in controlled], color=red, label="shed at admission")
    lost.plot(
        ticks,
        [sum(sample.dropped) for sample in controlled],
        color=violet,
        label="dropped at queues",
    )
    figstyle.title(lost, "Lost requests", unit="requests per window")
    figstyle.legend(lost)
    lost.set_xlabel("observation window")
    lost.set_xlim(ticks[0], ticks[-1])
    return board.fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the cluster autoscaling example.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    system = build_system(seed=args.seed)
    report = system.compile_report
    print(f"compile_ok = {report.ok}, verified = {report.verified}")
    print("phase schedules:")
    for phase_name, schedule in report.phase_schedules.items():
        print(f"  {phase_name}: {schedule}")

    system.run(args.steps)
    controlled = history(system)
    static_run = run(args.steps, **static_baseline_kwargs(args.seed))
    autoscale_run = run(args.steps, **autoscale_only_kwargs(args.seed))

    if [sample.arrivals for sample in controlled] != [sample.arrivals for sample in static_run]:
        raise RuntimeError("static baseline did not receive the same arrival sequence")
    if [sample.arrivals for sample in controlled] != [sample.arrivals for sample in autoscale_run]:
        raise RuntimeError("autoscale baseline did not receive the same arrival sequence")

    print()
    print_results("controlled autoscaling + load shedding", summarize(controlled))
    print_results("static baseline (4 workers, no controller)", summarize(static_run))
    print_results("autoscaling without load shedding", summarize(autoscale_run))

    scenarios = {
        "Autoscaling and load shedding": controlled,
        "Autoscaling only": autoscale_run,
        "Static, 4 workers": static_run,
    }
    written = figstyle.save(lambda: draw(system, scenarios), args.output)
    print()
    print("figures written: " + ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
