"""Applicability of the agent models: many runs from random initial conditions.

Every study repeats one of the robot examples with random initial conditions
(or a random drift) and counts the runs that solve the control problem:

- ``parking``:     three-wheeled robot from random poses in a 12 m x 12 m square;
- ``drift``:       omnibot mission under a constant drift of a given size and a
                   random direction, with and without the drift estimate;
- ``underwater``:  underwater vehicle from the initial distribution of the
                   ``auv`` benchmark, with and without the detour;
- ``group``:       position swap of 2 to 8 robots from a perturbed ring, with
                   and without the avoidance phase.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import regelum as rg
from examples.robots import multi_robot, omnibot, three_wheeled_robot, underwater_vehicle
from examples.robots.geometry import wrap
from examples.utils import cli

DRIFT_SIZES = (0.1, 0.3, 0.5, 0.7, 0.9)  # m/s, the speed of the omnibot is at most 1 m/s
GROUP_SIZES = (2, 3, 4, 6, 8)
HEADING_TOLERANCE = 0.05  # rad, final heading error of a parked robot
GOAL_TOLERANCE = 0.2  # m, final distance of every robot of the group to its goal


def parking(seed: int) -> dict[str, Any]:
    """Park the three-wheeled robot from a random pose; 30 s."""
    rng = np.random.default_rng(seed)
    pose = (*rng.uniform(-6.0, 6.0, 2), rng.uniform(-math.pi, math.pi))
    x, y, theta = three_wheeled_robot.run(tuple(map(float, pose)), steps=1500)[-1][2:5]
    error, heading = math.hypot(x, y), abs(wrap(theta))
    solved = error <= three_wheeled_robot.AT_GOAL_EXIT and heading <= HEADING_TOLERANCE
    return {"study": "parking", "solved": solved, "error": error, "heading": heading}


def drift(seed: int, size: float, compensate: bool) -> dict[str, Any]:
    """Visit the four waypoints under a drift of the given size; 60 s."""
    angle = np.random.default_rng(seed).uniform(-math.pi, math.pi)
    vector = (size * math.cos(angle), size * math.sin(angle))
    arrivals = omnibot.run(compensate=compensate, steps=3000, drift=vector)[1]
    solved = len(arrivals) == len(omnibot.WAYPOINTS)
    return {"study": "drift", "size": size, "control": compensate, "solved": solved}


def underwater(seed: int, detour: bool) -> dict[str, Any]:
    """Surface from a random initial state of the benchmark; 30 s."""
    model = underwater_vehicle.MODEL
    state = np.random.default_rng(seed).uniform(model.init_low, model.init_high)
    initial = tuple(map(float, state))
    system = underwater_vehicle.build_system(detour=detour, initial_state=initial)
    system.run(1500)
    samples = system.read(underwater_vehicle.Logger.State.history)
    surfaced = any(sample.mode == underwater_vehicle.MODE_DOCK for sample in samples)
    exposure = sum(sample.in_zone for sample in samples) * float(underwater_vehicle.DT)
    outside = not underwater_vehicle.in_zone(initial[0], initial[1])
    return {
        "study": "underwater",
        "control": detour,
        "solved": surfaced,
        "exposure": exposure,
        "outside": outside,
    }


def group(seed: int, n_robots: int, avoidance: bool) -> dict[str, Any]:
    """Swap the positions of a group that starts on a perturbed ring; 30 s."""
    rng = np.random.default_rng(seed)
    radius = multi_robot.ring_radius(n_robots)
    poses = []
    for index in range(n_robots):
        angle = 2.0 * math.pi * index / n_robots + rng.uniform(-0.15, 0.15)
        distance = radius + rng.uniform(-0.25, 0.25)
        heading = wrap(angle + math.pi + rng.uniform(-0.5, 0.5))
        poses.append((distance * math.cos(angle), distance * math.sin(angle), heading))
    system = multi_robot.build_system(n_robots, avoidance_enabled=avoidance, initial=tuple(poses))
    system.run(1500)
    history = system.snapshot()["Logger.history"]
    separation = min(sample[3] for sample in history)
    goals = multi_robot.goal_positions(tuple(poses))
    arrived = max(multi_robot.goal_distances(history[-1], goals)) <= GOAL_TOLERANCE
    return {
        "study": "group",
        "size": n_robots,
        "control": avoidance,
        "solved": arrived and separation > multi_robot.SAFETY_DISTANCE,
        "arrived": arrived,
        "separation": separation,
    }


def _call(job: tuple[Callable[..., dict[str, Any]], tuple[Any, ...]]) -> dict[str, Any]:
    return job[0](*job[1])


def jobs(runs: int) -> list[tuple[Callable[..., dict[str, Any]], tuple[Any, ...]]]:
    """All runs of the four studies."""
    seeds = range(runs)
    both = (True, False)
    return [
        *((parking, (seed,)) for seed in seeds),
        *((drift, (seed, size, c)) for size in DRIFT_SIZES for c in both for seed in seeds),
        *((underwater, (seed, c)) for c in both for seed in seeds),
        *((group, (seed, n, c)) for n in GROUP_SIZES for c in both for seed in seeds),
    ]


def summary(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per study, size, and control variant."""
    rows: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for result in results:
        key = (result["study"], result.get("size"), result.get("control"))
        rows.setdefault(key, []).append(result)
    table = []
    for (study, size, control), items in rows.items():
        row = {"study": study, "size": size, "control": control, "runs": len(items)}
        row["solved"] = sum(item["solved"] for item in items)
        if study == "parking":
            row["largest_error"] = max(item["error"] for item in items)
        if study == "underwater":
            outside = [item["exposure"] for item in items if item["outside"]]
            row["starts_outside_zone"] = len(outside)
            row["outside_without_exposure"] = sum(value == 0.0 for value in outside)
            row["mean_exposure"] = float(np.mean([item["exposure"] for item in items]))
        if study == "group":
            row["arrived"] = sum(item["arrived"] for item in items)
            row["smallest_separation"] = min(item["separation"] for item in items)
            row["median_separation"] = float(np.median([item["separation"] for item in items]))
        table.append(row)
    return table


@dataclass(frozen=True)
class Options:
    """Count the solved runs of the four robot examples from random initial conditions."""

    runs: int = 100
    """Runs per row of the table."""
    workers: int = 8
    """Parallel processes."""
    output: Path = Path("outputs/applicability.json")
    """Where the table is written."""


def main() -> None:
    options = cli.parse(Options)
    with ProcessPoolExecutor(options.workers) as pool:
        table = summary(list(pool.map(_call, jobs(options.runs), chunksize=1)))
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps({"regelum": rg.__version__, "rows": table}, indent=1))
    for row in table:
        print({key: value for key, value in row.items() if value is not None})


if __name__ == "__main__":
    main()
