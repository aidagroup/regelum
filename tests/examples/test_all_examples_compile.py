from collections.abc import Callable
from typing import Any

import pytest

import regelum as rg
from examples.cluster_autoscaling.cluster_autoscaling import (
    build_system as build_cluster_autoscaling,
)
from examples.compile_checks.bounded_loop import build_system as build_bounded_loop
from examples.compile_checks.c2star_cycle import build_dead_cycle_system
from examples.compile_checks.c2star_split_writes import build_system as build_split_writes
from examples.compile_checks.c3_c2star_checks import build_c2star_system
from examples.compile_checks.complex_c3_partition import build_ok_system as build_c3_partition
from examples.compile_checks.complex_safety_loop import build_ok_system as build_safety_loop
from examples.controlled_pendulum.controlled_pendulum import (
    build_system as build_controlled_pendulum,
)
from examples.free_pendulum.free_pendulum import build_system as build_free_pendulum
from examples.instance_connect.instance_connect import build_system as build_instance_connect
from examples.robots.multi_robot import build_system as build_multi_robot
from examples.robots.omnibot import build_system as build_omnibot
from examples.robots.three_wheeled_robot import build_system as build_three_wheeled_robot
from examples.robots.underwater_vehicle import build_system as build_underwater_vehicle
from examples.two_inverter_static_droop.two_inverter_static_droop import (
    build_system as build_two_inverter,
)
from examples.video_player.video_player import build_system as build_video_player
from examples.xcos_loop_resolving.xcos_loop_resolving import (
    build_system as build_xcos_feedback,
)


def _bounded_loop_system() -> rg.PhasedReactiveSystem:
    return build_bounded_loop(max_steps=3, threshold=2)


EXAMPLE_BUILDERS: list[tuple[str, Callable[[], rg.PhasedReactiveSystem]]] = [
    ("bounded_loop", _bounded_loop_system),
    ("c2star_cycle", build_dead_cycle_system),
    ("c2star_split_writes", build_split_writes),
    ("c3_c2star_checks", build_c2star_system),
    ("cluster_autoscaling", build_cluster_autoscaling),
    ("complex_c3_partition", build_c3_partition),
    ("complex_safety_loop", build_safety_loop),
    ("controlled_pendulum", build_controlled_pendulum),
    ("free_pendulum", build_free_pendulum),
    ("instance_connect", build_instance_connect),
    ("multi_robot", build_multi_robot),
    ("omnibot", build_omnibot),
    ("three_wheeled_robot", build_three_wheeled_robot),
    ("two_inverter_static_droop", build_two_inverter),
    ("underwater_vehicle", build_underwater_vehicle),
    ("video_player", build_video_player),
    ("xcos_loop_resolving", build_xcos_feedback),
]


@pytest.mark.parametrize(
    "builder",
    [builder for _, builder in EXAMPLE_BUILDERS],
    ids=[name for name, _ in EXAMPLE_BUILDERS],
)
def test_examples_compile_verified_under_default_strictness(
    builder: Callable[[], rg.PhasedReactiveSystem],
) -> None:
    system = builder()
    report: Any = system.compile_report

    assert report.ok
    assert report.verified, report.summary()
