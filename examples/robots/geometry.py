"""Angle and bound helpers shared by the robot examples."""

from __future__ import annotations

import math


def wrap(angle: float) -> float:
    """Wrap an angle into ``(-pi, pi]``."""
    return math.atan2(math.sin(angle), math.cos(angle))


def saturate(value: float, limit: float) -> float:
    """Clamp ``value`` to ``[-limit, limit]``."""
    return max(-limit, min(limit, value))
