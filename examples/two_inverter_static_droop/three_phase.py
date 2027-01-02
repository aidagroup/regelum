"""Three-phase signal math and controller steps of the two-inverter example.

Pure functions on numpy vectors: the Clarke and Park transforms between the
``abc`` and ``dq0`` frames, instantaneous power, one step of a PI controller
with anti-windup, one step of a first-order filter, and the phase integrator.
The node classes in ``two_inverter_static_droop.py`` call them.
"""

from __future__ import annotations

import math

import numpy as np


def zero_abc() -> np.ndarray:
    """A zero three-phase vector."""
    return np.zeros(3, dtype=float)


def clip(value: float, lower: float, upper: float) -> float:
    """Clamp a scalar to ``[lower, upper]``."""
    return max(lower, min(upper, value))


def inst_rms(value: np.ndarray) -> float:
    """Instantaneous RMS value of a three-phase vector."""
    return float(np.linalg.norm(value) / math.sqrt(3.0))


def normalise_abc(value: np.ndarray) -> np.ndarray:
    """Scale a three-phase vector to unit instantaneous RMS."""
    magnitude = inst_rms(value)
    if magnitude == 0:
        return value
    return value / magnitude


def abc_to_alpha_beta(abc: np.ndarray) -> tuple[float, float]:
    """Clarke transform: the stationary alpha and beta components."""
    alpha = (2.0 / 3.0) * (abc[0] - 0.5 * abc[1] - 0.5 * abc[2])
    beta = (2.0 / 3.0) * (0.866 * abc[1] - 0.866 * abc[2])
    return float(alpha), float(beta)


def cos_sin(theta: float) -> tuple[float, float]:
    """Cosine and sine of an angle, in this order."""
    return math.cos(theta), math.sin(theta)


def dq0_to_abc_cos_sin(dq0: np.ndarray, cos_value: float, sin_value: float) -> np.ndarray:
    """Inverse Park transform for a given cosine and sine of the phase."""
    transform = np.array(
        [
            [cos_value, -sin_value, 1.0],
            [
                cos_value * (-0.5) - sin_value * (-0.866),
                -(sin_value * (-0.5) + cos_value * (-0.866)),
                1.0,
            ],
            [
                cos_value * (-0.5) - sin_value * 0.866,
                -(sin_value * (-0.5) + cos_value * 0.866),
                1.0,
            ],
        ],
        dtype=float,
    )
    return transform @ dq0


def dq0_to_abc(dq0: np.ndarray, theta: float) -> np.ndarray:
    """Inverse Park transform at the phase ``theta``."""
    return dq0_to_abc_cos_sin(dq0, *cos_sin(theta))


def abc_to_dq0_cos_sin(abc: np.ndarray, cos_value: float, sin_value: float) -> np.ndarray:
    """Park transform for a given cosine and sine of the phase."""
    cos_shift_neg = cos_value * (-0.5) - sin_value * (-0.866)
    sin_shift_neg = sin_value * (-0.5) + cos_value * (-0.866)
    cos_shift_pos = cos_value * (-0.5) - sin_value * 0.866
    sin_shift_pos = sin_value * (-0.5) + cos_value * 0.866
    return np.array(
        [
            (2.0 / 3.0) * (cos_value * abc[0] + cos_shift_neg * abc[1] + cos_shift_pos * abc[2]),
            (2.0 / 3.0) * (-sin_value * abc[0] - sin_shift_neg * abc[1] - sin_shift_pos * abc[2]),
            float(np.sum(abc) / 3.0),
        ],
        dtype=float,
    )


def abc_to_dq0(abc: np.ndarray, theta: float) -> np.ndarray:
    """Park transform at the phase ``theta``."""
    return abc_to_dq0_cos_sin(abc, *cos_sin(theta))


def inst_power(v_abc: np.ndarray, i_abc: np.ndarray) -> float:
    """Instantaneous active power of a three-phase voltage and current."""
    return float(np.dot(v_abc, i_abc))


def inst_reactive(v_abc: np.ndarray, i_abc: np.ndarray) -> float:
    """Instantaneous reactive power of a three-phase voltage and current."""
    quadrature_v = np.roll(v_abc, -1) - np.roll(v_abc, -2)
    return float(-0.5773502691896258 * np.dot(quadrature_v, i_abc))


def pi_update(
    *,
    setpoint: np.ndarray,
    measured: np.ndarray,
    integral: np.ndarray,
    windup: np.ndarray,
    kp: float,
    ki: float,
    limits: tuple[float, float],
    dt: float,
    feedforward: np.ndarray | None = None,
    kb: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One step of a PI controller with output limits and back-calculation anti-windup.

    Returns the limited output, the next integral and the next windup correction.
    """
    if feedforward is None:
        feedforward = zero_abc()
    error = setpoint - measured
    next_integral = integral + (ki * error + windup) * dt
    raw = kp * error + next_integral + feedforward
    output = np.clip(raw, limits[0], limits[1])
    next_windup = (raw - output) * kb
    return output, next_integral, next_windup


def pt1_update(*, value: float, integral: float, gain: float, tau: float, dt: float) -> float:
    """One explicit Euler step of the first-order filter ``tau * y' = gain * value - y``."""
    if tau == 0:
        return 0.0
    return integral + (value * gain - integral) / tau * dt


def advance_phase_turns(phase_turns: float, frequency_hz: float, dt: float) -> float:
    """Advance a phase, counted in turns, by one step and wrap it to one turn."""
    next_phase = phase_turns + dt * frequency_hz
    if next_phase > 1.0:
        next_phase -= 1.0
    return next_phase
