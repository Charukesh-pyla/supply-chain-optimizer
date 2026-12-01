"""Quartic target-utilization regularizer and its derivatives.

The production objective uses the separable penalty

    R(u) = (u**2 - tau**2)**2

with target utilization ``tau = 0.45``.  This module exposes the scalar and
array forms of the penalty together with its first and second derivatives so
the non-convexity claim can be tested directly.
"""

from __future__ import annotations

import numpy as np


TARGET_UTILIZATION = 0.45


def quartic_penalty(utilization, target=TARGET_UTILIZATION):
    """Return ``(u**2 - target**2)**2`` elementwise."""

    utilization = np.asarray(utilization, dtype=float)
    return (utilization**2 - float(target) ** 2) ** 2


def quartic_penalty_sum(utilization, target=TARGET_UTILIZATION):
    """Return the summed quartic penalty over all warehouse-days."""

    return float(np.sum(quartic_penalty(utilization, target)))


def quartic_penalty_derivative(utilization, target=TARGET_UTILIZATION):
    """Return ``dR/du = 4 u (u**2 - target**2)`` elementwise."""

    utilization = np.asarray(utilization, dtype=float)
    return 4.0 * utilization * (utilization**2 - float(target) ** 2)


def quartic_penalty_second_derivative(
    utilization, target=TARGET_UTILIZATION
):
    """Return ``d2R/du2 = 12 u**2 - 4 target**2`` elementwise."""

    utilization = np.asarray(utilization, dtype=float)
    return 12.0 * utilization**2 - 4.0 * float(target) ** 2


def nonconvex_interval_end(target=TARGET_UTILIZATION):
    """Return the end of the interval where the penalty is non-convex.

    ``R''(u) < 0`` for ``0 <= u < target / sqrt(3)``.  For the production
    target this is approximately ``0.2598``.
    """

    return float(target) / np.sqrt(3.0)


def is_nonconvex(utilization, target=TARGET_UTILIZATION):
    """Return a boolean array that is true where ``R''(u) < 0``."""

    return quartic_penalty_second_derivative(utilization, target) < 0.0
