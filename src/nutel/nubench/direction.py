"""Directions in space: the simple method, the error of an answer, and the results to compare with."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from nutel.toy import linefit_events

from .data import Events

__all__ = ["PAPER", "linefit", "median_error", "opening_angle"]

#: Median error [degrees] of the four networks of the paper for neutrinos above 1000 GeV in Flower L: for events with a
#: muon, and for events without one (arXiv:2511.13111, version 3, table 6).
PAPER = {
    "ParticleNeT": (2.12, 3.50),
    "DynEdge": (1.54, 2.90),
    "GRIT": (0.99, 2.14),
    "DeepIce": (0.66, 1.86),
}


def linefit(events: Events) -> np.ndarray:
    """Direction of the straight line that passes the light best, ``[n_events, 3]``: LineFit, the simple method.

    The line moves with a constant velocity, and modules with much light count more. An event in which the light has no
    direction, for example with a single module, gets NaN.
    """
    p = events.pulses
    flat = linefit_events(p.offset, p.x, p.y, p.t, p.charge)  # the velocity in x and y
    side = linefit_events(p.offset, p.x, p.z, p.t, p.charge)  # the velocity in x and z
    velocity = np.column_stack([flat.speed[:, None] * flat.direction, side.speed * side.direction[:, 1]])
    return velocity / np.linalg.norm(velocity, axis=1, keepdims=True)


def opening_angle(direction: ArrayLike, true_direction: ArrayLike) -> np.ndarray:
    """Angle between two directions in space [degrees], between 0 and 180. NaN stays NaN.

    Examples
    --------
    >>> opening_angle([[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    array([ 0., 90.])
    """
    a, b = np.asarray(direction, dtype=np.float64), np.asarray(true_direction, dtype=np.float64)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def median_error(direction: ArrayLike, true_direction: ArrayLike) -> float:
    """Median error of many events in degrees: half of the events are better, half are worse.

    A random guess has 90 degrees. An event without an answer (NaN) counts as wrong by 180 degrees.
    """
    error = opening_angle(direction, true_direction)
    return float(np.median(np.where(np.isnan(error), 180.0, error)))
