"""An event of a telescope in three dimensions, seen from the side: turn the telescope with ``view``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from nutel._water import LIGHT, draw_arrow, draw_legend, draw_pulses, draw_track, draw_water, levels, time_colors

from .data import Events

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["frame", "inside", "seen_from", "show_event"]

#: The camera looks down a little [degrees], from this distance in units of the size of the telescope.
_TILT, _DISTANCE = 12.0, 5.0


def show_event(
    events: Events,
    i: int,
    *,
    view: float = 30.0,
    brightness: ArrayLike | None = None,
    directions: Mapping[str, ArrayLike] | None = None,
    truth: bool = False,
    ax: Axes | None = None,
) -> Axes:
    """Draw event ``i`` of a telescope in three dimensions.

    The color of a module is the time of its first light: yellow modules come first, violet ones last.

    Parameters
    ----------
    events, i
        The events, from :func:`nutel.nubench.load`, and the number of the event.
    view
        Turns the telescope around its vertical axis [degrees].
    brightness
        One number per module with light: 1 for average brightness, 0 for a dark one.
        :func:`nutel.nets.pulse_attention` gives such numbers. ``None`` draws all of them alike.
    directions
        Arrows to draw: a name and a direction (three numbers) for each.
    truth
        Draw the path of the neutrino (dashed) and a star where it met a nucleus of the water.
    ax
        Axes to draw into. ``None`` makes a new figure, with a color bar for the time.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, for a title or a file: ``show_event(events, 12).figure.savefig("event.png")``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    pulses, modules = events.pulses.of_event(i), events.modules
    if len(pulses) == 0:
        raise ValueError(f"event {i} has no light in this telescope: choose another one")
    size = float(np.linalg.norm(modules[:, :2], axis=1).max())
    top = float(np.abs(modules[:, 2]).max())
    level = levels(brightness, len(pulses))
    own_figure = ax is None
    if ax is None:
        ax = plt.subplots(figsize=(10, 7), layout="constrained")[1]
    low, high = frame(size, top)
    draw_water(ax, low, high)
    ax.set_xticks([])
    ax.set_yticks([])

    _draw_telescope(ax, modules, view, size)
    place, near = seen_from(pulses.position, view, size)
    time = time_colors(0.0, max(float(np.quantile(pulses.t, 0.95) - pulses.t[0]), 1.0))
    if brightness is None:
        color = time.to_rgba(pulses.t - pulses.t[0])[:, :3]
        if own_figure:
            ax.figure.colorbar(time, ax=ax, label="time after the first light [ns]", shrink=0.9)
    else:
        color = np.tile(to_rgb(LIGHT), (len(pulses), 1))
    draw_pulses(ax, place, pulses.t, near**2 * (24 + 16 * np.log1p(pulses.charge)), color, level)

    center = np.average(pulses.position, axis=0, weights=pulses.charge)
    if truth:
        vertex, along = events.truth.vertex[i], events.truth.direction[i]
        center = vertex + ((center - vertex) @ along) * along  # the point of the path that is closest to the light
        path = seen_from(center + np.outer([-1.3, 1.3], along) * size, view, size)[0]
        seen = inside(path[0], path[1], 0.98 * low, 0.98 * high)
        if seen is not None:
            draw_track(ax, seen[0], seen[1], label="true path of the neutrino")
        star = seen_from(vertex[None], view, size)[0]
        if np.all((low < star) & (star < high)):
            ax.scatter(
                star[:, 0],
                star[:, 1],
                s=170,
                marker="*",
                color="white",
                ec="black",
                lw=0.6,
                zorder=9,
                label="here it met a nucleus",
            )
    for k, (name, direction) in enumerate((directions or {}).items()):
        arrow = np.asarray(direction, dtype=np.float64)
        arrow = arrow / np.linalg.norm(arrow)
        tail, tip = seen_from(center + np.outer([-0.45, 0.45], arrow) * size, view, size)[0]
        draw_arrow(ax, tail, tip, name, k)
    if truth or directions:
        draw_legend(ax)
    ax.set_title(f"event {i}: light in {len(pulses)} modules", fontsize=10, loc="left")
    return ax


def _draw_telescope(ax: Axes, modules: np.ndarray, view: float, size: float) -> None:
    """Strings and modules of the telescope; what is near looks a little larger."""
    from matplotlib.collections import LineCollection

    place, near = seen_from(modules, view, size)
    _, string = np.unique(modules[:, :2], axis=0, return_inverse=True)
    order = np.lexsort((modules[:, 2], string.ravel()))  # string by string, from the lowest module to the highest
    last = np.flatnonzero(np.diff(string.ravel()[order], append=-1))
    first = np.concatenate([[0], last[:-1] + 1])
    lines = np.stack([place[order[first]], place[order[last]]], axis=1)
    ax.add_collection(LineCollection(list(lines), colors="white", alpha=0.13, linewidths=0.8, zorder=1))
    ax.scatter(place[:, 0], place[:, 1], s=5 * near**2, color="white", alpha=0.25, lw=0, zorder=2)


def seen_from(points: np.ndarray, view: float, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Where points in space appear in the picture, ``[n, 2]``, and how much larger they look because they are near."""
    turn, tilt = np.radians(view), np.radians(_TILT)
    x, y, z = np.asarray(points, dtype=np.float64).T
    across, deep = np.cos(turn) * x + np.sin(turn) * y, np.cos(turn) * y - np.sin(turn) * x
    up, deep = np.cos(tilt) * z + np.sin(tilt) * deep, np.cos(tilt) * deep - np.sin(tilt) * z
    near = _DISTANCE * size / (_DISTANCE * size + deep)
    return np.stack([near * across, near * up], axis=1), near


def frame(size: float, top: float) -> tuple[np.ndarray, np.ndarray]:
    """Lower left and upper right corner of a picture that holds the telescope from every side."""
    edge = (
        np.cos(np.radians(_TILT)) * top + np.sin(np.radians(_TILT)) * size
    )  # of the near side below, the far one above
    below, above = edge * _DISTANCE / (_DISTANCE - 1), edge * _DISTANCE / (_DISTANCE + 1)
    margin = 0.12 * size
    return np.array([-1.02 * size - margin, -below - margin]), np.array([1.02 * size + margin, above + margin])


def inside(start: np.ndarray, end: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray | None:
    """Part of a line inside the picture between the corners ``low`` and ``high``, or None if it passes by."""
    along = end - start
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = np.sort([(low - start) / along, (high - start) / along], axis=0)
    first, last = max(steps[0].max(), 0.0), min(steps[1].min(), 1.0)
    return None if first >= last else start + np.array([[first], [last]]) * along
