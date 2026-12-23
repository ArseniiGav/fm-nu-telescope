"""One event as you would see it in the dark water: every pulse glows at its optical module.

:func:`show_event` draws the pictures of the notebooks::

    from nutel.toy.water import show_event

    show_event(data, 12)                                     # the pulses, colored by their time
    show_event(data, 12, truth=True, noise=True)             # what really happened: noise is red
    show_event(data, 12, truth=True, directions={"network": angle[12]})  # an answer as an arrow

The displays of :mod:`nutel.toy.plot` show charges and times with exact scales; this one is made for a first look. It
needs matplotlib.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from nutel._water import (
    LIGHT,
    NOISE,
    draw_arrow,
    draw_legend,
    draw_pulses,
    draw_track,
    draw_water,
    levels,
    time_colors,
)

from .config import C_VACUUM
from .data import SimData

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["show_event"]


def show_event(
    data: SimData,
    i: int,
    *,
    brightness: ArrayLike | None = None,
    directions: Mapping[str, float] | None = None,
    truth: bool = False,
    noise: bool = False,
    ax: Axes | None = None,
) -> Axes:
    """Draw event ``i`` of a data set.

    Without further options the color of a pulse is its time: yellow pulses come first, violet ones last. A module with
    several pulses shows the first one.

    Parameters
    ----------
    data, i
        A data set, e.g. from :func:`nutel.toy.load`, and the number of the event.
    brightness
        One number per pulse of the event: 1 for a pulse of average brightness, 2 for one that is twice as bright, 0
        for a dark one. :func:`nutel.nets.pulse_attention` gives such numbers. ``None`` draws all pulses alike.
    directions
        Arrows to draw: a name and an angle [rad] for each. They pass through the true track, if it is drawn, and
        otherwise through the middle of the pulses.
    truth
        Draw the true track (dashed, with an arrowhead where the muon leaves the picture).
    noise
        Show what the simulation knows: modules that have seen nothing but noise are red, the others yellow.
    ax
        Axes to draw into. ``None`` makes a new figure, with a color bar for the time.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, for a title or a file: ``show_event(data, 12).figure.savefig("event.png")``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    pulses, modules = data.pulses.of_event(i), data.detector(i).geometry
    if len(pulses) == 0:
        raise ValueError(f"event {i} has no pulses: choose another one")
    level = levels(brightness, len(pulses))
    low = np.array([modules.x.min(), modules.z.min()]) - 30.0
    high = np.array([modules.x.max(), modules.z.max()]) + 30.0
    own_figure = ax is None
    if ax is None:
        height = float(np.clip(8.2 * (high - low)[1] / (high - low)[0] + 0.9, 3.0, 5.2))
        ax = plt.subplots(figsize=(10, height), layout="constrained")[1]
    _draw_telescope(ax, modules, low, high)

    time = time_colors(*_time_range(low, high))
    if noise:
        color = np.where(_noise_only(pulses)[:, None], to_rgb(NOISE), to_rgb(LIGHT))
        for name, shade in (("light of the muon", LIGHT), ("noise", NOISE)):
            ax.plot([], [], "o", color=shade, ms=5, label=name)
    elif brightness is not None:
        color = np.tile(to_rgb(LIGHT), (len(pulses), 1))
    else:
        color = time.to_rgba(pulses.t)[:, :3]
        if own_figure:
            ax.figure.colorbar(time, ax=ax, label="time [ns]", shrink=0.9)
    size = 24 + 20 * np.sqrt(pulses.charge.astype(np.float64))
    draw_pulses(ax, pulses.position, pulses.t, size, color, level)

    center = np.array([np.average(v, weights=pulses.charge) for v in (pulses.x, pulses.z)])
    if truth:
        t = data.truth
        seen = _visible_part(np.array([t.x0[i], t.z0[i]]), np.array([t.dir_x[i], t.dir_z[i]]), low, high)
        if seen is not None:
            draw_track(ax, *seen)
            center = np.mean(seen, axis=0)
    _draw_arrows(ax, center, directions or {}, low, high)
    if noise or truth or directions:
        draw_legend(ax)
    ax.set_title(f"event {i}: {len(pulses)} pulses", fontsize=10, loc="left")
    return ax


def _time_range(low: np.ndarray, high: np.ndarray) -> tuple[float, float]:
    """Return the times [ns] between which the colors run: while a muon and its light cross the telescope.

    Muons pass the middle of a telescope between 1000 and 2000 ns, the readout ends at 5000 ns.
    """
    half = max(1250.0, float(np.hypot(*(high - low))) / 2 / C_VACUUM + 500)
    return max(0.0, 1750 - half), min(5000.0, 1750 + half)


def _draw_telescope(ax: Axes, modules: Any, low: np.ndarray, high: np.ndarray) -> None:
    """Dark water with the strings and the modules of a telescope."""
    draw_water(ax, low, high)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    for string in np.unique(modules.string):
        on_string = modules.string == string
        x = modules.x[on_string]
        ax.plot([x[0], x[0]], [low[1], modules.z[on_string].max()], color="white", alpha=0.15, lw=0.8, zorder=1)
    ax.scatter(modules.x, modules.z, s=6, color="white", alpha=0.3, lw=0, zorder=2)


def _noise_only(pulses: Any) -> np.ndarray:
    """For every pulse: True if its module has seen no light at all in this event."""
    position = np.stack([pulses.x, pulses.z], axis=1)
    places, module = np.unique(position, axis=0, return_inverse=True)
    module = module.ravel()
    light = np.bincount(module, pulses.charge - pulses.n_noise, minlength=len(places))
    return np.asarray(light[module] == 0)


def _visible_part(point: np.ndarray, along: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray | None:
    """Where a line enters and leaves the picture (a little inside its edge), or None if it passes by."""
    edge = 0.02 * (high - low)
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = np.sort([(low + edge - point) / along, (high - edge - point) / along], axis=0)
    first, last = steps[0].max(), steps[1].min()
    return None if first >= last else point + np.array([[first], [last]]) * along


def _draw_arrows(
    ax: Axes, center: np.ndarray, directions: Mapping[str, float], low: np.ndarray, high: np.ndarray
) -> None:
    """One arrow per direction through ``center``, moved if it would leave the picture."""
    height = float(np.min(high - low))
    for k, (name, angle) in enumerate(directions.items()):
        half = 0.35 * height * np.array([np.cos(angle), np.sin(angle)])
        edge = np.abs(half) + 0.03 * height
        middle = np.clip(center, low + edge, high - edge)
        draw_arrow(ax, middle - half, middle + half, name, k)
