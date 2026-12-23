"""One event as you would see it in the dark water: every pulse glows at its optical module.

:func:`show_event` draws the pictures of the notebooks::

    from nutel.toy.water import show_event

    show_event(data, 12)                                     # the pulses, colored by their time
    show_event(data, 12, truth=True, noise=True)             # what really happened: noise is red
    show_event(data, 12, truth=True, directions={"network": angle[12]})  # an answer as an arrow

:func:`show_photons` shows the way of every photon as well. The displays of :mod:`nutel.toy.plot` have exact scales for
charges and times; these two are made for a first look. They need matplotlib.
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
    draw_star,
    draw_track,
    draw_water,
    levels,
    time_colors,
)

from .config import C_VACUUM
from .data import PointType, SimData, Truth
from .events import CASCADE, STARTING

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["show_event", "show_photons"]

#: The way of a photon that a module has caught, on the straight way or after a detour, and of a lost one.
CAUGHT, DETOUR, LOST = LIGHT, "#ff9f43", "#9fb6cb"

#: Largest number of lost photons in a picture.
MAX_LOST = 2000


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
        Draw the true track (dashed, with an arrowhead where the muon leaves the picture), and a star where a neutrino
        met a nucleus of the water.
    noise
        Show what the simulation knows: modules that have seen nothing but noise are red, the others yellow.
    ax
        Axes to draw into. ``None`` makes a new figure, with a color bar for the time.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, for a title or a file: ``show_event(data, 12).figure.savefig("event.png")``.
    """
    from matplotlib.colors import to_rgb

    pulses, modules = data.pulses.of_event(i), data.detector(i).geometry
    if len(pulses) == 0:
        raise ValueError(f"event {i} has no pulses: choose another one")
    level = levels(brightness, len(pulses))
    own_figure = ax is None
    ax, low, high = _draw_telescope(ax, modules)

    time = time_colors(*_time_range(low, high))
    if noise:
        color = np.where(_noise_only(pulses)[:, None], to_rgb(NOISE), to_rgb(LIGHT))
        source = "cascade" if data.truth.type[i] == CASCADE else "muon"
        for name, shade in ((f"light of the {source}", LIGHT), ("noise", NOISE)):
            ax.plot([], [], "o", color=shade, ms=5, label=name)
    elif brightness is not None:
        color = np.tile(to_rgb(LIGHT), (len(pulses), 1))
    else:
        color = time.to_rgba(pulses.t)[:, :3]
        if own_figure:
            ax.figure.colorbar(time, ax=ax, label="time [ns]", shrink=0.9)
    draw_pulses(ax, pulses.position, pulses.t, _size(pulses), color, level)

    center = np.array([np.average(v, weights=pulses.charge) for v in (pulses.x, pulses.z)])
    if truth:
        center = _draw_truth(ax, data.truth, i, low, high, center)
    _draw_arrows(ax, center, directions or {}, low, high)
    if noise or truth or directions:
        draw_legend(ax)
    ax.set_title(f"event {i}: {len(pulses)} pulses", fontsize=10, loc="left")
    return ax


def show_photons(data: SimData, i: int, *, ax: Axes | None = None) -> Axes:
    """Draw event ``i`` with the way of every photon.

    A yellow line is a photon that a module has caught, an orange one was scattered before, on a detour. The gray ones
    are lost: most of them have been absorbed. Modules that have seen nothing but noise are red. The data set must hold
    the ways of the photons: ``simulate(..., save_paths=1)`` keeps them for the first event.

    Parameters
    ----------
    data, i
        A data set and the number of the event.
    ax
        Axes to draw into. ``None`` makes a new figure.

    Returns
    -------
    matplotlib.axes.Axes
        The axes. The title says how many photons the modules have caught.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb

    ways = None if data.paths is None else data.paths.of_event(int(data.truth.event_id[i]))
    if data.paths is None or ways is None or len(ways) == 0:
        raise ValueError(f"event {i} has no photon paths: simulate it with save_paths={i + 1}")
    ax, low, high = _draw_telescope(ax, data.detector(i).geometry)
    _draw_truth(ax, data.truth, i, low, high, 0.5 * (low + high))

    caught, detour = data.paths.fate[ways] == PointType.DETECT, data.paths.n_scatter[ways] > 0
    lost = np.random.default_rng(0).permutation(ways[~caught])[:MAX_LOST]
    for name, which, shade, width, opacity in (
        ("lost", lost, LOST, 0.5, 0.35),
        ("after a detour", ways[caught & detour], DETOUR, 1.3, 0.9),
        ("caught", ways[caught & ~detour], CAUGHT, 1.3, 0.9),
    ):
        lines = [np.stack(data.paths.polyline(int(k))[:2], axis=1) for k in which]
        ax.add_collection(LineCollection(lines, colors=shade, lw=width, alpha=opacity, zorder=2.5), autolim=False)
        ax.plot([], [], color=shade, lw=1.5, label=name)

    pulses = data.pulses.of_event(i)
    dark = _noise_only(pulses)
    color = np.where(dark[:, None], to_rgb(NOISE), to_rgb(LIGHT))
    draw_pulses(ax, pulses.position, pulses.t, _size(pulses), color, levels(None, len(pulses)))
    if dark.any():
        ax.plot([], [], "o", color=NOISE, ms=5, label="noise")
    draw_legend(ax, columns=3)
    ax.set_title(f"{caught.sum()} of {len(ways)} photons caught", fontsize=10, loc="left")
    return ax


def _size(pulses: Any) -> np.ndarray:
    """Area of the dot of every pulse [points squared]: it grows with the charge."""
    return np.asarray(24 + 20 * np.sqrt(pulses.charge.astype(np.float64)))


def _time_range(low: np.ndarray, high: np.ndarray) -> tuple[float, float]:
    """Return the times [ns] between which the colors run: while a muon and its light cross the telescope.

    Muons pass the middle of a telescope between 1000 and 2000 ns, the readout ends at 5000 ns.
    """
    half = max(1250.0, float(np.hypot(*(high - low))) / 2 / C_VACUUM + 500)
    return max(0.0, 1750 - half), min(5000.0, 1750 + half)


def _draw_telescope(ax: Axes | None, modules: Any) -> tuple[Axes, np.ndarray, np.ndarray]:
    """Draw dark water with the strings and the modules of a telescope. Return the axes and two corners of the picture.

    Without ``ax`` it makes a new figure.
    """
    import matplotlib.pyplot as plt

    low = np.array([modules.x.min(), modules.z.min()]) - 30.0
    high = np.array([modules.x.max(), modules.z.max()]) + 30.0
    if ax is None:
        height = float(np.clip(8.2 * (high - low)[1] / (high - low)[0] + 0.9, 3.0, 5.2))
        ax = plt.subplots(figsize=(10, height), layout="constrained")[1]
    draw_water(ax, low, high)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    for string in np.unique(modules.string):
        on_string = modules.string == string
        x = modules.x[on_string]
        ax.plot([x[0], x[0]], [low[1], modules.z[on_string].max()], color="white", alpha=0.15, lw=0.8, zorder=1)
    ax.scatter(modules.x, modules.z, s=6, color="white", alpha=0.3, lw=0, zorder=2)
    return ax, low, high


def _draw_truth(ax: Axes, truth: Truth, i: int, low: np.ndarray, high: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Draw what really happened in event ``i``. Return the point through which an answer should pass."""
    point, along = np.array([truth.x0[i], truth.z0[i]]), np.array([truth.dir_x[i], truth.dir_z[i]])
    kind = truth.type[i]
    if kind != CASCADE:
        seen = _visible_part(point, along, low, high, start=0.0 if kind == STARTING else -np.inf)
        if seen is not None:
            draw_track(ax, *seen)
            center = np.mean(seen, axis=0)
    if kind in (STARTING, CASCADE):
        center = point
        if np.all((low < point) & (point < high)):
            draw_star(ax, point)
    return center


def _noise_only(pulses: Any) -> np.ndarray:
    """For every pulse: True if its module has seen no light at all in this event."""
    position = np.stack([pulses.x, pulses.z], axis=1)
    places, module = np.unique(position, axis=0, return_inverse=True)
    module = module.ravel()
    light = np.bincount(module, pulses.charge - pulses.n_noise, minlength=len(places))
    return np.asarray(light[module] == 0)


def _visible_part(
    point: np.ndarray, along: np.ndarray, low: np.ndarray, high: np.ndarray, start: float = -np.inf
) -> np.ndarray | None:
    """Where a line enters and leaves the picture (a little inside its edge), or None if it passes by.

    The line begins ``start`` meters after ``point``.
    """
    edge = 0.02 * (high - low)
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = np.sort([(low + edge - point) / along, (high - edge - point) / along], axis=0)
    first, last = max(start, steps[0].max()), steps[1].min()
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
