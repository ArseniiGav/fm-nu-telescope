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

from .config import C_VACUUM
from .data import SimData

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["show_event"]

#: The water, from the lower edge of the picture to the upper one.
_WATER = ("#071527", "#17456e")

#: Time of a pulse, from early to late.
_TIME = ((0.0, "#fff6c2"), (0.30, "#ffc65c"), (0.62, "#ff8a80"), (0.80, "#e070b0"), (1.0, "#9a6bea"))

_LIGHT = "#ffd76a"
_NOISE = "#ff5252"

#: Colors of the arrows, in the order of ``directions``.
_ARROWS = ("#66d9ff", "#b9f27c", "#ff9f43", "#e59bff")

#: Brightness that is drawn as the brightest glow; 1 is an average pulse.
_FULL = 2.4

#: Size of a glow relative to its pulse, and its opacity.
_HALO = ((3.2, 0.26), (7.5, 0.13), (15.0, 0.07))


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
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb

    pulses, modules = data.pulses.of_event(i), data.detector(i).geometry
    level = np.full(len(pulses), 0.55 * _FULL) if brightness is None else np.asarray(brightness, dtype=np.float64)
    if level.shape != (len(pulses),):
        raise ValueError(f"brightness needs one number per pulse: {len(pulses)}, got the shape {level.shape}")
    low = np.array([modules.x.min(), modules.z.min()]) - 30.0
    high = np.array([modules.x.max(), modules.z.max()]) + 30.0
    own_figure = ax is None
    if ax is None:
        height = float(np.clip(8.2 * (high - low)[1] / (high - low)[0] + 0.9, 3.0, 5.2))
        ax = plt.subplots(figsize=(10, height), layout="constrained")[1]
    _draw_water(ax, modules, low, high)

    time = ScalarMappable(Normalize(*_time_range(low, high)), LinearSegmentedColormap.from_list("time", _TIME))
    if noise:
        color = np.where(_noise_only(pulses)[:, None], to_rgb(_NOISE), to_rgb(_LIGHT))
        for name, shade in (("light of the muon", _LIGHT), ("noise", _NOISE)):
            ax.plot([], [], "o", color=shade, ms=5, label=name)
    elif brightness is not None:
        color = np.tile(to_rgb(_LIGHT), (len(pulses), 1))
    else:
        color = time.to_rgba(pulses.t)[:, :3]
        if own_figure:
            ax.figure.colorbar(time, ax=ax, label="time [ns]", shrink=0.9)
    _draw_pulses(ax, pulses, color, np.clip(level / _FULL, 0.0, 1.0))

    center = np.array([np.average(v, weights=pulses.charge) for v in (pulses.x, pulses.z)])
    if truth:
        t = data.truth
        seen = _visible_part(np.array([t.x0[i], t.z0[i]]), np.array([t.dir_x[i], t.dir_z[i]]), low, high)
        if seen is not None:
            _draw_track(ax, *seen)
            center = np.mean(seen, axis=0)
    _draw_arrows(ax, center, directions or {}, low, high)
    if noise or truth or directions:
        style = {"facecolor": "#0d2740", "edgecolor": "none", "labelcolor": "white", "fontsize": 8, "framealpha": 1}
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=5, columnspacing=1.2, **style)
    ax.set_title(f"event {i}: {len(pulses)} pulses", fontsize=10, loc="left")
    return ax


def _time_range(low: np.ndarray, high: np.ndarray) -> tuple[float, float]:
    """Return the times [ns] between which the colors run: while a muon and its light cross the telescope.

    Muons pass the middle of a telescope between 1000 and 2000 ns, the readout ends at 5000 ns.
    """
    half = max(1250.0, float(np.hypot(*(high - low))) / 2 / C_VACUUM + 500)
    return max(0.0, 1750 - half), min(5000.0, 1750 + half)


def _draw_water(ax: Axes, modules: Any, low: np.ndarray, high: np.ndarray) -> None:
    """Dark water with the strings and the modules of a telescope."""
    from matplotlib.colors import LinearSegmentedColormap

    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.imshow(
        np.linspace(0, 1, 256)[:, None],
        extent=(low[0], high[0], low[1], high[1]),
        origin="lower",
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list("water", _WATER),
        zorder=0,
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    for string in np.unique(modules.string):
        on_string = modules.string == string
        x = modules.x[on_string]
        ax.plot([x[0], x[0]], [low[1], modules.z[on_string].max()], color="white", alpha=0.15, lw=0.8, zorder=1)
    ax.scatter(modules.x, modules.z, s=6, color="white", alpha=0.3, lw=0, zorder=2)


def _draw_pulses(ax: Axes, pulses: Any, color: np.ndarray, level: np.ndarray) -> None:
    """Every pulse as a dot with a glow around it; ``level`` goes from 0 (dark) to 1.

    Bright pulses lie on top, and of equally bright ones the first: it would hide below a later pulse of its module.
    """
    order = np.lexsort((-pulses.t, level))
    level = level[order]
    size = 24 + 20 * np.sqrt(pulses.charge[order].astype(np.float64))
    white = 0.7 * np.clip(2 * level - 1, 0, 1)[:, None]  # the brightest pulses turn white
    color = np.clip(color[order] * (1 - white) + white, 0, 1)  # rounding can lead just above 1
    for grow, opacity in _HALO:
        glow = np.column_stack([color, opacity * level**1.3])
        ax.scatter(pulses.x[order], pulses.z[order], s=size * grow * level, c=glow, lw=0, zorder=4)
    dot = np.column_stack([color, 0.08 + 0.92 * np.clip(1.6 * level, 0, 1)])
    ax.scatter(pulses.x[order], pulses.z[order], s=size * (0.35 + 0.75 * level), c=dot, lw=0, zorder=5)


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


def _draw_track(ax: Axes, start: np.ndarray, end: np.ndarray) -> None:
    """Draw the true track as a dashed line with an arrowhead at its end."""
    ax.plot(*np.array([start, end]).T, color="white", lw=1.3, ls=(0, (5, 4)), zorder=3, label="true track")
    back = end - 0.02 * (end - start)
    head = {"arrowstyle": "-|>", "color": "white", "lw": 1.3, "mutation_scale": 18, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", xy=tuple(end), xytext=tuple(back), arrowprops=head, zorder=6)


def _draw_arrows(
    ax: Axes, center: np.ndarray, directions: Mapping[str, float], low: np.ndarray, high: np.ndarray
) -> None:
    """One arrow per direction through ``center``, moved if it would leave the picture."""
    height = float(np.min(high - low))
    for k, (name, angle) in enumerate(directions.items()):
        color = _ARROWS[k % len(_ARROWS)]
        half = 0.35 * height * np.array([np.cos(angle), np.sin(angle)])
        edge = np.abs(half) + 0.03 * height
        middle = np.clip(center, low + edge, high - edge)
        style = {"arrowstyle": "-|>", "color": color, "lw": 2.6, "mutation_scale": 18, "shrinkA": 0, "shrinkB": 0}
        ax.annotate("", xy=tuple(middle + half), xytext=tuple(middle - half), arrowprops=style, zorder=8, gid=name)
        ax.plot([], [], color=color, lw=2.6, label=name)
