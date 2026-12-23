"""Dark water and glowing pulses: the look that the event pictures of the package share.

The pictures themselves are made by :func:`nutel.toy.water.show_event` (a flat telescope) and
:func:`nutel.nubench.show_event` (one in three dimensions). Needs matplotlib.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: The water, from the lower edge of the picture to the upper one.
WATER = ("#071527", "#17456e")

#: Time of a pulse, from early to late.
TIME = ((0.0, "#fff6c2"), (0.30, "#ffc65c"), (0.62, "#ff8a80"), (0.80, "#e070b0"), (1.0, "#9a6bea"))

LIGHT = "#ffd76a"
NOISE = "#ff5252"

#: Colors of the arrows, in the order of ``directions``.
ARROWS = ("#66d9ff", "#b9f27c", "#ff9f43", "#e59bff")

#: Brightness that is drawn as the brightest glow; 1 is an average pulse.
FULL = 2.4

#: Size of a glow relative to its pulse, and its opacity.
_HALO = ((3.2, 0.26), (7.5, 0.13), (15.0, 0.07))


def levels(brightness: Any, n: int) -> np.ndarray:
    """Return the brightness of ``n`` pulses between 0 (dark) and 1; ``None`` makes them all alike."""
    level = np.full(n, 0.55 * FULL) if brightness is None else np.asarray(brightness, dtype=np.float64)
    if level.shape != (n,):
        raise ValueError(f"brightness needs one number per pulse: {n}, got the shape {level.shape}")
    return np.clip(level / FULL, 0.0, 1.0)


def time_colors(first: float, last: float) -> Any:
    """Return the color scale of the times between ``first`` and ``last`` [ns]."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    return ScalarMappable(Normalize(first, last), LinearSegmentedColormap.from_list("time", TIME))


def draw_water(ax: Axes, low: np.ndarray, high: np.ndarray) -> None:
    """Fill the picture between the corners ``low`` and ``high`` with dark water."""
    from matplotlib.colors import LinearSegmentedColormap

    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.imshow(
        np.linspace(0, 1, 256)[:, None],
        extent=(low[0], high[0], low[1], high[1]),
        origin="lower",
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list("water", WATER),
        zorder=0,
    )
    ax.set_aspect("equal")


def draw_pulses(ax: Axes, place: np.ndarray, t: np.ndarray, size: np.ndarray, color: np.ndarray, level: Any) -> None:
    """Every pulse as a dot with a glow around it; ``level`` goes from 0 (dark) to 1.

    Bright pulses lie on top, and of equally bright ones the first: it would hide below a later pulse of its module.
    """
    order = np.lexsort((-t, level))
    level, size, place = level[order], size[order], place[order]
    white = 0.7 * np.clip(2 * level - 1, 0, 1)[:, None]  # the brightest pulses turn white
    color = np.clip(color[order] * (1 - white) + white, 0, 1)  # rounding can lead just above 1
    for grow, opacity in _HALO:
        glow = np.column_stack([color, opacity * level**1.3])
        ax.scatter(place[:, 0], place[:, 1], s=size * grow * level, c=glow, lw=0, zorder=4)
    dot = np.column_stack([color, 0.08 + 0.92 * np.clip(1.6 * level, 0, 1)])
    ax.scatter(place[:, 0], place[:, 1], s=size * (0.35 + 0.75 * level), c=dot, lw=0, zorder=5)


def draw_track(ax: Axes, start: np.ndarray, end: np.ndarray, label: str = "true track") -> None:
    """Draw the true track as a dashed line with an arrowhead at its end."""
    ax.plot(*np.array([start, end]).T, color="white", lw=1.3, ls=(0, (5, 4)), zorder=3, label=label)
    back = end - 0.02 * (end - start)
    head = {"arrowstyle": "-|>", "color": "white", "lw": 1.3, "mutation_scale": 18, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", xy=tuple(end), xytext=tuple(back), arrowprops=head, zorder=6)


def draw_star(ax: Axes, place: np.ndarray) -> None:
    """Mark the place where a neutrino met a nucleus of the water."""
    x, y = place
    ax.scatter([x], [y], s=170, marker="*", color="white", ec="black", lw=0.6, zorder=9, label="here it met a nucleus")


def draw_arrow(ax: Axes, tail: np.ndarray, tip: np.ndarray, name: str, number: int) -> None:
    """Draw an answer as an arrow; ``number`` picks its color."""
    color = ARROWS[number % len(ARROWS)]
    style = {"arrowstyle": "-|>", "color": color, "lw": 2.6, "mutation_scale": 18, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", xy=tuple(tip), xytext=tuple(tail), arrowprops=style, zorder=8, gid=name)
    ax.plot([], [], color=color, lw=2.6, label=name)


def draw_legend(ax: Axes, columns: int = 5) -> None:
    """Legend above the picture, on the right, if there is anything to explain."""
    if not ax.get_legend_handles_labels()[0]:
        return  # for example a muon that has passed outside of the picture
    style = {"facecolor": "#0d2740", "edgecolor": "none", "labelcolor": "white", "fontsize": 8, "framealpha": 1}
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=columns, columnspacing=1.2, **style)
