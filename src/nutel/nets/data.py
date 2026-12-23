"""From the pulses of a data set to the tables that a network reads.

An event is a list of pulses, and every event has a different number of them. A network wants a table, so
:func:`pad` writes the events below each other, fills the short ones with zeros and returns a mask that marks the real
pulses. :class:`PulseSet` holds the pulses of a whole data set and makes such a table for any choice of events.

Each pulse becomes a token, a row of numbers in units that make them of order one: four for the flat telescopes of the
toy, five for a telescope in three dimensions.

===============================  ==============================================================
``x / 100 m``                    position of the module
``y / 100 m``                    second horizontal position, only in three dimensions
``z / 100 m``                    height of the module
``c (t - 1500 ns) / 100 m``      pulse time as a light path: 1 unit is 333.6 ns (:data:`TIME_UNIT`)
``log(1 + charge)``              charge in photoelectrons
===============================  ==============================================================
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import ArrayLike

from nutel.toy import C_VACUUM, Truth

__all__ = ["LENGTH_UNIT", "TIME_ORIGIN", "TIME_UNIT", "PulseSet", "pad", "pulse_set"]

#: Unit of length of the tokens [m].
LENGTH_UNIT = 100.0

#: Time that becomes zero [ns]: events of the toy cross the detector around 1000 to 2000 ns.
TIME_ORIGIN = 1500.0

#: Unit of time of the tokens [ns]: light in vacuum needs it for one unit of length.
TIME_UNIT = LENGTH_UNIT / C_VACUUM


class PulseData(Protocol):
    """A data set of events: :class:`nutel.toy.SimData` in the plane, or :class:`nutel.nubench.Events`."""

    @property
    def truth(self) -> Any: ...

    @property
    def pulses(self) -> Any: ...

    def select(self, events: Any, /) -> Any: ...


def pad(
    values: ArrayLike | torch.Tensor, offset: ArrayLike | torch.Tensor, max_length: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write events of different length into one table, filled up with zeros.

    Parameters
    ----------
    values
        One row per pulse, all events one after the other, shape ``[n_pulses, ...]``.
    offset
        Event ``i`` has the rows ``offset[i]:offset[i + 1]``.
    max_length
        Keep only the first ``max_length`` pulses of an event. ``None`` keeps all.

    Returns
    -------
    table : torch.Tensor
        Shape ``[n_events, longest event, ...]``.
    mask : torch.Tensor
        Shape ``[n_events, longest event]``: True where the table holds a pulse, False where it is filled up.

    Examples
    --------
    Three events with two, no and three pulses:

    >>> table, mask = pad([1.0, 2.0, 3.0, 4.0, 5.0], [0, 2, 2, 5])
    >>> table
    tensor([[1., 2., 0.],
            [0., 0., 0.],
            [3., 4., 5.]])
    >>> mask
    tensor([[ True,  True, False],
            [False, False, False],
            [ True,  True,  True]])
    """
    values, offset = torch.as_tensor(values), torch.as_tensor(offset)
    first, length = offset[:-1], offset[1:] - offset[:-1]
    if max_length is not None:
        length = length.clamp(max=max_length)
    return _table(values, first, length)


def _table(values: torch.Tensor, first: torch.Tensor, length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Table and mask of the events that start at the rows ``first`` and have ``length`` pulses."""
    longest = int(length.max()) if len(length) else 0
    column = torch.arange(longest, device=values.device)  # 0, 1, 2, ... : number of the pulse in its event
    mask = column < length[:, None]
    row = first[:, None] + column  # row of ``values`` that belongs into each cell
    table = torch.zeros(len(length), longest, *values.shape[1:], dtype=values.dtype, device=values.device)
    table[mask] = values[row[mask]]
    return table, mask


@dataclass(frozen=True, eq=False)
class PulseSet:
    """The pulses of many events as tokens (see the table at the top of this module), ready for a network.

    ``pulses[:1000]``, ``pulses[index]`` and ``pulses[mask]`` select events, ``len(pulses)`` counts them, and
    ``pulses.batch(index)`` makes the padded table of some of them.

    Attributes
    ----------
    tokens
        All pulses, shape ``[n_pulses, dimensions + 2]``. Selections share them.
    first
        Row of the first pulse of every event.
    length
        Number of pulses of every event.
    direction
        True direction of every event, an arrow of length 1: ``[n_events, dimensions]``.
    """

    tokens: torch.Tensor
    first: torch.Tensor
    length: torch.Tensor
    direction: torch.Tensor

    def __len__(self) -> int:
        return len(self.first)

    def __getitem__(self, events: slice | ArrayLike | torch.Tensor) -> PulseSet:
        if isinstance(events, (int, np.integer)):
            raise TypeError(f"select events with a slice or an array, e.g. pulses[{events}:{events + 1}]")
        index = events if isinstance(events, slice) else torch.as_tensor(events, device=self.first.device)
        return replace(self, first=self.first[index], length=self.length[index], direction=self.direction[index])

    def __repr__(self) -> str:
        return f"PulseSet({len(self)} events, {int(self.length.sum())} pulses, on {self.tokens.device})"

    @property
    def dimensions(self) -> int:
        """2 for a flat telescope, otherwise 3."""
        return self.direction.shape[1]

    def batch(self, index: slice | ArrayLike | torch.Tensor = slice(None)) -> tuple[torch.Tensor, torch.Tensor]:
        """Table and mask of the chosen events (see :func:`pad`).

        Their shapes are ``[n, longest event, dimensions + 2]`` and ``[n, longest event]``.
        """
        chosen = self[index]
        return _table(chosen.tokens, chosen.first, chosen.length)

    def to(self, device: str | torch.device) -> PulseSet:
        """Return the same pulses on another device."""
        return PulseSet(*(getattr(self, name).to(device) for name in ("tokens", "first", "length", "direction")))


def pulse_set(data: PulseData, max_pulses: int = 256) -> PulseSet:
    """Turn the pulses of a data set into tokens.

    Parameters
    ----------
    data
        A data set, e.g. from :func:`nutel.toy.load` or :func:`nutel.nubench.load`.
    max_pulses
        Of a longer event only the earliest pulses are kept. When every pulse looks at every other, an event with
        twice as many pulses costs four times as much time, so a few huge events would slow everything down.
    """
    p = data.pulses
    tokens = np.column_stack(
        [
            p.position / LENGTH_UNIT,
            (p.t.astype(np.float64) - TIME_ORIGIN) / TIME_UNIT,
            np.log1p(p.charge.astype(np.float64)),
        ]
    )
    offset = torch.as_tensor(p.offset)
    return PulseSet(
        tokens=torch.as_tensor(tokens, dtype=torch.float32),
        first=offset[:-1],
        length=(offset[1:] - offset[:-1]).clamp(max=max_pulses),
        direction=_directions(data.truth),
    )


def _directions(truth: Any) -> torch.Tensor:
    """Arrows of length 1 in the true directions; the toy knows them as angles."""
    if not isinstance(truth, Truth):
        return torch.as_tensor(truth.direction, dtype=torch.float32)
    angle = torch.as_tensor(truth.angle, dtype=torch.float32)
    return torch.stack([angle.cos(), angle.sin()], dim=1)
