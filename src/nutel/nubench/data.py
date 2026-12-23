"""Events of a telescope in three dimensions: what the telescope saw, and the truth that only the simulation knows.

A module can record hundreds of pulses in one event. Here they are added up: every module that has seen light has one
row, with the time of its first light and its whole charge. The rows of event ``i`` are ``offset[i]:offset[i + 1]``, in
the order of their times.

Positions are (x, y, z) in meters from the middle of the telescope, z upward. Times are in nanoseconds, energies in GeV.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import ArrayLike

from nutel.toy.data import ragged_select

__all__ = ["Events", "Pulses", "Truth", "load", "save"]


@dataclass(frozen=True, eq=False)
class Truth:
    """What really happened in every event.

    Attributes
    ----------
    event_id
        Number of the event in the benchmark.
    direction
        Direction in which the neutrino flew, an arrow of length 1, ``[n_events, 3]``.
    energy
        Energy of the neutrino [GeV].
    muon
        True if the neutrino made a muon, which leaves a long track of light. The others leave only a ball of light.
    vertex
        Place where the neutrino met a nucleus of the water [m], ``[n_events, 3]``: here the light begins.
    """

    event_id: np.ndarray
    direction: np.ndarray
    energy: np.ndarray
    muon: np.ndarray
    vertex: np.ndarray


@dataclass(frozen=True, eq=False)
class Pulses:
    """The modules that have seen light, one row per module and event.

    Attributes
    ----------
    offset
        Event ``i`` has the rows ``offset[i]:offset[i + 1]``.
    x, y, z
        Position of the module [m].
    t
        Time of the first light [ns].
    charge
        All the light of the module in this event, in photoelectrons.
    """

    offset: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    t: np.ndarray
    charge: np.ndarray

    def __len__(self) -> int:
        return len(self.t)

    @property
    def position(self) -> np.ndarray:
        """Positions (x, y, z) of the modules [m], ``[n_rows, 3]``."""
        return np.stack([self.x, self.y, self.z], axis=1)

    def of_event(self, i: int) -> Pulses:
        """Return the rows of one event."""
        rows = slice(int(self.offset[i]), int(self.offset[i + 1]))
        own = {f.name: getattr(self, f.name)[rows] for f in fields(self) if f.name != "offset"}
        return Pulses(offset=np.array([0, rows.stop - rows.start]), **own)


@dataclass(frozen=True, eq=False)
class Events:
    """Many events of one telescope.

    Attributes
    ----------
    truth, pulses
        See :class:`Truth` and :class:`Pulses`.
    modules
        Positions of all modules of the telescope [m], ``[n_modules, 3]``.
    """

    truth: Truth
    pulses: Pulses
    modules: np.ndarray

    def __len__(self) -> int:
        return len(self.truth.energy)

    def __repr__(self) -> str:
        return f"Events({len(self)} events, {len(self.pulses)} modules with light)"

    @property
    def string(self) -> np.ndarray:
        """Number of the string on which every module of the telescope hangs, ``[n_modules]``, counted from 0."""
        return np.unique(self.modules[:, :2], axis=0, return_inverse=True)[1].ravel()

    def keep_modules(self, keep: ArrayLike) -> Events:
        """Return the same events as a smaller telescope would have seen them, one with only some of the modules.

        Every module records its light on its own, so taking modules away changes nothing for the others. An event can
        be left without any light.

        Parameters
        ----------
        keep
            For every module of ``modules``: True if the smaller telescope has it, too.

        Examples
        --------
        A telescope with every second string::

            smaller = events.keep_modules(events.string % 2 == 0)
        """
        keep = np.asarray(keep)
        if keep.dtype != bool or keep.shape != (len(self.modules),):
            raise ValueError(f"keep needs True or False for each of the {len(self.modules)} modules")
        places = np.concatenate([self.modules, self.pulses.position])
        number = np.unique(places, axis=0, return_inverse=True)[1].ravel()  # equal places, equal numbers
        module, row = number[: len(keep)], number[len(keep) :]
        if not np.isin(row, module).all():
            raise ValueError("there is light at places without a module")
        kept = np.isin(row, module[keep])
        event = np.repeat(np.arange(len(self)), np.diff(self.pulses.offset))
        offset = np.concatenate([[0], np.cumsum(np.bincount(event[kept], minlength=len(self)))])
        pulses = {f.name: getattr(self.pulses, f.name)[kept] for f in fields(Pulses) if f.name != "offset"}
        return Events(self.truth, Pulses(offset=offset, **pulses), self.modules[keep])

    def select(self, events: ArrayLike) -> Events:
        """Return some of the events: a boolean mask, or their numbers in any order."""
        index = np.arange(len(self))[np.asarray(events)]
        rows, offset = ragged_select(self.pulses.offset, index)
        pulses = {f.name: getattr(self.pulses, f.name)[rows] for f in fields(Pulses) if f.name != "offset"}
        truth = {f.name: getattr(self.truth, f.name)[index] for f in fields(Truth)}
        return Events(Truth(**truth), Pulses(offset=offset, **pulses), self.modules)


def save(events: Events, path: str | os.PathLike[str]) -> Path:
    """Write events to an HDF5 file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    compact: dict[str, Any] = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    with h5py.File(path, "w") as file:
        file.attrs["content"] = "events of the benchmark NuBench, arXiv:2511.13111, one row per module with light"
        file.create_dataset("modules", data=events.modules)
        for name, table in (("truth", events.truth), ("pulses", events.pulses)):
            for f in fields(table):
                file.create_dataset(f"{name}/{f.name}", data=getattr(table, f.name), **compact)
    return path


def load(path: str | os.PathLike[str]) -> Events:
    """Read events that :func:`save` wrote."""
    with h5py.File(path, "r") as file:
        truth = Truth(**{f.name: file[f"truth/{f.name}"][()] for f in fields(Truth)})
        pulses = Pulses(**{f.name: file[f"pulses/{f.name}"][()] for f in fields(Pulses)})
        return Events(truth, pulses, file["modules"][()])
