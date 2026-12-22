"""Take small pieces out of the archive of the benchmark, without the other 68.9 GB.

The events of the telescope Flower L lie in one large file on a server of the University of Copenhagen. The file is not
compressed, and the server hands out any part of it, so :func:`fetch` asks for a few pieces only. Each holds 25 000
events, and a table with the truth belongs to it.

The benchmark has two kinds of pieces. Networks learn from the training pieces and are tested with the test pieces, and
nobody may learn from a test piece.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import Events, Pulses, Truth

__all__ = ["ARCHIVE", "TEST", "TRAINING", "Piece", "fetch", "read_events"]

#: The archive of Flower L (Parquet) on the server of the benchmark, from its page github.com/graphnet-team/NuBench.
ARCHIVE = "https://sid.erda.dk/share_redirect/HBIS5alCHj"

#: The last step of the simulation, which the test pieces have seen and the training pieces have not (paper, appendix
#: B.1): every time is off by about 1 ns, every charge by about 0.25 photoelectrons.
SMEAR_TIME, SMEAR_CHARGE = 1.0, 0.25


@dataclass(frozen=True)
class Piece:
    """A file inside the archive: its name, its first byte, its size [bytes] and its checksum (SHA-256)."""

    name: str
    start: int
    size: int
    sha256: str


#: Pulses and truth of 25 000 events to learn from.
TRAINING = (
    Piece(
        "merged_photons_1.parquet",
        29_040_731_136,
        61_974_327,
        "1885ca72383db576a9b867fe780f1133981393803fd18f6a6d2563f6b5d8066a",
    ),
    Piece(
        "mc_truth_1.parquet",
        66_957_129_216,
        2_477_349,
        "ee3260cf0da0c3b711da822a100afdbdc20e34160383bc8fcd824163e8c62b54",
    ),
)

#: Pulses and truth of 25 000 events of the test.
TEST = (
    Piece(
        "pulses_no_noise_913.parquet",
        117_456_384,
        119_681_608,
        "408be5a2de758d4bf3ba4c108532a48dfb3ef4fe66a6e59cd1dc45905ad361eb",
    ),
    Piece(
        "mc_truth_913.parquet",
        67_713_228_288,
        2_474_131,
        "b35c0eccbb4a27119041b37a92a5f89e9e211018a5f3cff3b84e79f2448533e0",
    ),
)


def fetch(pieces: Iterable[Piece], folder: str | os.PathLike[str], archive: str = ARCHIVE) -> list[Path]:
    """Download pieces of the archive into a folder. A piece that is there already is kept.

    Returns
    -------
    list of pathlib.Path
        The files, in the order of the pieces.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for piece in pieces:
        path = folder / piece.name
        paths.append(path)
        if path.exists() and _checksum(path.read_bytes()) == piece.sha256:
            continue
        print(f"fetching {piece.name}, {piece.size / 1e6:.0f} MB", flush=True)
        part = {"Range": f"bytes={piece.start}-{piece.start + piece.size - 1}"}
        with urllib.request.urlopen(urllib.request.Request(archive, headers=part), timeout=120) as answer:
            content = answer.read(piece.size + 1)  # a server that sends everything is stopped after this piece
        if _checksum(content) != piece.sha256:
            raise OSError(f"{piece.name} did not arrive as expected ({len(content)} bytes): try again later")
        path.write_bytes(content)
    return paths


def _checksum(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def read_events(
    pulses: str | os.PathLike[str], truth: str | os.PathLike[str], smear: np.random.Generator | None = None
) -> Events:
    """Read a piece of the benchmark (needs pyarrow) and add up the pulses of every module.

    Parameters
    ----------
    pulses, truth
        The two files of a piece.
    smear
        Random numbers for the last step of the simulation, which a training piece still needs (:data:`SMEAR_TIME`,
        :data:`SMEAR_CHARGE`). ``None`` for a test piece.
    """
    import pyarrow.parquet as parquet

    table = parquet.read_table(pulses)
    p = {name: table.column(name).to_numpy() for name in table.schema.names}
    table = parquet.read_table(truth)
    q = {name: table.column(name).to_numpy() for name in table.schema.names}
    return _events(p, q, smear)


def _events(p: dict[str, np.ndarray], q: dict[str, np.ndarray], smear: np.random.Generator | None) -> Events:
    """Events from the columns of the pulse table ``p`` and of the truth table ``q``."""
    t, charge = p["t"].astype(np.float64), p["charge"].astype(np.float64)
    if smear is not None:
        t = np.abs(t + smear.normal(0, SMEAR_TIME, len(t)))
        charge = np.abs(charge + smear.normal(0, SMEAR_CHARGE, len(charge)))
    order = np.argsort(q["event_no"])
    q = {name: column[order] for name, column in q.items()}
    event = np.searchsorted(q["event_no"], p["event_no"])

    # The same module can have positions that differ in the last digits: they are rounded to 0.1 m.
    place = np.stack([p["sensor_pos_x"], p["sensor_pos_y"], p["sensor_pos_z"]], axis=1).astype(np.float64)
    modules, module = np.unique(np.round(place, 1), axis=0, return_inverse=True)
    middle = 0.5 * (modules.min(axis=0) + modules.max(axis=0))

    # One row per event and module: sorted by both and by the time, the first pulse of a module starts its row.
    key = event.astype(np.int64) * len(modules) + module.ravel()
    order = np.lexsort((t, key))
    first = np.flatnonzero(np.diff(key[order], prepend=-1))
    t, charge = t[order][first], np.add.reduceat(charge[order], first)
    event, module = np.divmod(key[order][first], len(modules))
    order = np.lexsort((t, event))
    x, y, z = (modules - middle)[module[order]].T.astype(np.float32)
    offset = np.concatenate([[0], np.cumsum(np.bincount(event, minlength=len(q["event_no"])))])
    rows = Pulses(offset, x, y, z, t[order].astype(np.float32), charge[order].astype(np.float32))
    vertex = np.stack([q["initial_state_x"], q["initial_state_y"], q["initial_state_z"]], axis=1) - middle
    truth = Truth(
        event_id=q["event_no"].astype(np.int64),
        direction=_direction(q["initial_state_zenith"], q["initial_state_azimuth"]).astype(np.float32),
        energy=q["initial_state_energy"].astype(np.float32),
        muon=q["interaction"] == 1,
        vertex=vertex.astype(np.float32),
    )
    return Events(truth, rows, (modules - middle).astype(np.float32))


def _direction(zenith: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Direction of flight from the two angles of the benchmark, ``[n_events, 3]``.

    Zenith 0 means upward. The azimuth points to where the neutrino comes from: in the events with a muon, the light
    moves against it.
    """
    return np.stack([-np.sin(zenith) * np.cos(azimuth), -np.sin(zenith) * np.sin(azimuth), np.cos(zenith)], axis=1)
