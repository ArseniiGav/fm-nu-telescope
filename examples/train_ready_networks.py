"""Train the ready networks of the package, which ``nutel.nets.pretrained`` loads.

You do not need this script to use them. It documents how they were made::

    python examples/train_ready_networks.py --only one-telescope
    python examples/train_ready_networks.py --only 64-telescopes
    python examples/train_ready_networks.py --only nubench --pieces FOLDER
    python examples/train_ready_networks.py --only four-telescopes --pieces FOLDER

* ``one-telescope``: a transformer that has seen 100 000 tracks in the default telescope;
* ``64-telescopes``: the same network, trained on 100 000 tracks in 64 different telescopes of the default family;
* ``nubench``: the same network in three dimensions, trained on 1 000 000 events of the benchmark NuBench, all in
  Flower L;
* ``four-telescopes``: the same again, trained on 1 000 000 events in four other telescopes of the benchmark, 250 000
  each: Triangle, Cluster, Hexagon and Flower XL.

The last two need training pieces of the benchmark (:data:`PIECES`). Unpack them from the archives (see
``docs/nubench.md``) into the folder, one folder per telescope: ``FOLDER/flower_l/merged_photons/`` and
``FOLDER/flower_l/mc_truth/``. With a GPU the first two networks take a few minutes and the others up to an hour,
without one much longer.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from nutel.nets import PulseSet, Transformer, fit, pulse_set, save_model
from nutel.nets.files import WEIGHTS
from nutel.nubench import read_events
from nutel.toy import SimData, generate, light_pulses, preset

N_EVENTS = 100_000
EPOCHS = 20

#: Smallest number of pulses with light, as in ``make_network_data.py``.
MIN_LIGHT = 5

#: Seed of the 64 telescopes. The telescopes of the tests have other seeds: the network has never seen them.
GEOMETRY_SEED = 0


def one_telescope(seed: int) -> SimData:
    """Tracks in the default telescope."""
    config = preset("full", medium="water", event_type="track")
    return generate(round(1.12 * N_EVENTS), config=config, seed=seed, level="pulses", progress=True)


def many_telescopes(seed: int, n_telescopes: int = 64) -> SimData:
    """Tracks in telescopes of the default family: other distances, other water, more or fewer strings."""
    config = preset("full", medium="water", event_type="track")
    each = round(1.25 * N_EVENTS / n_telescopes)
    return generate(
        config=config,
        seed=seed,
        level="pulses",
        n_geometries=n_telescopes,
        events_per_geometry=each,
        family="default",
        geometry_seed=GEOMETRY_SEED,
        progress=True,
    )


#: How to make the tracks of the toy, and the seed (other seeds than those of the data of the tasks).
TRACKS = {"one-telescope": (one_telescope, 201), "64-telescopes": (many_telescopes, 202)}

#: Training pieces of the benchmark with 25 000 events each. Piece 1 of Flower L is that of the tasks.
PIECES = {
    "nubench": {"flower_l": range(2, 42)},
    "four-telescopes": dict.fromkeys(("triangle", "cluster", "hexagon", "flower_xl"), range(10)),
}


def tracks(name: str) -> PulseSet:
    """Tracks of the toy with enough light, in random order."""
    make, seed = TRACKS[name]
    data = make(seed)
    bright = (light_pulses(data) >= MIN_LIGHT).nonzero()[0]
    chosen = torch.randperm(len(bright), generator=torch.Generator().manual_seed(seed))[:N_EVENTS]
    print(f"{name}: {len(chosen)} of {len(data)} tracks", flush=True)
    return pulse_set(data)[bright[chosen.sort().values.numpy()]]


def benchmark(name: str, folder: Path) -> PulseSet:
    """One million events of the benchmark."""
    parts = []
    for telescope, numbers in PIECES[name].items():
        for k in numbers:
            files = [folder / telescope / kind / f"{kind}_{k}.parquet" for kind in ("merged_photons", "mc_truth")]
            parts.append(pulse_set(read_events(*files, smear=np.random.default_rng(k))))
    start = np.cumsum([0] + [len(part.tokens) for part in parts[:-1]]).tolist()
    return PulseSet(
        tokens=torch.cat([part.tokens for part in parts]),
        first=torch.cat([part.first + row for part, row in zip(parts, start, strict=True)]),
        length=torch.cat([part.length for part in parts]),
        direction=torch.cat([part.direction for part in parts]),
    )


def main() -> None:
    """Get the events, train and save."""
    parser = argparse.ArgumentParser(description="Train a ready network of the package.")
    parser.add_argument("--only", choices=[*TRACKS, *PIECES], required=True, help="the network to train")
    parser.add_argument("--pieces", type=Path, help="folder with pieces of the benchmark, one folder per telescope")
    args = parser.parse_args()
    if args.only in PIECES and args.pieces is None:
        parser.error(f"{args.only} needs --pieces, a folder with pieces of the benchmark")
    start = time.perf_counter()
    if args.only in PIECES:
        pulses, options = benchmark(args.only, args.pieces), {"dimensions": 3}
        training = {"epochs": 10, "batch_size": 512, "lr": 2e-3}
    else:
        pulses, options = tracks(args.only), {}
        training = {"epochs": EPOCHS, "batch_size": 256}
    print(f"{args.only}: {pulses}, {time.perf_counter() - start:.0f} s", flush=True)
    torch.manual_seed(1)
    network = Transformer(**options)
    fit(network, pulses, seed=1, **training)
    print("wrote", save_model(network, WEIGHTS / f"{args.only}.pt"), flush=True)


if __name__ == "__main__":
    main()
