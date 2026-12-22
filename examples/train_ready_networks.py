"""Train the ready networks of the package, which ``nutel.nets.pretrained`` loads.

You do not need this script to use them. It documents how they were made::

    python examples/train_ready_networks.py --only one-telescope
    python examples/train_ready_networks.py --only 64-telescopes
    python examples/train_ready_networks.py --only nubench --pieces FOLDER

* ``one-telescope``: a transformer that has seen 100 000 tracks in the default telescope;
* ``64-telescopes``: the same network, trained on 100 000 tracks in 64 different telescopes of the default family;
* ``nubench``: the same network in space, trained on 1 000 000 events of the benchmark NuBench. They are the training
  pieces 2 to 41 of Flower L: unpack the archive of the benchmark (68.9 GB, see ``docs/nubench.md``) into the folder.

With a GPU the first two take a few minutes and the last one an hour, without one much longer.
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

#: Training pieces of Flower L with 25 000 events each; piece 1 is that of the tasks.
PIECES = range(2, 42)


def tracks(name: str) -> PulseSet:
    """Tracks of the toy with enough light, in random order."""
    make, seed = TRACKS[name]
    data = make(seed)
    bright = (light_pulses(data) >= MIN_LIGHT).nonzero()[0]
    chosen = torch.randperm(len(bright), generator=torch.Generator().manual_seed(seed))[:N_EVENTS]
    print(f"{name}: {len(chosen)} of {len(data)} tracks", flush=True)
    return pulse_set(data)[bright[chosen.sort().values.numpy()]]


def benchmark(folder: Path) -> PulseSet:
    """One million events of the benchmark."""
    parts = []
    for k in PIECES:
        pulses, truth = folder / f"merged_photons/merged_photons_{k}.parquet", folder / f"mc_truth/mc_truth_{k}.parquet"
        parts.append(pulse_set(read_events(pulses, truth, smear=np.random.default_rng(k))))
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
    parser.add_argument("--only", choices=[*TRACKS, "nubench"], required=True, help="the network to train")
    parser.add_argument("--pieces", type=Path, help="folder with the unpacked archive of Flower L (for nubench)")
    args = parser.parse_args()
    if args.only == "nubench" and args.pieces is None:
        parser.error("nubench needs --pieces, the folder with the unpacked archive of Flower L")
    start = time.perf_counter()
    if args.only == "nubench":
        pulses, options = benchmark(args.pieces), {"dimensions": 3}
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
