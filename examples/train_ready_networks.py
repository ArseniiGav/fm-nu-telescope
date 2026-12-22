"""Train the ready networks of the package, which ``nutel.nets.pretrained`` loads.

You do not need this script to use them. It documents how they were made::

    python examples/train_ready_networks.py                      # all networks
    python examples/train_ready_networks.py --only one-telescope

* ``one-telescope``: a transformer that has seen 100 000 tracks in the default telescope;
* ``64-telescopes``: the same network, trained on 100 000 tracks in 64 different telescopes of the default family.

With a GPU it takes a few minutes, without one about half an hour for each network.
"""

from __future__ import annotations

import argparse
import time

import torch

from nutel.nets import Transformer, fit, pulse_set, save_model
from nutel.nets.files import WEIGHTS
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


#: How to make the tracks of every network, and the seed (other seeds than those of the data of the tasks).
NETWORKS = {"one-telescope": (one_telescope, 201), "64-telescopes": (many_telescopes, 202)}


def main() -> None:
    """Make the tracks, train and save."""
    parser = argparse.ArgumentParser(description="Train the ready networks of the package.")
    parser.add_argument("--only", choices=list(NETWORKS), help="train only this network")
    args = parser.parse_args()
    for name, (make, seed) in NETWORKS.items():
        if args.only not in (None, name):
            continue
        start = time.perf_counter()
        data = make(seed)
        bright = (light_pulses(data) >= MIN_LIGHT).nonzero()[0]
        chosen = torch.randperm(len(bright), generator=torch.Generator().manual_seed(seed))[:N_EVENTS]
        print(f"{name}: {len(chosen)} of {len(data)} tracks, {time.perf_counter() - start:.0f} s", flush=True)
        torch.manual_seed(1)
        network = Transformer()
        fit(network, pulse_set(data)[bright[chosen.sort().values.numpy()]], epochs=EPOCHS, batch_size=256, seed=1)
        print("wrote", save_model(network, WEIGHTS / f"{name}.pt"), flush=True)


if __name__ == "__main__":
    main()
