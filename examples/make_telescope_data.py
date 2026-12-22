"""Make the tracks of stage C: many telescopes that no network has seen, and one new telescope to learn.

All events are through-going muons in water with all effects on, kept if at least 5 of their pulses hold light, as in
``make_network_data.py``. Run it from anywhere::

    python examples/make_telescope_data.py              # files that exist are kept
    python examples/make_telescope_data.py --overwrite  # make every file again

It writes to ``data/``:

* ``telescopes_test.h5``: 32 telescopes of the default family, 300 events in each;
* ``new_telescope_train.h5`` and ``new_telescope_test.h5``: 2000 events each in one large and sparse telescope.

The telescopes have other seeds than those on which the ready networks were trained.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from nutel.toy import Detector, SimData, generate, light_pulses, preset, sample_detectors, save

DATA = Path(__file__).resolve().parents[1] / "data"

#: Smallest number of pulses with light.
MIN_LIGHT = 5

#: Name of every file: family of the telescopes, their number, their seed, events in each, seed of the events.
FILES = {
    "telescopes_test": ("default", 32, 303, 300, 311),
    "new_telescope_train": ("tridentlike", 1, 304, 2000, 312),
    "new_telescope_test": ("tridentlike", 1, 304, 2000, 313),
}


def make_tracks(telescopes: list[Detector], events_each: int, seed: int, device: str = "auto") -> SimData:
    """Simulate tracks and return the same number of events with enough light for every telescope."""
    config = preset("full", medium="water", event_type="track")
    data = generate(
        config=config,
        detectors=telescopes,
        events_per_geometry=2 * events_each,
        seed=seed,
        level="pulses",
        device=device,
        progress=True,
    )
    bright = light_pulses(data) >= MIN_LIGHT
    chosen = []
    for k in range(len(telescopes)):
        own = np.flatnonzero(bright & (data.truth.geometry_index == k))
        if len(own) < events_each:
            raise RuntimeError(f"telescope {k}: only {len(own)} events have {MIN_LIGHT} pulses with light")
        chosen.append(own[:events_each])
    return data.select(np.concatenate(chosen))


def main() -> None:
    """Make the files that are missing."""
    parser = argparse.ArgumentParser(description="Make the tracks of stage C.")
    parser.add_argument("--overwrite", action="store_true", help="make every file again, also those that exist")
    parser.add_argument("--out", type=Path, default=DATA, help="output directory (default: data/ of the repository)")
    parser.add_argument("--device", default="auto", help="'auto' (GPU if available), 'cpu' or 'cuda' (default: auto)")
    args = parser.parse_args()
    for name, (family, n_telescopes, geometry_seed, events_each, seed) in FILES.items():
        path = args.out / f"{name}.h5"
        if path.exists() and not args.overwrite:
            print(f"exists, kept: {path}")
            continue
        start = time.perf_counter()
        telescopes = sample_detectors(n_telescopes, family, seed=geometry_seed)
        data = make_tracks(telescopes, events_each, seed, args.device)
        save(data, path)
        size, seconds = path.stat().st_size / 1e6, time.perf_counter() - start
        print(f"{path}: {len(data)} events, {size:.0f} MB, {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
