"""Make the tracks on which the networks of stage B learn and are tested.

Through-going muons in the default telescope in water with all effects on (the preset ``full``), kept if at least 5
of their pulses hold light. Every file has its own fixed seed, so no event is in two files. Run it from anywhere::

    python examples/make_network_data.py              # files that exist are kept
    python examples/make_network_data.py --overwrite  # make every file again
    python examples/make_network_data.py --only test  # only the files whose name contains "test"

It writes ``data/tracks_train.h5`` (20 000 events) and ``data/tracks_test.h5`` (5000), 11 MB in about 3 minutes on 8
cores. More training events: ``--training-events 100000`` (43 MB).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from nutel.toy import SimData, generate, light_pulses, preset, save

DATA = Path(__file__).resolve().parents[1] / "data"

#: Number of events and seed of every file.
FILES = {"tracks_train": (20_000, 101), "tracks_test": (5_000, 103)}

#: Smallest number of pulses with light.
MIN_LIGHT = 5


def make_tracks(n_events: int, seed: int, device: str = "auto") -> SimData:
    """Simulate tracks and return the first ``n_events`` with enough light."""
    config = preset("full", medium="water", event_type="track")
    simulated = round(1.12 * n_events) + 20  # 91 % of the tracks have enough light
    data = generate(simulated, config=config, seed=seed, level="pulses", device=device, progress=True)
    bright = (light_pulses(data) >= MIN_LIGHT).nonzero()[0]
    if len(bright) < n_events:
        raise RuntimeError(f"only {len(bright)} of {simulated} events have {MIN_LIGHT} pulses with light")
    return data.select(bright[:n_events])


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Make the training and test tracks of stage B.")
    parser.add_argument("--overwrite", action="store_true", help="make every file again, also those that exist")
    parser.add_argument("--only", metavar="TEXT", default="", help="only the files whose name contains TEXT")
    parser.add_argument("--training-events", type=int, metavar="N", help="number of training events (default: 20000)")
    parser.add_argument("--out", type=Path, default=DATA, help="output directory (default: data/ of the repository)")
    parser.add_argument("--device", default="auto", help="'auto' (GPU if available), 'cpu' or 'cuda' (default: auto)")
    return parser.parse_args()


def main() -> None:
    """Make the files that are missing."""
    args = parse_args()
    for name, (n_events, seed) in FILES.items():
        path = args.out / f"{name}.h5"
        if name == "tracks_train" and args.training_events is not None:
            n_events = args.training_events
        if args.only not in name:
            continue
        if path.exists() and not args.overwrite:
            print(f"exists, kept: {path}")
            continue
        start = time.perf_counter()
        save(make_tracks(n_events, seed, args.device), path)
        size = path.stat().st_size / 1e6
        print(f"{path}: {n_events} events, {size:.0f} MB, {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
