"""Get the data of stage D: two small pieces of the benchmark NuBench, 25 000 events each.

The events come from the telescope Flower L of the benchmark (arXiv:2511.13111). Its archive has 68.9 GB; this script
fetches 187 MB of it and adds up the pulses of every module. Run it from anywhere::

    python examples/make_nubench_data.py              # files that exist are kept
    python examples/make_nubench_data.py --overwrite  # make both files again

It writes to ``data/``:

* ``nubench_train.h5``: a training piece, to learn from;
* ``nubench_test.h5``: a test piece, never to learn from.

The fetched pieces stay in ``data/nubench/`` and can be deleted afterwards.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nutel.nubench import TEST, TRAINING, fetch, read_events, save

DATA = Path(__file__).resolve().parents[1] / "data"

#: Seed of the last step of the simulation, which a training piece still needs, and of the order of the events.
SEED = 1


def main() -> None:
    """Make the files that are missing."""
    parser = argparse.ArgumentParser(description="Get the data of stage D.")
    parser.add_argument("--overwrite", action="store_true", help="make both files again, also if they exist")
    parser.add_argument("--out", type=Path, default=DATA, help="output directory (default: data/ of the repository)")
    args = parser.parse_args()
    for name, pieces, smear in (
        ("nubench_train", TRAINING, np.random.default_rng(SEED)),
        ("nubench_test", TEST, None),
    ):
        path = args.out / f"{name}.h5"
        if path.exists() and not args.overwrite:
            print(f"exists, kept: {path}")
            continue
        pulses, truth = fetch(pieces, args.out / "nubench")
        events = read_events(pulses, truth, smear)
        events = events.select(np.random.default_rng(SEED).permutation(len(events)))  # they come sorted by their kind
        save(events, path)
        print(f"{path}: {len(events)} events, {path.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
