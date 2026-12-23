"""NuBench: a telescope in three dimensions, and the same test for everybody.

NuBench (`arXiv:2511.13111 <https://arxiv.org/abs/2511.13111>`_) is an open benchmark: simulated neutrinos in seven
telescopes, and the results of four networks to compare with. This subpackage reads two small pieces of one of them,
Flower L, which ``examples/make_nubench_data.py`` fetches::

    from nutel.nets import Transformer, fit, predict_direction, pulse_set
    from nutel.nubench import load, median_error

    training = load("data/nubench_train.h5")
    test = load("data/nubench_test.h5")

    network = Transformer(dimensions=3)
    fit(network, pulse_set(training)[:20_000], epochs=5)
    direction = predict_direction(network, pulse_set(test))
    print(median_error(direction, test.truth.direction), "degrees")

* data: :class:`Events` with its tables :class:`Truth` and :class:`Pulses`, :func:`load`, :func:`save`;
* from the archive of the benchmark: :func:`fetch`, :func:`read_events`;
* directions: :func:`linefit` (the simple method), :func:`opening_angle`, :func:`median_error`, and :data:`PAPER`, the
  results of the networks of the paper;
* pictures: :func:`show_event`.
"""

from .archive import TEST, TRAINING, Piece, fetch, read_events
from .data import Events, Pulses, Truth, load, save
from .direction import PAPER, linefit, median_error, opening_angle
from .show import show_event

__all__ = [
    "PAPER",
    "TEST",
    "TRAINING",
    "Events",
    "Piece",
    "Pulses",
    "Truth",
    "fetch",
    "linefit",
    "load",
    "median_error",
    "opening_angle",
    "read_events",
    "save",
    "show_event",
]
