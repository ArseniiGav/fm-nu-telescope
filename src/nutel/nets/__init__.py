"""Neural networks that find a direction from the light in a telescope.

Train a network, then see how well it does on events that it has never seen::

    from nutel.nets import Transformer, fit, predict_angle, pulse_set
    from nutel.toy import load, median_error

    training = load("data/tracks_train.h5")
    test = load("data/tracks_test.h5")

    network = Transformer()
    fit(network, pulse_set(training)[:10_000], epochs=10)
    angle = predict_angle(network, pulse_set(test))
    print(median_error(angle, test.truth.angle), "degrees")

* data: :func:`pulse_set` (the pulses of a data set, ready for a network), :func:`pad` (events of different length in
  one table), :class:`PulseSet`;
* the network: :class:`Transformer`, :func:`pulse_attention` (where a transformer looks);
* training: :func:`fit`, :func:`predict_angle`, :func:`predict_direction`, :class:`History`;
* files: :func:`save_model`, :func:`load_model`, :func:`pretrained` (ready networks).
"""

from .data import PulseSet, pad, pulse_set
from .files import load_model, pretrained, save_model
from .models import Transformer, pulse_attention
from .train import History, fit, predict_angle, predict_direction

__all__ = [
    "History",
    "PulseSet",
    "Transformer",
    "fit",
    "load_model",
    "pad",
    "predict_angle",
    "predict_direction",
    "pretrained",
    "pulse_attention",
    "pulse_set",
    "save_model",
]
