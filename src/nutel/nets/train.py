"""Train a network and ask it for directions.

* :func:`fit`: show the network events with known directions, so that it learns;
* :func:`predict_direction`: the direction that the network finds for every event, as an arrow;
* :func:`predict_angle`: the same as an angle, for the flat telescopes of the toy;
* :class:`History`: how the training went.

The computer's graphics card (GPU) is used if there is one. The network is back where it was afterwards, and all
answers are ordinary NumPy arrays.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from nutel.toy import resolve_device

from .data import PulseSet

__all__ = ["History", "fit", "predict_angle", "predict_direction"]

#: Part of the training during which the learning rate rises from zero.
WARM_UP = 0.05

#: Events per batch where nothing is learned.
_ANSWER_BATCH = 1024


@dataclass
class History:
    """How a training went.

    Attributes
    ----------
    train
        Loss after every epoch on the events that the network learns from (their mean while it learned).
    seconds
        Duration of the training [s].
    snapshots
        The network on its way, as pairs (number of batches, weights), for animations: empty without ``every``.
        ``network.load_state_dict(weights)`` brings it back.
    """

    train: list[float] = field(default_factory=list)
    seconds: float = 0.0
    snapshots: list[tuple[int, dict[str, torch.Tensor]]] = field(default_factory=list, repr=False)


def fit(
    network: nn.Module,
    pulses: PulseSet,
    *,
    epochs: int,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    every: int | None = None,
) -> History:
    """Train a network on events with known directions. The network itself changes.

    The network sees a batch of events and answers. The loss measures how wrong it is: the squared distance between
    its answer and the tip of an arrow of length 1 in the true direction, averaged over the events. Then all weights
    move a small step in the direction that makes the loss smaller, and the next batch follows. One round through all
    events is an epoch, and a line is printed after each.

    A new network starts from random weights. A network that has learned already, for example from
    :func:`~nutel.nets.pretrained`, continues from what it knows: the call is the same.

    Parameters
    ----------
    network
        The network, e.g. ``Transformer()``.
    pulses
        The events to learn from (:func:`~nutel.nets.pulse_set`).
    epochs
        Number of rounds through all events.
    batch_size
        Events per step. Small batches mean many steps per epoch: good for a few thousand events.
    lr
        Learning rate, the size of the steps. It rises at the beginning and falls to zero until the end.
    seed
        Seed of the order of the events. Call ``torch.manual_seed`` before you make a network to fix its first weights
        too: on a CPU the training then gives the same result every time.
    every
        Store a snapshot of the network before the training, after every so many batches and at the end.

    Returns
    -------
    History
        The losses, the duration and the snapshots.

    Examples
    --------
    >>> network = Transformer()  # doctest: +SKIP
    >>> history = fit(network, pulse_set(data), epochs=10)  # doctest: +SKIP
    >>> plt.plot(history.train)  # doctest: +SKIP
    """
    if len(pulses) == 0:
        raise ValueError("there are no events to learn from")
    for name, number in (("epochs", epochs), ("batch_size", batch_size), ("every", every)):
        if number is not None and number < 1:
            raise ValueError(f"{name} must be at least 1, got {number}")
    generator = torch.Generator().manual_seed(seed)
    n_steps = epochs * math.ceil(len(pulses) / batch_size)
    history = History()
    start = time.perf_counter()
    step = 0
    with _on_gpu_if_there_is_one(network) as device:
        pulses = pulses.to(device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=1e-2)
        if every is not None:
            history.snapshots.append((step, _weights(network)))
        for epoch in range(epochs):
            network.train()
            total = 0.0
            for index in _batches(pulses.length.cpu(), batch_size, generator):
                optimizer.param_groups[0]["lr"] = lr * _rate((step + 0.5) / n_steps)
                x, mask = pulses.batch(index)
                loss = _loss(network(x, mask), pulses[index].direction)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), 1.0)  # an odd batch cannot throw the network far away
                optimizer.step()
                step += 1
                total += float(loss.detach()) * len(index)
                if every is not None and (step % every == 0 or step == n_steps):
                    history.snapshots.append((step, _weights(network)))
            history.train.append(total / len(pulses))
            history.seconds = time.perf_counter() - start
            print(f"epoch {epoch + 1}/{epochs}: loss {history.train[-1]:.4f}, {history.seconds:.0f} s", flush=True)
    network.eval()
    return history


def predict_angle(network: nn.Module, pulses: PulseSet) -> np.ndarray:
    """Direction angle [rad] that the network finds for every event, between -pi and pi.

    The network answers with a point near the circle. The angle is the direction of this point. In space one angle is
    not enough: use :func:`predict_direction` there.
    """
    if pulses.dimensions != 2:
        raise ValueError("one angle is not enough for a direction in space: use predict_direction")
    with _on_gpu_if_there_is_one(network) as device:
        answers = _answers(network, pulses.to(device)).cpu().numpy().astype(np.float64)
    return np.arctan2(answers[:, 1], answers[:, 0])


def predict_direction(network: nn.Module, pulses: PulseSet) -> np.ndarray:
    """Direction that the network finds for every event: an arrow of length 1, ``[n_events, dimensions]``."""
    with _on_gpu_if_there_is_one(network) as device:
        answers = _answers(network, pulses.to(device)).cpu().numpy().astype(np.float64)
    return answers / np.linalg.norm(answers, axis=1, keepdims=True)


# ----------------------------------------------------------------------------------------------------------------------
# Helpers


def _loss(answer: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Mean squared distance between the answers and the arrows of length 1 in the true directions."""
    return ((answer - direction) ** 2).sum(1).mean()


def _rate(done: float) -> float:
    """Learning rate after the fraction ``done`` of the training, relative to its largest value: up, then a cosine."""
    return min(done / WARM_UP, 0.5 * (1 + math.cos(math.pi * done)))


def _batches(length: torch.Tensor, batch_size: int, generator: torch.Generator) -> Iterator[torch.Tensor]:
    """All events once, in random batches of events with a similar number of pulses, which keeps the tables small."""
    batches: list[torch.Tensor] = []
    for part in torch.randperm(len(length), generator=generator).split(50 * batch_size):
        batches += part[length[part].argsort(stable=True)].split(batch_size)
    for k in torch.randperm(len(batches), generator=generator).tolist():
        yield batches[k]


@torch.no_grad()
def _answers(network: nn.Module, pulses: PulseSet) -> torch.Tensor:
    """Answers ``[n, dimensions]`` for all events, in their order."""
    network.eval()
    answers = torch.empty(len(pulses), pulses.dimensions, device=pulses.tokens.device)
    for index in pulses.length.cpu().argsort(stable=True).split(_ANSWER_BATCH):
        answers[index] = network(*pulses.batch(index))
    return answers


def _weights(network: nn.Module) -> dict[str, torch.Tensor]:
    """Copy of the weights on the CPU."""
    return {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}


@contextmanager
def _on_gpu_if_there_is_one(network: nn.Module) -> Iterator[torch.device]:
    """Move the network to the best device and back at the end."""
    home = next(network.parameters()).device
    device = resolve_device("auto")
    network.to(device)
    try:
        yield device
    finally:
        network.to(home)
