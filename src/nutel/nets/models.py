"""A network that reads the pulses of an event and answers with its direction.

It takes a table ``x`` ``[events, pulses, 4]`` with its ``mask`` ``[events, pulses]``, as
:meth:`PulseSet.batch <nutel.nets.PulseSet.batch>` makes them, and answers with two numbers per event: the point
(cos, sin) of the direction on a circle. Why not with the angle itself? Because +179 and -179 degrees are almost the
same direction but very different numbers, while their points on the circle are close to each other.

For a telescope in three dimensions, ``Transformer(dimensions=3)`` takes one number more per pulse and answers with
three: the tip of an arrow. Everything else is the same.

The answer depends neither on the order of the pulses nor on the zeros that fill up the table.

* :class:`Transformer`: lets every pulse look at all others (attention) before it sums up;
* :func:`pulse_attention`: how much a transformer looks at every pulse of an event.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import PulseData, pulse_set

__all__ = ["Transformer", "attention_weights", "mean_pool", "mlp", "pulse_attention"]


def mlp(*widths: int) -> nn.Sequential:
    """Plain network, the building block of the transformer: linear layers with a bend (GELU) between them.

    ``mlp(4, 64, 2)`` turns 4 numbers into 64 and these into 2.
    """
    layers: list[nn.Module] = []
    for inputs, outputs in pairwise(widths):
        layers += [nn.Linear(inputs, outputs), nn.GELU()]
    return nn.Sequential(*layers[:-1])  # no bend after the last layer


def mean_pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``h`` ``[events, pulses, width]`` over the real pulses of every event (0 for an event without pulses)."""
    return (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)


def attention_weights(query: torch.Tensor, key: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """How much every pulse looks at every other pulse.

    Every pulse has a question (``query``) and a label (``key``), both a list of numbers. The better the question of
    pulse ``i`` fits the label of pulse ``j`` (their product is large), the more ``i`` looks at ``j``. The softmax
    turns the products into positive weights that sum to 1.

    Parameters
    ----------
    query, key
        Shape ``[..., pulses, width]``.
    mask
        True for the pulses that may be looked at, broadcast against ``[..., pulses, pulses]``.

    Returns
    -------
    torch.Tensor
        Weights ``[..., pulses, pulses]``: row ``i`` tells how pulse ``i`` spreads its attention.
    """
    score = query @ key.transpose(-1, -2) / math.sqrt(query.shape[-1])
    return score.masked_fill(~mask, -torch.inf).softmax(dim=-1)


class _Block(nn.Module):
    """One layer of a transformer: attention between the pulses, then a small network for every pulse."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm_attention = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width)
        self.mix_heads = nn.Linear(width, width)
        self.norm_pulse = nn.LayerNorm(width)
        self.pulse_net = mlp(width, 4 * width, width)

    def split(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query, key and value of every pulse and head, each ``[events, heads, pulses, width / heads]``."""
        events, pulses, width = h.shape
        parts = self.query_key_value(self.norm_attention(h)).view(events, pulses, 3, self.heads, width // self.heads)
        query, key, value = parts.permute(2, 0, 3, 1, 4)
        return query, key, value

    def forward(self, h: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        query, key, value = self.split(h)
        # The same as attention_weights(query, key, visible) @ value, but faster.
        seen = F.scaled_dot_product_attention(query, key, value, attn_mask=visible)
        h = h + self.mix_heads(seen.transpose(1, 2).flatten(2))
        return h + self.pulse_net(self.norm_pulse(h))


class Transformer(nn.Module):
    """A network in which the pulses look at each other.

    First every pulse is described by ``width`` numbers. Then, ``layers`` times, every pulse looks at all pulses of
    its event, collects what it finds useful and updates its description. It does so ``heads`` times side by side, so
    that it can look for different things at once. The mean of the descriptions gives the direction.
    """

    def __init__(self, width: int = 64, layers: int = 3, heads: int = 4, dimensions: int = 2) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"width must be a multiple of heads, got {width} and {heads}")
        self.arguments = {"width": width, "layers": layers, "heads": heads, "dimensions": dimensions}
        self.embed = mlp(dimensions + 2, width, width)  # position, time and charge of a pulse
        self.blocks = nn.ModuleList(_Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = mlp(width, width, dimensions)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Direction of every event, shape ``[events, dimensions]``: (cos, sin) in the plane."""
        h, visible = self.embed(x), _visible(mask)
        for block in self.blocks:
            h = block(h, visible)
        return self.head(mean_pool(self.norm(h), mask))

    @torch.no_grad()
    def attention(self, x: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
        """Attention weights of every layer, each ``[events, heads, pulses, pulses]``.

        ``attention(x, mask)[layer][event, head, i, j]`` tells how much pulse ``i`` looks at pulse ``j``. The rows of
        real pulses sum to 1, the filled-up places have 0. :func:`pulse_attention` sums this up for a picture.
        """
        h, visible = self.embed(x), _visible(mask)
        weights = []
        for block in self.blocks:
            assert isinstance(block, _Block)
            query, key, _ = block.split(h)
            weights.append(attention_weights(query, key, visible) * mask[:, None, :, None])
            h = block(h, visible)
        return weights


def _visible(mask: torch.Tensor) -> torch.Tensor:
    """Pulses that can be looked at, ``[events, 1, 1, pulses]``.

    In an event without pulses that would be none, and the weights 0 / 0. Its empty places are opened instead: they do
    no harm, because the mean over no pulses is 0 anyway.
    """
    return (mask | ~mask.any(1, keepdim=True))[:, None, None, :]


def pulse_attention(network: Transformer, data: PulseData, i: int) -> np.ndarray:
    """How much the network looks at every pulse of event ``i``, compared with an equal share for all.

    A pulse with 1 gets as much attention as the average pulse, a pulse with 2 twice as much, a pulse with 0 none. It
    is the attention in the last layer, just before the network answers: the mean over its heads and over all pulses
    that look. Draw it with::

        event_display(ax, data, i, brightness=pulse_attention(network, data, i))

    Returns
    -------
    numpy.ndarray
        One number per pulse of the event, in the order of ``data.pulses``. Pulses of a very long event that the
        network does not get (see :func:`~nutel.nets.pulse_set`) have 0.
    """
    x, mask = pulse_set(data.select([i])).batch()
    device = next(network.parameters()).device
    last = network.attention(x.to(device), mask.to(device))[-1]
    received = last.mean(dim=(0, 1, 2)) * x.shape[1]  # mean over event, head and looking pulse
    share = np.zeros(data.pulses.offset[i + 1] - data.pulses.offset[i])
    share[: len(received)] = received.cpu().numpy()
    return share
