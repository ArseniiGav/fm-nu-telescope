"""The network: padding and order of the pulses, attention, events without pulses."""

import pytest
import torch
import torch.nn.functional as F

from nutel.nets import Transformer, pulse_attention, pulse_set
from nutel.nets.models import attention_weights

#: Largest change that the order of a sum of about 100 numbers near 1 makes in single precision, with some margin.
ROUNDING = {"atol": 2e-5, "rtol": 1e-4}


@pytest.fixture
def network():
    torch.manual_seed(0)
    return Transformer(width=16).eval()


@pytest.fixture
def events(full_small):
    pulses = pulse_set(full_small, max_pulses=100)
    return pulses[pulses.length >= 1][:20]


def test_the_answer_does_not_depend_on_the_padding(network, events):
    x, mask = events.batch()
    longer = F.pad(x, (0, 0, 0, 30), value=7.0)  # whatever stands in the filled-up places
    torch.testing.assert_close(network(longer, F.pad(mask, (0, 30))), network(x, mask), **ROUNDING)
    alone = torch.cat([network(*events.batch([i])) for i in range(len(events))])
    torch.testing.assert_close(alone, network(x, mask), **ROUNDING)


def test_the_answer_does_not_depend_on_the_order_of_the_pulses(network, events):
    x, mask = events.batch()
    order = torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(network(x[:, order], mask[:, order]), network(x, mask), **ROUNDING)


def test_the_answer_depends_on_every_token(network, events):
    x, mask = events.batch()
    answer = network(x, mask)
    for column in range(4):
        moved = x.clone()
        moved[..., column] += 0.5
        assert (network(moved, mask) - answer).abs().max() > 1e-4


def test_an_event_without_pulses_gives_numbers(network, events):
    x, mask = events.batch()
    mask[0] = False
    answer = network(x, mask)
    assert torch.isfinite(answer).all()
    answer.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in network.parameters() if p.grad is not None)


def test_attention_agrees_with_torch():
    generator = torch.Generator().manual_seed(0)
    query, key, value = torch.randn(3, 2, 4, 6, 8, generator=generator)  # 2 events, 4 heads, 6 pulses, width 8
    mask = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])[:, None, None, :]
    weights = attention_weights(query, key, mask)
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 4, 6))
    assert (weights[1, :, :, 4:] == 0).all()
    torch.testing.assert_close(weights @ value, F.scaled_dot_product_attention(query, key, value, attn_mask=mask))


def test_the_transformer_returns_the_attention_that_it_uses(events):
    torch.manual_seed(0)
    network = Transformer(width=16, layers=2, heads=2).eval()
    x, mask = events.batch()
    first, second = network.attention(x, mask)
    n = x.shape[1]
    assert first.shape == second.shape == (len(events), 2, n, n)
    torch.testing.assert_close(second.sum(-1), mask[:, None].expand(-1, 2, -1).float())
    # The first layer by hand: weights times values, mixed and added, must give what the block gives.
    block, h = network.blocks[0], network.embed(x)
    seen = (first @ block.split(h)[2]).transpose(1, 2).flatten(2)
    by_hand = h + block.mix_heads(seen)
    by_hand = by_hand + block.pulse_net(block.norm_pulse(by_hand))
    torch.testing.assert_close(by_hand[mask], block(h, mask[:, None, None, :])[mask], **ROUNDING)


def test_pulse_attention_is_measured_in_equal_shares(full_small):
    torch.manual_seed(0)
    network = Transformer(width=16, layers=2, heads=2).eval()
    counts = full_small.pulses.counts()
    for i in (3, int(counts.argmax())):
        share = pulse_attention(network, full_small, i)
        assert share.shape == (counts[i],)
        # Every pulse spreads a total of 1, so n pulses spread n over n pulses: the mean share is 1. Only the first
        # 256 pulses of a long event reach the network.
        assert share[:256].mean() == pytest.approx(1, abs=1e-5)
        assert (share[256:] == 0).all()
    # A network whose questions are all zero looks at every pulse alike.
    for block in network.blocks:
        torch.nn.init.zeros_(block.query_key_value.weight)
        torch.nn.init.zeros_(block.query_key_value.bias)
    assert pulse_attention(network, full_small, 3) == pytest.approx(1, abs=1e-5)


def test_wrong_sizes_are_refused():
    with pytest.raises(ValueError, match="multiple of heads"):
        Transformer(width=10, heads=4)
