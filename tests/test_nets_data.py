"""Pulses as padded tables and tokens."""

import numpy as np
import pytest
import torch

from nutel.nets import pad, pulse_set


def test_pad_fills_short_events_with_zeros_and_marks_them():
    values = np.arange(1, 13, dtype=np.float32).reshape(6, 2)
    table, mask = pad(values, [0, 1, 1, 6], max_length=4)
    # event 0: the first row; event 1: empty; event 2: the first four of its five rows
    assert table.tolist() == [
        [[1, 2], [0, 0], [0, 0], [0, 0]],
        [[0, 0], [0, 0], [0, 0], [0, 0]],
        [[3, 4], [5, 6], [7, 8], [9, 10]],
    ]
    assert mask.tolist() == [[True, False, False, False], [False] * 4, [True] * 4]


def test_tokens_have_the_documented_units(full_small):
    pulses = pulse_set(full_small)
    i = 7
    x, mask = pulses.batch([i])
    own = full_small.pulses.of_event(i)
    assert mask.all()
    # The units of the table in nutel.nets.data, with the speed of light 0.299792458 m/ns written out.
    expected = np.stack([own.x / 100, own.z / 100, 0.299792458 * (own.t - 1500) / 100, np.log(1 + own.charge)], axis=1)
    np.testing.assert_allclose(x[0], expected, atol=1e-5)
    angle = full_small.truth.angle
    np.testing.assert_allclose(pulses.direction, np.stack([np.cos(angle), np.sin(angle)], axis=1), atol=1e-6)
    assert pulses.dimensions == 2


def test_events_are_selected_like_the_rows_of_an_array(full_small):
    pulses = pulse_set(full_small)
    index = np.array([5, 2, 9])
    several = np.isin(np.arange(len(pulses)), index)
    for events, numbers in ((slice(3, 6), [3, 4, 5]), (index, index), (several, [2, 5, 9])):
        part = pulses[events]
        assert len(part) == 3
        np.testing.assert_array_equal(part.direction, pulses.direction[numbers])
        x, mask = part.batch()
        for k, i in enumerate(numbers):
            np.testing.assert_array_equal(x[k][mask[k]], pulses.batch([i])[0][0])
    with pytest.raises(TypeError, match=r"pulses\[3:4\]"):
        pulses[3]


def test_long_events_keep_their_earliest_pulses(full_small):
    x_all, mask_all = pulse_set(full_small).batch()
    x, mask = pulse_set(full_small, max_pulses=10).batch()
    assert x.shape[1] == 10
    torch.testing.assert_close(x, x_all[:, :10])
    torch.testing.assert_close(mask, mask_all[:, :10])
