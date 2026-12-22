"""Training: the network learns, goes on learning after loading, and the same seeds give the same result."""

import copy

import numpy as np
import pytest
import torch

from nutel.nets import Transformer, fit, load_model, predict_angle, pulse_set, save_model
from nutel.toy import causal_cleaning, generate, light_pulses, linefit_events, median_error, preset


def tracks(n_events: int, seed: int, name: str = "full"):
    """Tracks with at least 5 pulses with light."""
    data = generate(n_events, config=preset(name, event_type="track"), seed=seed, level="pulses", device="cpu")
    return data.select(light_pulses(data) >= 5)


def linefit_error(data, *, clean: bool) -> float:
    p = data.pulses
    weight = p.charge * (causal_cleaning(p) if clean else 1)
    return median_error(linefit_events(p.offset, p.x, p.z, p.t, weight).angle, data.truth.angle)


def test_a_short_training_beats_linefit():
    training, test = tracks(700, seed=21), tracks(300, seed=22)
    torch.manual_seed(0)
    network = Transformer(width=32, layers=2)
    fit(network, pulse_set(training), epochs=20)
    # LineFit on all pulses, noise included, is about 55 degrees off; a random guess 90.
    assert median_error(predict_angle(network, pulse_set(test)), test.truth.angle) < 0.5 * linefit_error(
        test, clean=False
    )


@pytest.mark.slow
def test_the_transformer_beats_linefit_on_cleaned_pulses():
    training, test = tracks(3300, seed=23), tracks(1100, seed=24)
    torch.manual_seed(0)
    network = Transformer()
    fit(network, pulse_set(training), epochs=40)
    assert median_error(predict_angle(network, pulse_set(test)), test.truth.angle) < 0.8 * linefit_error(
        test, clean=True
    )


def test_a_loaded_network_continues_from_what_it_knows(tmp_path):
    simulated = tracks(700, seed=25, name="straight")
    data, truth = pulse_set(simulated), simulated.truth.angle[440:]
    many, few, test = data[:400], data[400:440], data[440:]
    torch.manual_seed(0)
    first = Transformer(width=32, layers=1)
    fit(first, many, epochs=15)
    path = save_model(first, tmp_path / "first.pt")
    error = {}
    for name, network in {"loaded": load_model(path), "new": Transformer(width=32, layers=1)}.items():
        fit(network, few, epochs=5)
        error[name] = median_error(predict_angle(network, test), truth)
    assert error["loaded"] < 0.5 * error["new"]


def test_the_same_seeds_give_the_same_network(full_small):
    if torch.cuda.is_available():
        pytest.skip("only the CPU promises identical results")
    pulses = pulse_set(full_small, max_pulses=40)[:100]
    losses, angles = [], []
    for seed in (0, 0, 1):
        torch.manual_seed(0)
        network = Transformer(width=16, layers=1)
        losses.append(fit(network, pulses, epochs=2, seed=seed).train)
        angles.append(predict_angle(network, pulses))
    assert losses[0] == losses[1]
    np.testing.assert_array_equal(angles[0], angles[1])
    assert not np.array_equal(angles[0], angles[2])


def test_the_history_holds_losses_and_snapshots(full_small):
    pulses = pulse_set(full_small, max_pulses=40)
    torch.manual_seed(0)
    network = Transformer(width=16, layers=1)
    start = copy.deepcopy(network)
    history = fit(network, pulses[:100], epochs=3, batch_size=10, every=7)
    assert len(history.train) == 3
    assert [step for step, _ in history.snapshots] == [0, 7, 14, 21, 28, 30]  # 3 epochs of 10 batches
    for (_, weights), other in ((history.snapshots[0], start), (history.snapshots[-1], network)):
        for name, value in other.state_dict().items():
            assert torch.equal(weights[name], value)


def test_the_loss_is_the_squared_distance_to_the_point_of_the_true_angle(full_small):
    pulses = pulse_set(full_small, max_pulses=40)[:100]
    torch.manual_seed(0)
    network = Transformer(width=16, layers=1)
    with torch.no_grad():
        answer = network(*pulses.batch()).double().numpy()
    angle = full_small.truth.angle[:100].astype(np.float64)
    distance2 = (answer[:, 0] - np.cos(angle)) ** 2 + (answer[:, 1] - np.sin(angle)) ** 2
    history = fit(network, pulses, epochs=1, batch_size=10, lr=1e-12)  # steps too small to change the network
    assert history.train[0] == pytest.approx(distance2.mean(), rel=1e-4)


def test_answers_come_in_the_order_of_the_events(full_small):
    pulses = pulse_set(full_small)[:50]
    torch.manual_seed(0)
    network = Transformer(width=16, layers=1)
    single = np.concatenate([predict_angle(network, pulses[i : i + 1]) for i in range(50)])
    np.testing.assert_allclose(predict_angle(network, pulses), single, atol=1e-3)


def test_input_checks(full_small):
    pulses = pulse_set(full_small)
    with pytest.raises(ValueError, match="no events"):
        fit(Transformer(width=8), pulses[:0], epochs=1)
    with pytest.raises(ValueError, match="epochs"):
        fit(Transformer(width=8), pulses, epochs=0)
