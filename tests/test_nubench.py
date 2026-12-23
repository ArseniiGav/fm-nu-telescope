import importlib.util
import io
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nutel import nubench
from nutel.nets import Transformer, fit, predict_angle, predict_direction, pulse_attention, pulse_set
from nutel.nubench import Events, Piece, Pulses, Truth
from nutel.nubench import archive as archive_module

UP = [0.0, 0.0, 1.0]


def tables(zenith=(0.0, 0.0), azimuth=(0.0, 0.0)):
    """Columns of the benchmark for two events, 7 and 3, in a telescope with two strings of three modules.

    Event 7 has two pulses in one module, at 100 and 90 ns, and one pulse in another. Event 3 has a single pulse.
    """
    a, b, c = (-50.0, 0.0, -3200.0), (50.0, 0.0, -3190.0), (50.0, 0.0, -3180.0)
    x, y, z = np.array([a, b, a, c]).T
    pulses = {
        "event_no": np.array([7, 7, 7, 3]),
        "sensor_pos_x": x,
        "sensor_pos_y": y,
        "sensor_pos_z": z,
        "t": np.array([100.0, 95.0, 90.0, 50.0]),
        "charge": np.array([1.0, 4.0, 2.0, 1.0]),
    }
    truth = {
        "event_no": np.array([7, 3]),
        "initial_state_zenith": np.array(zenith),
        "initial_state_azimuth": np.array(azimuth),
        "initial_state_energy": np.array([700.0, 300.0]),
        "initial_state_x": np.array([0.0, 10.0]),
        "initial_state_y": np.array([0.0, 20.0]),
        "initial_state_z": np.array([-3190.0, -3100.0]),
        "interaction": np.array([1, 2]),
    }
    return pulses, truth


def moving_light(n, seed, rows=14):
    """Events in which the light moves along the direction with 0.2 m/ns, with a scatter of 20 m."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    way = rng.uniform(-300, 300, (n, rows))
    way.sort(axis=1)
    place = way[..., None] * direction[:, None] + rng.normal(0, 20, (n, rows, 3))
    x, y, z = place.reshape(-1, 3).T.astype(np.float32)
    t = (1500 + way / 0.2).ravel().astype(np.float32)
    pulses = Pulses(np.arange(n + 1) * rows, x, y, z, t, rng.uniform(1, 3, n * rows).astype(np.float32))
    truth = Truth(np.arange(n), direction.astype(np.float32), np.full(n, 1e3), np.ones(n, bool), np.zeros((n, 3)))
    modules = np.array([[x, y, z] for x in (-200, 200) for y in (-200, 200) for z in (-300, 0, 300)], np.float32)
    return Events(truth, pulses, modules)


# ----------------------------------------------------------------------------------------------------------------------
# Reading the benchmark


def test_a_module_has_one_row_with_its_first_light_and_all_its_charge():
    events = archive_module._events(*tables(), None)
    assert events.truth.event_id.tolist() == [3, 7]
    p = events.pulses
    assert p.offset.tolist() == [0, 1, 3]
    np.testing.assert_allclose(p.t, [50, 90, 95])  # in the order of the times within an event
    np.testing.assert_allclose(p.charge, [1, 1 + 2, 4])
    # The middle of the telescope is at (0, 0, -3190).
    np.testing.assert_allclose(p.position, [[50, 0, 10], [-50, 0, -10], [50, 0, 0]])
    np.testing.assert_allclose(events.modules, [[-50, 0, -10], [50, 0, 0], [50, 0, 10]])
    np.testing.assert_allclose(events.truth.vertex, [[10, 20, 90], [0, 0, 0]])
    assert events.truth.muon.tolist() == [False, True]
    assert events.truth.energy.tolist() == [300, 700]


def test_zenith_zero_is_upward_and_the_azimuth_points_to_where_the_neutrino_comes_from():
    right = np.pi / 2
    level = archive_module._events(*tables(zenith=(right, right), azimuth=(0.0, right)), None).truth.direction
    np.testing.assert_allclose(level, [[0, -1, 0], [-1, 0, 0]], atol=1e-6)  # event 3, then event 7
    upward = archive_module._events(*tables(zenith=(0.0, np.pi)), None).truth.direction
    np.testing.assert_allclose(upward, [[0, 0, -1], [0, 0, 1]], atol=1e-6)


def test_only_a_training_piece_is_smeared():
    pulses, truth = tables()
    n = 4000
    many = {name: np.repeat(column[3:], n) for name, column in pulses.items()} | {"event_no": np.arange(n)}
    each = {name: np.repeat(column[:1], n) for name, column in truth.items()} | {"event_no": np.arange(n)}
    exact = archive_module._events(many, each, None).pulses
    assert set(exact.t) == {50.0}
    assert set(exact.charge) == {1.0}
    smeared = archive_module._events(many, each, np.random.default_rng(1)).pulses
    assert np.std(smeared.t) == pytest.approx(1.0, rel=0.05)  # ns, from the appendix of the paper
    assert np.std(smeared.charge) == pytest.approx(0.25, rel=0.05)  # photoelectrons


class FakeServer:
    """A server that hands out parts of an archive and remembers what it was asked for."""

    def __init__(self, archive):
        self.archive, self.asked = archive, []

    def __call__(self, request, timeout):
        first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups())
        self.asked.append((first, last))
        return io.BytesIO(self.archive[first : last + 1])


def test_fetch_takes_only_the_piece_and_keeps_it(tmp_path, monkeypatch):
    archive = bytes(range(200))
    piece = Piece("piece.bin", 20, 30, archive_module._checksum(archive[20:50]))
    server = FakeServer(archive)
    monkeypatch.setattr(archive_module.urllib.request, "urlopen", server)
    for _ in range(2):  # the second time nothing is fetched
        (path,) = nubench.fetch([piece], tmp_path)
        assert path.read_bytes() == archive[20:50]
    assert server.asked == [(20, 49)]


def test_fetch_refuses_a_broken_piece(tmp_path, monkeypatch):
    piece = Piece("piece.bin", 0, 30, archive_module._checksum(b"something else"))
    monkeypatch.setattr(archive_module.urllib.request, "urlopen", FakeServer(bytes(100)))
    with pytest.raises(OSError, match="did not arrive"):
        nubench.fetch([piece], tmp_path)
    assert not (tmp_path / "piece.bin").exists()


def test_the_pieces_do_not_mix_training_and_test():
    assert all("no_noise" not in piece.name for piece in nubench.TRAINING)
    assert "no_noise" in nubench.TEST[0].name  # the processing of the test events


# ----------------------------------------------------------------------------------------------------------------------
# The events


def test_select_keeps_the_rows_of_every_event():
    events = moving_light(5, seed=1)
    part = events.select([3, 1])
    assert len(part) == 2
    for new, old in enumerate((3, 1)):
        np.testing.assert_array_equal(part.pulses.of_event(new).position, events.pulses.of_event(old).position)
        np.testing.assert_array_equal(part.truth.direction[new], events.truth.direction[old])
    assert len(events.select(np.array([True, False, False, True, False]))) == 2


def test_a_smaller_telescope_sees_the_same_light_in_the_modules_that_it_has():
    events = archive_module._events(*tables(), None)  # strings at x = -50 (one module) and x = 50 (two modules)
    assert events.string.tolist() == [0, 1, 1]
    left = events.keep_modules(events.string == 0)
    np.testing.assert_allclose(left.modules, [[-50, 0, -10]])
    assert left.pulses.offset.tolist() == [0, 0, 1]  # event 3 had light only on the other string
    np.testing.assert_allclose(left.pulses.t, [90])
    np.testing.assert_allclose(left.pulses.charge, [1 + 2])
    np.testing.assert_array_equal(left.truth.direction, events.truth.direction)
    every = events.keep_modules(np.ones(3, dtype=bool))
    np.testing.assert_array_equal(every.pulses.position, events.pulses.position)
    np.testing.assert_array_equal(every.pulses.offset, events.pulses.offset)


def test_a_smaller_telescope_needs_an_answer_for_every_module():
    events = archive_module._events(*tables(), None)
    with pytest.raises(ValueError, match="each of the 3 modules"):
        events.keep_modules([True, False])
    with pytest.raises(ValueError, match="each of the 3 modules"):
        events.keep_modules([0, 1, 2])  # numbers of modules instead of True and False
    with pytest.raises(ValueError, match="places without a module"):
        moving_light(2, seed=1).keep_modules(np.ones(12, dtype=bool))


def test_events_come_back_from_a_file(tmp_path):
    events = moving_light(4, seed=2)
    again = nubench.load(nubench.save(events, tmp_path / "events.h5"))
    for table in ("truth", "pulses"):
        for name, column in vars(getattr(events, table)).items():
            np.testing.assert_array_equal(getattr(getattr(again, table), name), column, err_msg=name)
    np.testing.assert_array_equal(again.modules, events.modules)


# ----------------------------------------------------------------------------------------------------------------------
# Directions


def test_opening_angle_of_known_directions():
    tilted = [np.sin(1e-4), 0.0, np.cos(1e-4)]
    found = nubench.opening_angle([UP, UP, UP, UP], [[0, 0, 5], [1, 0, 0], [0, 0, -1], tilted])
    np.testing.assert_allclose(found, [0, 90, 180, np.degrees(1e-4)], atol=1e-9)


def test_median_error_counts_an_event_without_an_answer_as_wrong():
    nothing = [np.nan] * 3
    assert nubench.median_error([UP, nothing, nothing], [UP, UP, UP]) == 180


def test_linefit_follows_the_light_in_space():
    events = moving_light(200, seed=3)
    assert nubench.median_error(nubench.linefit(events), events.truth.direction) < 5  # 20 m of scatter over 600 m


def test_linefit_has_no_answer_for_a_single_module():
    direction = nubench.linefit(archive_module._events(*tables(), None))
    assert np.isnan(direction[0]).all()  # event 3
    assert np.isfinite(direction[1]).all()


# ----------------------------------------------------------------------------------------------------------------------
# Networks in three dimensions


def test_a_pulse_in_space_has_one_number_more():
    events = moving_light(3, seed=4)
    pulses = pulse_set(events)
    assert pulses.dimensions == 3
    p = events.pulses
    expected = np.column_stack([p.position / 100, (p.t - 1500) * 0.299792458 / 100, np.log1p(p.charge)])
    np.testing.assert_allclose(pulses.tokens, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(pulses.direction, events.truth.direction)


def test_a_network_learns_directions_in_space():
    training, test = moving_light(1500, seed=5), moving_light(300, seed=6)
    torch.manual_seed(1)
    network = Transformer(dimensions=3)
    fit(network, pulse_set(training), epochs=4)
    direction = predict_direction(network, pulse_set(test))
    np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1)
    assert nubench.median_error(direction, test.truth.direction) < 20  # a guess has 90 degrees
    received = pulse_attention(network, test, 0)
    assert received.shape == (14,)
    assert received.mean() == pytest.approx(1)


def test_one_angle_is_not_enough_in_space():
    with pytest.raises(ValueError, match="predict_direction"):
        predict_angle(Transformer(dimensions=3), pulse_set(moving_light(2, seed=7)))


# ----------------------------------------------------------------------------------------------------------------------
# The picture

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@pytest.fixture
def picture():
    """Positions and sizes of the modules with light, the arrows by name, and the axes of a picture."""

    def draw(events, i, **options):
        ax = nubench.show_event(events, i, **options)
        dots = next(c for c in ax.collections if c.get_zorder() == 5)
        arrows = {t.get_gid(): np.array(t.xy) - np.array(t.get_position()) for t in ax.texts if t.get_gid()}
        return np.asarray(dots.get_offsets()), dots.get_sizes(), arrows, ax

    yield draw
    plt.close("all")


def test_every_module_with_light_is_drawn_and_one_turn_changes_nothing(picture):
    events = moving_light(2, seed=8)
    place, _, _, _ = picture(events, 1, view=40)
    assert len(place) == 14
    np.testing.assert_allclose(picture(events, 1, view=400)[0], place, atol=1e-6)
    assert np.abs(picture(events, 1, view=90)[0] - place).max() > 10


def test_an_event_without_light_says_so():
    events = archive_module._events(*tables(), None)
    left = events.keep_modules(events.string == 0)  # the light of event 0 is on the other string
    with pytest.raises(ValueError, match="event 0 has no light in this telescope"):
        nubench.show_event(left, 0)


def test_the_view_from_the_front_shows_x_to_the_right_and_near_modules_larger(picture):
    # Three modules with the same light: on the right, near (y < 0) and far (y > 0).
    x, y, z = np.array([[100, 0, 0], [0, -200, 0], [0, 200, 0]], np.float32).T
    pulses = Pulses(np.array([0, 3]), x, y, z, np.array([3.0, 2.0, 1.0]), np.ones(3))
    truth = Truth(np.zeros(1), np.array([UP]), np.ones(1), np.ones(1, bool), np.zeros((1, 3)))
    events = Events(truth, pulses, moving_light(1, seed=1).modules)
    place, sizes, arrows, _ = picture(events, 0, view=0, directions={"up": UP, "right": [2.0, 0, 0]})
    right, near, far = place  # drawn from the last light to the first
    assert right[0] > 50
    assert abs(near[0]) < 1e-9
    assert sizes[1] > sizes[0] > sizes[2]
    assert near[1] < far[1]  # the camera looks down a little: what is near stands lower
    assert arrows["up"][1] > 0
    assert arrows["right"][0] > 0
    assert abs(arrows["right"][1]) < 1e-9 < abs(arrows["up"][1])


def test_the_telescope_stays_inside_the_picture_from_every_side(picture):
    events = moving_light(1, seed=9)
    for view in range(0, 360, 30):
        _, _, _, ax = picture(events, 0, view=view)
        modules = next(c for c in ax.collections if c.get_zorder() == 2).get_offsets()
        (left, right), (low, high) = ax.get_xlim(), ax.get_ylim()
        assert left < modules[:, 0].min()
        assert modules[:, 0].max() < right
        assert low < modules[:, 1].min()
        assert modules[:, 1].max() < high


def test_the_true_path_goes_through_the_vertex(picture):
    events = moving_light(1, seed=10)
    _, _, _, ax = picture(events, 0, truth=True)
    way = next(line for line in ax.lines if line.get_label() == "true path of the neutrino").get_xydata()
    star = np.asarray(next(c for c in ax.collections if c.get_zorder() == 9).get_offsets())[0]
    along = (way[1] - way[0]) / np.linalg.norm(way[1] - way[0])
    offset = star - way[0]
    assert abs(along[0] * offset[1] - along[1] * offset[0]) < 1e-6


# ----------------------------------------------------------------------------------------------------------------------
# The data script

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "make_nubench_data.py"


@pytest.mark.skipif(not SCRIPT.exists(), reason="needs the repository checkout")
def test_the_script_mixes_the_events_and_smears_only_the_training(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("make_nubench_data", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    smears = {}

    def read(pulses, truth, smear):
        smears[pulses] = smear
        return moving_light(30, seed=11)

    monkeypatch.setattr(script, "fetch", lambda pieces, folder: [piece.name for piece in pieces])
    monkeypatch.setattr(script, "read_events", read)
    monkeypatch.setattr(sys, "argv", ["make_nubench_data.py", "--out", str(tmp_path)])
    script.main()
    for name in ("nubench_train", "nubench_test"):
        order = nubench.load(tmp_path / f"{name}.h5").truth.event_id
        assert sorted(order) == list(range(30))
        assert list(order) != list(range(30))
    assert smears[nubench.TRAINING[0].name] is not None
    assert smears[nubench.TEST[0].name] is None
