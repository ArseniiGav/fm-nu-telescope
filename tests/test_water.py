import numpy as np
import pytest

from synthetic import synthetic_data, two_detectors

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nutel.toy.water import show_event  # noqa: E402

RED, YELLOW = np.array([1.0, 0.32, 0.32]), np.array([1.0, 0.84, 0.42])


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def data():
    return synthetic_data(8, seed=3, detectors=two_detectors())


def dots(ax):
    """Positions, colors and sizes of the pulses, without their glow (the scatter with the zorder 5)."""
    c = next(c for c in ax.collections if c.get_zorder() == 5)
    return np.asarray(c.get_offsets()), c.get_facecolors(), c.get_sizes()


def arrows(ax):
    """The arrows of the answers by name: start and tip."""
    return {t.get_gid(): (np.array(t.get_position()), np.array(t.xy)) for t in ax.texts if t.get_gid()}


def distance(point, start, unit):
    """Distance of a point from the line through ``start`` with the direction ``unit``."""
    dx, dz = np.asarray(point) - start
    return abs(unit[0] * dz - unit[1] * dx)


def track(data, i):
    """A point of the true track and its direction."""
    t = data.truth
    return np.array([t.x0[i], t.z0[i]]), np.array([t.dir_x[i], t.dir_z[i]])


@pytest.mark.parametrize("i", [0, 7])  # two events in two different detectors
def test_every_pulse_is_drawn_at_its_module(data, i):
    pulses = data.pulses.of_event(i)
    drawn, _, _ = dots(show_event(data, i))
    expected = np.stack([pulses.x, pulses.z], axis=1)
    np.testing.assert_allclose(drawn[np.lexsort(drawn.T)], expected[np.lexsort(expected.T)])


def test_the_color_is_the_time_and_the_first_pulse_lies_on_top(data):
    pulses = data.pulses.of_event(0)
    drawn, colors, _ = dots(show_event(data, 0))
    late_to_early = np.argsort(-pulses.t)  # what is drawn last lies on top
    np.testing.assert_allclose(drawn, np.stack([pulses.x, pulses.z], axis=1)[late_to_early])
    assert np.all(np.diff(colors[:, 1]) >= -1e-9)  # from violet to yellow: more and more green
    assert colors[-1, 1] > colors[0, 1]


def test_a_bright_pulse_is_larger_and_lighter_than_a_dark_one(data):
    level = np.linspace(0.0, 2.4, len(data.pulses.of_event(0)))
    _, colors, sizes = dots(show_event(data, 0, brightness=level))
    assert np.all(np.diff(colors[:, 3]) >= 0)  # more opaque
    assert np.all(np.diff(colors[:, :3].sum(axis=1)) >= 0)  # and lighter
    assert sizes[-1] > 2 * sizes[0]


def test_brightness_needs_one_number_per_pulse(data):
    with pytest.raises(ValueError, match="one number per pulse"):
        show_event(data, 0, brightness=[1.0])


def test_only_modules_without_light_are_red(data):
    pulses = data.pulses.of_event(0)
    drawn, colors, _ = dots(show_event(data, 0, noise=True))
    light = {(x, z) for x, z, q, n in zip(pulses.x, pulses.z, pulses.charge, pulses.n_noise, strict=True) if q > n}
    for place, color in zip(drawn, colors[:, :3], strict=True):
        assert np.abs(color - (YELLOW if tuple(place) in light else RED)).max() < 0.2


def test_arrows_point_into_their_directions(data):
    angles = {"network": 0.3, "simple method": -2.0}
    ax = show_event(data, 0, directions=angles)
    for name, (start, tip) in arrows(ax).items():
        dx, dz = tip - start
        assert np.arctan2(dz, dx) == pytest.approx(angles[name])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == list(angles)


@pytest.mark.parametrize("angle", np.linspace(-np.pi, np.pi, 8, endpoint=False))
def test_an_arrow_stays_inside_the_picture(data, angle):
    # matplotlib leaves an arrow out when its tip lies outside the axes
    for i in range(len(data)):
        ax = show_event(data, i, directions={"network": angle}, truth=True)
        for x, z in arrows(ax)["network"]:
            assert ax.get_xlim()[0] < x < ax.get_xlim()[1]
            assert ax.get_ylim()[0] < z < ax.get_ylim()[1]
        plt.close("all")


def test_the_track_passes_through_its_anchor_and_its_head_shows_the_direction(data):
    for i in range(len(data)):
        ax = show_event(data, i, truth=True)
        line = next(line for line in ax.lines if line.get_label() == "true track")
        start, end = line.get_xydata()
        point, along = track(data, i)
        unit = (end - start) / np.hypot(*(end - start))
        np.testing.assert_allclose(unit, along / np.hypot(*along), atol=1e-6)  # it ends where the muon flies to
        assert distance(point, start, unit) < 1e-3  # the anchor lies on the line [m]
        plt.close("all")


def test_an_answer_with_the_true_direction_lies_on_the_track(data):
    point, along = track(data, 1)
    ax = show_event(data, 1, truth=True, directions={"network": np.arctan2(along[1], along[0])})
    unit = along / np.hypot(*along)
    for end in arrows(ax)["network"]:
        assert distance(end, point, unit) < 0.1 * np.ptp(ax.get_ylim())


def test_an_event_without_pulses_says_so(data):
    nothing = data.keep_pulses(np.zeros(len(data.pulses), dtype=bool))
    with pytest.raises(ValueError, match="event 0 has no pulses"):
        show_event(nothing, 0)


def test_it_draws_into_given_axes(data):
    _, ax = plt.subplots()
    assert show_event(data, 0, ax=ax) is ax
