import numpy as np
import pytest

from synthetic import synthetic_data, two_detectors

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nutel.toy import preset, simulate  # noqa: E402
from nutel.toy.water import show_event, show_photons  # noqa: E402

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


def true_track(ax):
    """Start and end of the true track in a picture, or None."""
    return next((line.get_xydata() for line in ax.lines if line.get_label() == "true track"), None)


def stars(ax):
    """Places where a neutrino has met a nucleus."""
    marks = [c.get_offsets() for c in ax.collections if c.get_label() == "here it met a nucleus"]
    return np.concatenate(marks) if marks else np.empty((0, 2))


def legend(ax):
    """The words of the legend."""
    return [t.get_text() for t in ax.get_legend().get_texts()]


def of_type(data, name):
    """Numbers of the events of one type."""
    return np.flatnonzero(data.truth.type_name == name)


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
    for i in np.flatnonzero(data.truth.type_name != "cascade"):
        start, end = true_track(show_event(data, i, truth=True))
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


def test_a_cascade_has_a_star_and_no_track(data):
    for i in of_type(data, "cascade"):
        ax = show_event(data, i, truth=True, noise=True)
        np.testing.assert_allclose(stars(ax), [track(data, i)[0]])
        assert true_track(ax) is None
        assert "light of the cascade" in legend(ax)


def test_a_muon_made_in_the_telescope_starts_at_the_star(data):
    for i in of_type(data, "starting"):
        ax = show_event(data, i, truth=True)
        np.testing.assert_allclose(stars(ax), [track(data, i)[0]])
        np.testing.assert_allclose(true_track(ax)[0], track(data, i)[0], rtol=1e-6)


def test_a_muon_from_outside_has_no_star(data):
    for i in of_type(data, "track"):
        assert len(stars(show_event(data, i, truth=True))) == 0


@pytest.mark.filterwarnings("error")
def test_a_muon_outside_of_the_picture_needs_no_legend():
    event = {"type": "track", "angle": np.pi / 2, "x0": -215, "z0": 0, "t0": 1500, "energy": 1000}
    ax = show_event(simulate(event, seed=1, device="cpu"), 0, truth=True)
    assert true_track(ax) is None
    assert ax.get_legend() is None


def test_an_event_without_pulses_says_so(data):
    nothing = data.keep_pulses(np.zeros(len(data.pulses), dtype=bool))
    with pytest.raises(ValueError, match="event 0 has no pulses"):
        show_event(nothing, 0)


def test_it_draws_into_given_axes(data):
    _, ax = plt.subplots()
    assert show_event(data, 0, ax=ax) is ax


@pytest.fixture(scope="module")
def muon():
    """One muon in water with noise, and the ways of its photons."""
    event = {"type": "track", "angle": -0.5, "x0": 0, "z0": 0, "t0": 1500, "energy": 500}
    return simulate(event, config=preset("full"), seed=1, save_paths=1, device="cpu")


def ways(ax):
    """The lines of the photons by name."""
    color = {line.get_label(): matplotlib.colors.to_rgb(line.get_color()) for line in ax.lines}
    lines = [c for c in ax.collections if isinstance(c, matplotlib.collections.LineCollection)]
    return {
        name: next(c.get_segments() for c in lines if np.allclose(c.get_color()[0][:3], color[name]))
        for name in ("caught", "after a detour", "lost")
    }


def test_the_photons_are_those_of_the_simulation(muon):
    ax, count = show_photons(muon, 0), muon.photons
    drawn = {name: len(lines) for name, lines in ways(ax).items()}
    assert drawn["caught"] == count.n_detected_direct[0]
    assert drawn["after a detour"] == count.n_detected_scattered[0]
    assert drawn["lost"] == count.n_emitted[0] - count.n_detected[0]
    assert ax.get_title(loc="left") == f"{count.n_detected[0]} of {count.n_emitted[0]} photons caught"


def test_a_caught_photon_ends_at_a_module_and_flies_straight_without_a_detour(muon):
    lines, geometry = ways(show_photons(muon, 0)), muon.geometry(0)
    assert all(len(way) == 2 for way in lines["caught"])
    assert all(len(way) > 2 for way in lines["after a detour"])
    for way in lines["caught"] + lines["after a detour"]:
        away = np.hypot(*(geometry.positions - way[-1]).T).min()
        assert away == pytest.approx(geometry.radius, abs=1e-3)


def test_noise_stands_in_the_legend_only_if_there_is_noise(muon):
    event = {"type": "track", "angle": -0.5, "x0": 0, "z0": 0, "t0": 1500, "energy": 500}
    quiet = simulate(event, config=preset("full", noise_rate=0), seed=1, save_paths=1, device="cpu")
    assert "noise" in legend(show_photons(muon, 0))
    assert "noise" not in legend(show_photons(quiet, 0))


def test_photons_need_their_ways(data):
    with pytest.raises(ValueError, match="save_paths=8"):
        show_photons(data, 7)
    without = simulate({"type": "track", "angle": 0, "x0": 0, "z0": 0, "t0": 1500, "energy": 500}, seed=1, device="cpu")
    with pytest.raises(ValueError, match="save_paths=1"):
        show_photons(without, 0)
