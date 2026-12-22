"""The data script of stage B (examples/make_network_data.py), with few events."""

import importlib.util
from pathlib import Path

import pytest

from nutel.toy import light_pulses

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "make_network_data.py"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="needs the repository checkout")


def test_the_tracks_have_enough_light_and_the_files_different_seeds():
    spec = importlib.util.spec_from_file_location("make_network_data", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    data = script.make_tracks(50, seed=1, device="cpu")
    assert len(data) == 50
    assert (light_pulses(data) >= 5).all()
    assert (data.truth.type == 0).all()
    seeds = [seed for _, seed in script.FILES.values()]
    assert len(set(seeds)) == len(seeds)
