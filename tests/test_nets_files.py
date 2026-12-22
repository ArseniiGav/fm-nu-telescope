"""Networks on disk."""

import pytest
import torch
from torch import nn

from nutel.nets import Transformer, files, load_model, pretrained, save_model


def test_a_saved_network_comes_back_the_same(tmp_path):
    network = Transformer(width=8, layers=2, heads=2)
    loaded = load_model(save_model(network, tmp_path / "new" / "network.pt"))
    assert str(loaded) == str(network)
    for name, value in network.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)


def test_a_ready_network_is_found_by_its_name(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "WEIGHTS", tmp_path)
    network = Transformer(width=4)
    save_model(network, tmp_path / "tiny.pt")
    x, mask = torch.ones(2, 3, 4), torch.ones(2, 3, dtype=torch.bool)
    torch.testing.assert_close(pretrained("tiny")(x, mask), network(x, mask))
    with pytest.raises(ValueError, match="no ready network 'huge'; there are: tiny"):
        pretrained("huge")


def test_every_ready_network_loads_and_is_small():
    assert files.WEIGHTS.is_dir()
    for path in files.WEIGHTS.glob("*.pt"):
        assert path.stat().st_size < 1_000_000
        pretrained(path.stem)


def test_foreign_networks_and_files_are_refused(tmp_path):
    with pytest.raises(TypeError, match="state_dict"):
        save_model(nn.Linear(2, 2), tmp_path / "x.pt")
    torch.save({"weights": 1}, tmp_path / "y.pt")
    with pytest.raises(ValueError, match="not written by save_model"):
        load_model(tmp_path / "y.pt")
