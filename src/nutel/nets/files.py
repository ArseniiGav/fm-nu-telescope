"""Networks on disk: save a trained network, load it again, or load a ready one of the package."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from .models import Transformer

__all__ = ["WEIGHTS", "load_model", "pretrained", "save_model"]

#: Folder with the ready networks of the package.
WEIGHTS = Path(__file__).parent / "weights"


def save_model(network: Transformer, path: str | os.PathLike[str]) -> Path:
    """Write a network to a file, by custom with the ending ``.pt``.

    The file holds the size of the network and its weights: all that :func:`load_model` needs.
    """
    if not isinstance(network, Transformer):
        kind = type(network).__name__
        raise TypeError(f"save_model knows the Transformer, not {kind}: use torch.save(network.state_dict(), path)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {name: value.detach().cpu() for name, value in network.state_dict().items()}
    torch.save({"arguments": network.arguments, "weights": weights}, path)
    return path


def load_model(path: str | os.PathLike[str]) -> Transformer:
    """Read a network that :func:`save_model` wrote. It can answer at once, or learn more with ``fit``."""
    content = torch.load(path, map_location="cpu", weights_only=True)  # numbers only: never runs code from the file
    if not isinstance(content, dict) or not {"arguments", "weights"} <= content.keys():
        raise ValueError(f"{path} was not written by save_model")
    network = Transformer(**content["arguments"])
    network.load_state_dict(content["weights"])
    network.eval()
    return network


def pretrained(name: str) -> Transformer:
    """Load a ready network that comes with the package, by its name.

    Every call gives a fresh copy, so you can train it further without losing the original. A wrong name raises an
    error that lists the networks there are.
    """
    path = WEIGHTS / f"{name}.pt"
    if not path.is_file():
        there = ", ".join(sorted(p.stem for p in WEIGHTS.glob("*.pt"))) or "none"
        raise ValueError(f"no ready network {name!r}; there are: {there}")
    return load_model(path)
