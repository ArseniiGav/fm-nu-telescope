"""The task sheets and their notebooks: every question of a sheet stands in the notebook, word for word."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHEETS = {
    "stage_b": "01_networks.ipynb",
    "stage_c": "02_many_telescopes.ipynb",
}

pytestmark = pytest.mark.skipif(not (ROOT / "tasks").is_dir(), reason="needs the repository checkout")


def plain(text: str) -> str:
    """Text without line breaks."""
    return " ".join(text.split())


@pytest.mark.parametrize("stage", SHEETS)
def test_every_question_of_the_sheet_is_in_the_notebook(stage):
    sheet = (ROOT / "tasks" / stage / "README.md").read_text(encoding="utf-8")
    cells = json.loads((ROOT / "notebooks" / SHEETS[stage]).read_text(encoding="utf-8"))["cells"]
    notebook = plain(" ".join("".join(cell["source"]) for cell in cells))
    questions = re.findall(r"^- (\*\*\([a-z]\)\*\*.*?)(?=^- |\n\n)", sheet, re.S | re.M)
    assert len(questions) >= 12  # two for each of six tasks
    for question in questions:
        assert plain(question) in notebook
