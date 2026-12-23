"""The task sheets and their notebooks: every core question of a sheet stands in the notebook, word for word."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHEETS = {
    "stageA_toy": "00_light.ipynb",
    "stageB_networks": "01_networks.ipynb",
    "stageC_telescopes": "02_many_telescopes.ipynb",
    "stageD_nubench": "03_nubench.ipynb",
}

pytestmark = pytest.mark.skipif(not (ROOT / "tasks").is_dir(), reason="needs the repository checkout")


def plain(text: str) -> str:
    """Text without line breaks."""
    return " ".join(text.split())


@pytest.mark.parametrize("stage", SHEETS)
def test_every_question_of_the_sheet_is_in_the_notebook(stage):
    sheet = (ROOT / "tasks" / stage / "README.md").read_text(encoding="utf-8")
    cells = json.loads((ROOT / "notebooks" / SHEETS[stage]).read_text(encoding="utf-8"))["cells"]
    notebook = [plain("".join(cell["source"])) for cell in cells]
    questions = re.findall(r"^\*\*([A-Z]\d\.\d)\*\* \*\(\w+\)\* (.*?)\n\n", sheet, re.S | re.M)
    assert len(questions) >= 9
    for task, question in questions:
        assert any(cell.startswith(f"**{task}** {plain(question)}") for cell in notebook), task
