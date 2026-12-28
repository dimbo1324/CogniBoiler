"""The page about the model: figures replaced, words left alone."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from insight.model import DiagnosisModel

from ml.diagnosis import report
from ml.diagnosis.cli import MODEL, PAGE, SETS, laid_out

CARD = {
    "episodes": 4,
    "found": 3,
    "named_at_first": 2,
    "named": 3,
    "median_delay_s": 71.4,
    "median_all_clear_s": 65.0,
    "earlier_than_plc": 3,
    "false_alarms": 0,
    "healthy_hours": 40.0,
    "kinds": [
        {
            "label": "steam_leak",
            "episodes": 2,
            "found": 2,
            "named_at_first": 1,
            "named": 2,
            "median_delay_s": 84.0,
            "plc_alarms": 0,
            "median_plc_delay_s": None,
            "taken_for": ["sensor_drift:drum_level"],
        },
        {
            "label": "valve_stuck:fuel",
            "episodes": 2,
            "found": 1,
            "named_at_first": 1,
            "named": 1,
            "median_delay_s": 48.0,
            "plc_alarms": 2,
            "median_plc_delay_s": 325.0,
            "taken_for": [],
        },
    ],
}
SIZES = {"fit": 5, "tune": 3, "test": 4}


@pytest.fixture(scope="module")
def model() -> DiagnosisModel:
    return DiagnosisModel.load()


def test_the_table_sets_the_model_beside_the_plc() -> None:
    lines = report.table(CARD).splitlines()
    assert lines[2] == "| Steam leak | 2 of 2 | 84 s | 1 of 2 | 2 of 2 | 0 of 2 | — |"
    assert lines[3] == "| Fuel valve is stuck | 1 of 2 | 48 s | 1 of 1 | 1 of 1 | 2 of 2 | 325 s |"


def test_a_wrong_name_is_admitted() -> None:
    assert "steam leak for drum level reading drifts" in report.confusion(CARD)
    assert report.confusion({"kinds": []}) == "No fault was misnamed."


def test_only_the_figures_are_rewritten(tmp_path: Path, model: DiagnosisModel) -> None:
    page = tmp_path / "page.md"
    page.write_text(f"# Before\n\n{report.START}\nold\n{report.END}\n\nAfter\n", encoding="utf-8")
    report.write(page, model, CARD, SIZES)
    text = page.read_text(encoding="utf-8")
    assert text.startswith("# Before\n") and text.endswith("\nAfter\n")
    assert "old" not in text and model.version in text
    assert "**0 false alarms in 40.0 hours**" in text


def test_a_page_without_a_place_for_the_figures_is_refused(
    tmp_path: Path, model: DiagnosisModel
) -> None:
    page = tmp_path / "page.md"
    page.write_text("# No markers\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no place"):
        report.write(page, model, CARD, SIZES)
    assert page.read_text(encoding="utf-8") == "# No markers\n"


def test_the_model_file_reads_line_by_line_and_loses_nothing(model: DiagnosisModel) -> None:
    document = model.to_json()
    text = laid_out(document)
    assert json.loads(text) == document
    assert text.count("\n") < 200
    assert '\n  "threshold": 0.5,\n' in text


def test_the_page_speaks_of_the_model_that_ships(model: DiagnosisModel) -> None:
    text = PAGE.read_text(encoding="utf-8")
    assert MODEL.is_file()
    assert f"`{model.version}`" in text
    assert f"tested on {len(SETS['test'])} it had never seen" in text
    card = model.card
    assert f"{card['found']} of {card['episodes']} faults found" in text
