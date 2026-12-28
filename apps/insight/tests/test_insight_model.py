"""The model: how it judges, what it can explain, and which files it refuses."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from insight.model import (
    HEALTHY,
    MAX_DEVIATION,
    DiagnosisModel,
    ModelError,
    baseline_terms,
    rectified,
)
from insight.signals import SIGNAL_NAMES, as_matrix
from insight.windows import Window, summarize
from insight_harness import LEAK, STEADY, STUCK, model, seconds


def window(**changes: float) -> Window:
    rows = list(seconds(0, 60, **changes))
    return summarize(np.array([r.time_s for r in rows]), as_matrix([r.values for r in rows]))


def test_a_healthy_minute_is_called_healthy() -> None:
    judgement = model().judge(window())
    assert judgement.suspicion < 0.05
    assert sum(judgement.probabilities.values()) == pytest.approx(1.0)


def test_lost_water_is_called_a_leak() -> None:
    judgement = model().judge(window(feedwater_flow=STEADY["feedwater_flow"] + 20.0))
    assert judgement.suspicion > 0.95
    assert max(judgement.probabilities, key=judgement.probabilities.__getitem__) == LEAK
    assert judgement.deviations["drum_water_balance"] == pytest.approx(20.0 / 245.0 / 0.01)


@pytest.mark.parametrize("position", [0.45, 0.75])
def test_both_sides_of_a_deviation_speak(position: float) -> None:
    judgement = model().judge(window(fuel_position=position))
    assert judgement.probabilities[STUCK] > 0.95


def test_an_absurd_reading_is_no_louder_than_a_far_off_one() -> None:
    judgement = model().judge(window(drum_water_temp=5000.0))
    assert judgement.deviations["water_temp_vs_pressure"] == MAX_DEVIATION


def test_support_names_the_signals_behind_a_label() -> None:
    judgement = model().judge(window(feedwater_flow=STEADY["feedwater_flow"] + 20.0))
    support = model().support(LEAK, judgement.deviations)
    assert max(support, key=support.__getitem__) == "drum_water_balance"
    assert support["fuel_valve_vs_command"] == 0.0


def test_the_model_knows_where_it_was_trained() -> None:
    assert model().knows(window())
    assert not model().knows(window(backpressure=50.0e3))


def test_the_terms_are_one_the_inputs_and_their_products() -> None:
    terms = baseline_terms(np.array([2.0, 0.0, 0.0, 0.0]), np.zeros(6))
    assert terms.shape == (1 + 10 + 55,)
    assert sorted(terms[terms != 0.0]) == [1.0, 2.0, 4.0]


def test_rectified_takes_the_two_sides_apart() -> None:
    assert rectified(np.array([3.0, -2.0])).tolist() == [3.0, 0.0, 0.0, 2.0]


class TestFile:
    def test_a_model_survives_its_file(self, tmp_path: Path) -> None:
        path = tmp_path / "model.json"
        path.write_text(json.dumps(model().to_json() | {"scorecard": {"found": 9}}), "utf-8")
        loaded = DiagnosisModel.load(path)
        assert loaded.judge(window()).probabilities == pytest.approx(
            model().judge(window()).probabilities
        )
        assert loaded.card == {"version": "test-model", "found": 9}

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"format": 99}, "format 99"),
            ({"signals": ["something_else"]}, "other signals"),
            ({"operating_point": ["steam_load"]}, "other operating_point"),
            ({"motion": []}, "other motion"),
            ({"labels": ["a", "b", "c"]}, "do not fit"),
            ({"labels": [HEALTHY, LEAK]}, "do not fit"),
        ],
    )
    def test_a_file_of_another_kind_is_refused(
        self, change: dict[str, object], message: str
    ) -> None:
        with pytest.raises(ModelError, match=message):
            DiagnosisModel.from_json(model().to_json() | change)

    def test_the_shipped_model_fits_this_code(self) -> None:
        shipped = DiagnosisModel.load()
        assert shipped.labels[0] == HEALTHY
        assert shipped.baseline.shape == (66, len(SIGNAL_NAMES))
        assert (shipped.scatter > 0.0).all()
        assert shipped.threshold == 0.5
        assert shipped.card["version"] == shipped.version
        assert shipped.card["found"] > 0


def test_replacing_the_threshold_leaves_the_rest() -> None:
    assert replace(model(), threshold=0.5).threshold == 0.5
