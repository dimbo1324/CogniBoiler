"""The honest test itself is tested: on episodes whose every second is known."""

from __future__ import annotations

import numpy as np
import pytest
from insight.model import HEALTHY
from insight_harness import LEAK, STEADY, model, reading

from ml.diagnosis.episodes import Episode, Plan
from ml.diagnosis.scoring import score, scorecard

LEAKING = {"feedwater_flow": STEADY["feedwater_flow"] + 20.0}


def episode(
    kind: str,
    onset: float | None = None,
    repaired: float | None = None,
    alarm: float | None = None,
    *,
    seed: int = 1,
    broken: range = range(0),
    length: int = 900,
) -> Episode:
    """A steady unit whose water vanishes while the clock is in `broken`."""
    rows = [reading(float(s), **(LEAKING if s in broken else {})) for s in range(length)]
    return Episode(
        plan=Plan(kind, seed),
        times_s=np.arange(float(length)),
        rows=np.array([row.values for row in rows]),
        onset_s=onset,
        repaired_s=repaired,
        alarm_s=alarm,
        trip_s=None,
    )


def test_a_fault_is_found_named_and_cleared_after_its_repair() -> None:
    outcome = score(model(), episode(LEAK, 200.0, 500.0, broken=range(200, 500)))
    assert outcome.delay_s is not None and 20.0 <= outcome.delay_s <= 60.0
    assert (outcome.first_name, outcome.last_name) == (LEAK, LEAK)
    assert outcome.all_clear_s is not None and 0.0 < outcome.all_clear_s <= 90.0
    assert not outcome.false_alarm


def test_a_finding_without_a_fault_is_a_false_alarm() -> None:
    assert score(model(), episode(HEALTHY, broken=range(300, 500))).false_alarm
    assert score(model(), episode(LEAK, 600.0, broken=range(200, 400))).false_alarm
    assert not score(model(), episode(HEALTHY)).false_alarm


def test_a_finding_long_after_the_repair_is_a_false_alarm() -> None:
    late = episode(LEAK, 100.0, 200.0, broken=range(600, 900))
    assert score(model(), late).false_alarm


def test_a_missed_fault_has_no_name_and_no_delay() -> None:
    outcome = score(model(), episode(LEAK, 200.0))
    assert (outcome.found_s, outcome.first_name, outcome.delay_s) == (None, None, None)


@pytest.mark.parametrize("seed", [4, 5])
def test_every_fourth_episode_is_heard_only_half(seed: int) -> None:
    outcome = score(model(), episode(LEAK, 200.0, seed=seed, broken=range(200, 900)))
    assert outcome.first_name == LEAK


def test_the_scorecard_sets_the_watch_beside_the_plc() -> None:
    card = scorecard(
        model(),
        [
            episode(HEALTHY),
            episode(LEAK, 200.0, alarm=700.0, broken=range(200, 900)),
            episode(LEAK, 200.0, alarm=205.0, broken=range(200, 900)),
            episode("valve_stuck:fuel", 200.0, broken=range(200, 900)),
        ],
    )
    assert (card["episodes"], card["found"], card["named"]) == (3, 3, 2)
    # Before the late alarm, and where the PLC raised none; not before the quick one.
    assert card["earlier_than_plc"] == 2
    assert card["false_alarms"] == 0
    assert card["healthy_hours"] == pytest.approx((840 + 3 * 150) / 3600, abs=0.06)
    leak = next(kind for kind in card["kinds"] if kind["label"] == LEAK)
    stuck = next(kind for kind in card["kinds"] if kind["label"] == "valve_stuck:fuel")
    assert (leak["plc_alarms"], leak["median_plc_delay_s"]) == (2, 252.5)
    assert stuck["taken_for"] == [LEAK]
