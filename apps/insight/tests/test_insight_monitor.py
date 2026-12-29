"""The watch: when it speaks, when it holds its tongue, and that it does not flicker."""

from __future__ import annotations

from collections.abc import Iterable

import pytest
from insight.model import DiagnosisModel
from insight.monitor import JUDGE_EVERY_S, Diagnosis, Monitor, State
from insight.observation import Observation
from insight.readiness import LONGEST_WARM_UP_S, SETTLING_S
from insight.signals import RATED_STEAM_TEMP_K
from insight_harness import LEAK, STEADY, STUCK, model, reading, seconds

LEAKING = {"feedwater_flow": STEADY["feedwater_flow"] + 20.0}
OFF_LOAD = {"steam_flow": 0.0, "feedwater_flow": 0.0, "steam_position": 0.0}


def said(monitor: Monitor, observations: Iterable[Observation]) -> list[Diagnosis]:
    return [d for o in observations if (d := monitor.update(o)) is not None]


@pytest.fixture
def monitor() -> Monitor:
    return Monitor(model())


def test_the_first_minute_is_only_collected(monitor: Monitor) -> None:
    first = said(monitor, seconds(0, 50))
    assert {d.state for d in first} == {State.STANDBY}
    assert "first minute" in first[0].reason
    assert said(monitor, seconds(50, 80))[-1].state is State.HEALTHY


def test_it_speaks_every_ten_seconds_of_plant_time(monitor: Monitor) -> None:
    times = [d.time_s for d in said(monitor, seconds(0, 200))]
    assert times == [i * JUDGE_EVERY_S for i in range(20)]


def test_a_short_disturbance_is_not_a_finding(monitor: Monitor) -> None:
    """Three seconds of it are a twentieth of the minute that is judged."""
    said(monitor, seconds(0, 100))
    diagnoses = said(monitor, [*seconds(100, 103, **LEAKING), *seconds(103, 300)])
    assert {d.state for d in diagnoses} == {State.HEALTHY}


def test_a_finding_needs_three_suspicious_minutes_in_a_row(monitor: Monitor) -> None:
    said(monitor, seconds(0, 100))
    diagnoses = said(monitor, seconds(100, 300, **LEAKING))
    raised = [d.state for d in diagnoses].index(State.SUSPECTED)
    suspicious = [d.suspicion is not None and d.suspicion > 0.9 for d in diagnoses[: raised + 1]]
    assert suspicious[-3:] == [True, True, True]
    assert suspicious.count(True) == 3


def test_a_lasting_fault_becomes_a_finding_with_its_reasons(monitor: Monitor) -> None:
    said(monitor, seconds(0, 100))
    diagnoses = said(monitor, seconds(100, 300, **LEAKING))
    raised = next(d for d in diagnoses if d.state is State.SUSPECTED)
    last = diagnoses[-1]
    assert last.label == LEAK
    assert last.since_s == raised.time_s
    assert last.confidence is not None and last.confidence > 0.9
    assert [e.signal for e in last.evidence] == ["drum_water_balance"]
    assert last.evidence[0].text == "more water enters the drum than leaves it as steam"
    assert last.candidates[0].label == LEAK
    assert sum(c.probability for c in last.candidates) == pytest.approx(1.0)


def test_a_finding_ends_only_after_several_calm_minutes(monitor: Monitor) -> None:
    said(monitor, seconds(0, 100))
    assert said(monitor, seconds(100, 300, **LEAKING))[-1].state is State.SUSPECTED
    after = said(monitor, seconds(300, 500))
    states = [d.state for d in after]
    assert states[0] is State.SUSPECTED
    assert states[-1] is State.HEALTHY
    # It changes once: no flicker on the way.
    assert states == sorted(states, key=lambda state: state is State.HEALTHY)


def test_the_name_follows_what_the_readings_say_now(monitor: Monitor) -> None:
    said(monitor, seconds(0, 100))
    assert said(monitor, seconds(100, 300, **LEAKING))[-1].label == LEAK
    changed = said(monitor, seconds(300, 500, fuel_position=0.3))
    assert changed[-1].label == STUCK


def test_a_failed_instrument_makes_it_blind(monitor: Monitor) -> None:
    said(monitor, seconds(0, 300, **LEAKING))
    blind = monitor.update(reading(300.0, failed=("drum_level",)))
    assert blind is not None and blind.state is State.BLIND
    assert blind.reason == "failed instrument: drum_level"
    assert blind.label is None


def test_a_new_run_starts_from_nothing(monitor: Monitor) -> None:
    assert said(monitor, seconds(0, 300, **LEAKING))[-1].state is State.SUSPECTED
    fresh = monitor.update(reading(0.0, run_id=2))
    assert fresh is not None and fresh.state is State.STANDBY
    assert fresh.since_s is None


def test_time_that_runs_backwards_is_a_new_run(monitor: Monitor) -> None:
    said(monitor, seconds(0, 300))
    again = monitor.update(reading(5.0))
    assert again is not None and again.state is State.STANDBY


def test_a_hole_in_the_telemetry_starts_the_window_over(monitor: Monitor) -> None:
    said(monitor, seconds(0, 100))
    assert said(monitor, seconds(160, 161))[0].state is State.STANDBY


def test_a_repeated_moment_counts_once(monitor: Monitor) -> None:
    for _ in range(100):
        monitor.update(reading(7.0))
    assert said(monitor, seconds(8, 40))[-1].state is State.STANDBY


def test_a_moment_published_again_keeps_its_first_readings(monitor: Monitor) -> None:
    """The second message of a moment shows flows that have not reached the drum yet."""
    said(monitor, seconds(0, 100))
    surge = 10 * STEADY["feedwater_flow"]
    again = [reading(99.0, feedwater_flow=surge), *seconds(100, 160)]
    suspicions = [d.suspicion for d in said(monitor, again)]
    assert suspicions == [d.suspicion for d in said(Monitor(model()), seconds(0, 160))[-6:]]


def test_it_stands_by_where_the_model_has_never_been(monitor: Monitor) -> None:
    last = said(monitor, seconds(0, 200, backpressure=40.0e3))[-1]
    assert (last.state, last.reason) == (
        State.STANDBY,
        "the unit runs where the model has never been",
    )


class TestStarts:
    COLD_STEAM = {"steam_temp": RATED_STEAM_TEMP_K - 60.0}

    def reasons(self, monitor: Monitor, observations: Iterable[Observation]) -> list[str]:
        return list(dict.fromkeys(d.reason or d.state.value for d in said(monitor, observations)))

    def test_a_unit_found_on_load_is_judged_at_once(self, monitor: Monitor) -> None:
        assert said(monitor, seconds(0, 80))[-1].state is State.HEALTHY

    def test_a_start_is_waited_out(self, monitor: Monitor) -> None:
        settled = int(400 + SETTLING_S)
        reasons = self.reasons(
            monitor,
            [
                *seconds(0, 200, **OFF_LOAD),
                *seconds(200, 400, **self.COLD_STEAM),
                *seconds(400, settled + 200),
            ],
        )
        assert reasons == [
            "collecting the first minute of readings",
            "the unit is not on load",
            "the steam is not up to temperature yet",
            "the unit is settling after its start",
            "healthy",
        ]

    def test_an_instrument_that_reads_cold_does_not_keep_it_waiting_for_ever(
        self, monitor: Monitor
    ) -> None:
        said(monitor, seconds(0, 200, **OFF_LOAD))
        long_enough = int(300 + LONGEST_WARM_UP_S + SETTLING_S)
        last = said(monitor, seconds(200, long_enough, **self.COLD_STEAM))[-1]
        assert last.state is not State.STANDBY

    def test_a_trip_ends_the_finding(self, monitor: Monitor) -> None:
        said(monitor, seconds(0, 300, **LEAKING))
        tripped = said(monitor, seconds(300, 400, **OFF_LOAD))[-1]
        assert (tripped.state, tripped.reason) == (State.STANDBY, "the unit is not on load")


def test_the_threshold_decides_how_soon_it_speaks() -> None:
    faint = {"feedwater_flow": STEADY["feedwater_flow"] + 6.0}
    calm: DiagnosisModel = model(threshold=0.999)
    eager: DiagnosisModel = model(threshold=0.5)
    assert said(Monitor(calm), seconds(0, 300, **faint))[-1].state is State.HEALTHY
    assert said(Monitor(eager), seconds(0, 300, **faint))[-1].state is State.SUSPECTED
