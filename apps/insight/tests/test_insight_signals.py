"""The physics behind the signals: a consistent unit gives zeros, a disagreement its size."""

from __future__ import annotations

import numpy as np
import pytest
from insight.observation import CHANNELS
from insight.signals import (
    FEEDWATER_CAPACITY_KG_S,
    RATED_STEAM_KG_S,
    SIGNAL_NAMES,
    SIGNALS,
    as_matrix,
    operating_point,
    saturation_temp,
    signals,
)
from insight.windows import MOTION, summarize
from insight_harness import STEADY, reading, seconds

BALANCES = (
    "fuel_flow_vs_valve",
    "feedwater_flow_vs_valve",
    "steam_flow_vs_valve",
    "fuel_valve_vs_command",
    "feedwater_valve_vs_command",
    "steam_valve_vs_command",
    "spray_valve_vs_command",
    "drum_water_balance",
    "water_temp_vs_pressure",
)


def of(**changes: float) -> dict[str, float]:
    row = signals(as_matrix([reading(0.0, **changes).values]))[0]
    return dict(zip(SIGNAL_NAMES, map(float, row), strict=True))


def test_the_readings_of_a_consistent_unit_agree() -> None:
    steady = of()
    for name in BALANCES:
        assert steady[name] == pytest.approx(0.0, abs=1e-9), name


@pytest.mark.parametrize(
    ("pressure_pa", "temperature_k"),
    # IAPWS-IF97, table 36: the published check values of the backward equation.
    [(0.1e6, 372.755919), (1.0e6, 453.035632), (10.0e6, 584.149488)],
)
def test_boiling_follows_the_published_check_values(
    pressure_pa: float, temperature_k: float
) -> None:
    assert saturation_temp(np.array([pressure_pa]))[0] == pytest.approx(temperature_k, abs=1e-5)


def test_a_standing_unit_does_not_break_the_equation() -> None:
    assert np.isfinite(saturation_temp(np.array([0.0, -5.0]))).all()


def test_a_flow_below_its_valve_position_shows_as_its_share_of_the_capacity() -> None:
    lost = of(feedwater_flow=STEADY["feedwater_flow"] - 0.1 * FEEDWATER_CAPACITY_KG_S)
    assert lost["feedwater_flow_vs_valve"] == pytest.approx(-0.1)
    assert lost["drum_water_balance"] == pytest.approx(
        -0.1 * FEEDWATER_CAPACITY_KG_S / RATED_STEAM_KG_S
    )


def test_a_stuck_valve_shows_against_its_command() -> None:
    assert of(steam_position=0.5, steam_command=0.7)["steam_valve_vs_command"] == pytest.approx(
        -0.2
    )


def test_the_operating_point_is_measured_from_rated() -> None:
    point = operating_point(as_matrix([reading(0.0, steam_temp=801.0).values]))[0]
    assert point == pytest.approx([0.85, 1.0, 1.0, -10.0])


def test_a_new_steam_temperature_target_is_no_signal() -> None:
    """What an engineer may set is where the unit runs, not what is wrong with it."""
    assert of(steam_temp=790.0) == of()


def test_every_signal_can_say_both_of_its_sides() -> None:
    assert len(set(SIGNAL_NAMES)) == len(SIGNALS)
    for signal in SIGNALS:
        assert signal.high and signal.low and signal.high != signal.low


class TestWindow:
    def window(self, **ramps: float):
        """A minute in which the named channels rise by the given amount per second."""
        rows = [
            reading(second, **{name: STEADY[name] + rate * second for name, rate in ramps.items()})
            for second in range(60)
        ]
        return summarize(
            np.array([row.time_s for row in rows]), as_matrix([row.values for row in rows])
        )

    def balance(self, window) -> float:
        return float(window.signals[SIGNAL_NAMES.index("drum_water_balance")])

    def test_a_steady_minute_does_not_move(self) -> None:
        window = self.window()
        assert window.motion == pytest.approx(np.zeros(len(MOTION)), abs=1e-9)
        assert self.balance(window) == pytest.approx(0.0, abs=1e-9)

    def test_water_that_raises_the_level_is_not_lost(self) -> None:
        """1 mm/s of level in this drum is 3.7 kg/s of water."""
        fed = STEADY["feedwater_flow"] + 3.7
        rows = list(seconds(0, 60, feedwater_flow=fed))
        rising = [
            reading(row.time_s, feedwater_flow=fed, drum_level=4.8 + 0.001 * row.time_s)
            for row in rows
        ]
        flat, risen = (
            summarize(np.array([r.time_s for r in rs]), as_matrix([r.values for r in rs]))
            for rs in (rows, rising)
        )
        assert self.balance(flat) == pytest.approx(3.7 / RATED_STEAM_KG_S)
        assert self.balance(risen) == pytest.approx(0.0, abs=1e-9)

    def test_the_balance_holds_whatever_happens_within_the_minute(self) -> None:
        """Water comes in for twenty seconds only; a plain mean would miss a part of it."""
        extra, level, rows = 37.0, 4.8, []
        for second in range(60):
            fed = STEADY["feedwater_flow"] + (extra if 30 <= second < 50 else 0.0)
            level += (fed - STEADY["steam_flow"]) / 3700.0
            rows.append(reading(float(second), feedwater_flow=fed, drum_level=level))
        window = summarize(np.array([r.time_s for r in rows]), as_matrix([r.values for r in rows]))
        assert self.balance(window) == pytest.approx(0.0, abs=1e-9)

    def test_motion_is_the_change_over_one_window(self) -> None:
        motion = self.window(electrical_power=1.0e6).motion
        assert motion[MOTION.index("power")] == pytest.approx(60.0 / 300.0)

    def test_a_trip_shows_in_the_lowest_load_at_once(self) -> None:
        rows = [*seconds(0, 57), *seconds(57, 60, steam_flow=10.0)]
        window = summarize(np.array([r.time_s for r in rows]), as_matrix([r.values for r in rows]))
        assert window.point[0] > 0.7
        assert window.least_steam == pytest.approx(10.0 / RATED_STEAM_KG_S)

    def test_uneven_telemetry_gives_the_same_answer(self) -> None:
        """At high simulation speed steps are skipped, and not evenly."""
        times = np.array([float(t) for t in range(60) if t % 3 or t % 7 == 0])
        rows = as_matrix(
            [reading(t, drum_pressure=STEADY["drum_pressure"] + 1.0e3 * t).values for t in times]
        )
        pressure = MOTION.index("pressure")
        whole = self.window(drum_pressure=1.0e3).motion[pressure]
        assert summarize(times, rows).motion[pressure] == pytest.approx(whole)


def test_the_channels_have_unique_names() -> None:
    assert len(set(CHANNELS)) == len(CHANNELS) == 18
