"""From readings to signals: what the instruments say about each other.

A unit has more instruments than it has freedoms, so its readings must agree. The flow
through a valve follows from its position, the water in the drum from what comes in and goes
out, the temperature of boiling water from its pressure. Every signal here is such a
comparison, or a quantity a healthy unit keeps at a known value for its load. A fault shows as
a disagreement long before any reading leaves its limits.

The constants are the unit's design data, the same the PLC is configured with.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from insight.observation import CHANNELS

type Matrix = NDArray[np.float64]

FUEL_CAPACITY_KG_S = 25.0
FEEDWATER_CAPACITY_KG_S = 380.0
SPRAY_CAPACITY_KG_S = 30.0
# Spray beyond this share of the steam would not evaporate; the valve body limits it.
SPRAY_LIMIT = 0.15
# Steam through the fully open turbine valve at nominal drum pressure: choked, so the flow is
# proportional to opening and pressure.
STEAM_CAPACITY_KG_S = 290.0
NOMINAL_PRESSURE_PA = 140.0e5
RATED_STEAM_KG_S = 245.0
RATED_POWER_W = 300.0e6
RATED_STEAM_TEMP_K = 811.0
RATED_BACKPRESSURE_PA = 5.0e3
# Water a metre of drum level holds: 6 m² of cross-section at the density of boiling water.
DRUM_WATER_KG_PER_M = 3700.0

_COLUMN = {name: index for index, name in enumerate(CHANNELS)}


@dataclass(frozen=True, slots=True)
class Signal:
    """One comparison, and how to say in words that it is off."""

    name: str
    high: str
    low: str


SIGNALS: tuple[Signal, ...] = (
    Signal(
        "fuel_flow_vs_valve",
        "fuel flow is higher than its valve position gives",
        "fuel flow is lower than its valve position gives",
    ),
    Signal(
        "feedwater_flow_vs_valve",
        "feedwater flow is higher than its valve position gives",
        "feedwater flow is lower than its valve position gives",
    ),
    Signal(
        "steam_flow_vs_valve",
        "steam flow is higher than the turbine valve and drum pressure give",
        "steam flow is lower than the turbine valve and drum pressure give",
    ),
    Signal(
        "fuel_valve_vs_command",
        "the fuel valve stands wider open than commanded",
        "the fuel valve stands further closed than commanded",
    ),
    Signal(
        "feedwater_valve_vs_command",
        "the feedwater valve stands wider open than commanded",
        "the feedwater valve stands further closed than commanded",
    ),
    Signal(
        "steam_valve_vs_command",
        "the turbine valve stands wider open than commanded",
        "the turbine valve stands further closed than commanded",
    ),
    Signal(
        "spray_valve_vs_command",
        "the spray valve stands wider open than commanded",
        "the spray valve stands further closed than commanded",
    ),
    Signal(
        "drum_water_balance",
        "more water enters the drum than leaves it as steam",
        "less water enters the drum than leaves it as steam",
    ),
    Signal(
        "water_temp_vs_pressure",
        "drum water reads hotter than boiling water at this pressure",
        "drum water reads colder than boiling water at this pressure",
    ),
    Signal(
        "fuel_for_load",
        "the unit burns more fuel than a healthy one at this load",
        "the unit burns less fuel than a healthy one at this load",
    ),
    Signal(
        "power_from_steam",
        "the generator gives more power than this steam flow yields",
        "the generator gives less power than this steam flow yields",
    ),
    Signal(
        "furnace_temp_for_load",
        "furnace gas is hotter than usual at this load",
        "furnace gas is colder than usual at this load",
    ),
    Signal(
        "spray_use",
        "the attemperator sprays more than usual at this load",
        "the attemperator sprays less than usual at this load",
    ),
)
SIGNAL_NAMES: tuple[str, ...] = tuple(signal.name for signal in SIGNALS)

# What a healthy value depends on: how much steam, how hot, at what pressure, against what
# vacuum. All of it is the operator's choice or the weather's, and no fault by itself.
OPERATING_POINT: tuple[str, ...] = ("steam_load", "pressure", "backpressure", "steam_temp")

# IAPWS-IF97 region 4, the backward equation for saturation temperature.
_REGION4 = (
    0.11670521452767e4,
    -0.72421316703206e6,
    -0.17073846940092e2,
    0.12020824702470e5,
    -0.32325550322333e7,
    0.14915108613530e2,
    -0.48232657361591e4,
    0.40511340542057e6,
    -0.23855557567849,
    0.65017534844798e3,
)
# Below this the unit is standing; the equation starts at the triple point.
_MIN_PRESSURE_PA = 1.0e3


def saturation_temp(pressure_pa: Matrix) -> Matrix:
    """Temperature of boiling water [K] at a pressure [Pa], by IAPWS-IF97."""
    n1, n2, n3, n4, n5, n6, n7, n8, n9, n10 = _REGION4
    beta = (np.maximum(pressure_pa, _MIN_PRESSURE_PA) / 1.0e6) ** 0.25
    e = beta * beta + n3 * beta + n6
    f = n1 * beta * beta + n4 * beta + n7
    g = n2 * beta * beta + n5 * beta + n8
    d = 2.0 * g / (-f - np.sqrt(f * f - 4.0 * e * g))
    half = n10 + d
    return np.asarray((half - np.sqrt(half * half - 4.0 * (n9 + n10 * d))) / 2.0)


def signals(rows: Matrix) -> Matrix:
    """The signals of every observation, one row per moment in the order of `SIGNALS`."""

    def column(name: str) -> Matrix:
        return np.asarray(rows[:, _COLUMN[name]])

    steam, feedwater = column("steam_flow"), column("feedwater_flow")
    pressure = column("drum_pressure")
    spray = np.minimum(column("spray_position") * SPRAY_CAPACITY_KG_S, SPRAY_LIMIT * steam)
    through_valve = STEAM_CAPACITY_KG_S * column("steam_position") * pressure / NOMINAL_PRESSURE_PA
    return np.stack(
        [
            column("fuel_flow") / FUEL_CAPACITY_KG_S - column("fuel_position"),
            feedwater / FEEDWATER_CAPACITY_KG_S - column("feedwater_position"),
            (steam - through_valve) / STEAM_CAPACITY_KG_S,
            column("fuel_position") - column("fuel_command"),
            column("feedwater_position") - column("feedwater_command"),
            column("steam_position") - column("steam_command"),
            column("spray_position") - column("spray_command"),
            (feedwater - (steam - spray)) / RATED_STEAM_KG_S,
            column("drum_water_temp") - saturation_temp(pressure),
            column("fuel_flow") / FUEL_CAPACITY_KG_S,
            column("electrical_power") / RATED_POWER_W,
            column("furnace_gas_temp"),
            column("spray_position"),
        ],
        axis=1,
    )


def operating_point(rows: Matrix) -> Matrix:
    """The operating point of every observation, in the order of `OPERATING_POINT`.

    Fractions of rated, and for the main steam temperature the distance from rated in K.
    """
    return np.stack(
        [
            rows[:, _COLUMN["steam_flow"]] / RATED_STEAM_KG_S,
            rows[:, _COLUMN["drum_pressure"]] / NOMINAL_PRESSURE_PA,
            rows[:, _COLUMN["backpressure"]] / RATED_BACKPRESSURE_PA,
            rows[:, _COLUMN["steam_temp"]] - RATED_STEAM_TEMP_K,
        ],
        axis=1,
    )


def as_matrix(rows: Sequence[Sequence[float]]) -> Matrix:
    """Observations' values as the matrix the functions above take."""
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(CHANNELS))
