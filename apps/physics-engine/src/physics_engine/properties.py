"""
Fast water and steam properties for the live plant model.

`steam_tables` evaluates IAPWS-IF97 through the iapws package, which costs from a quarter of
a millisecond to more than one per call; one integration step of the plant needs dozens of
calls, so the live runtime could not run faster than real time. The plant takes its
properties from two tables instead, built once from IAPWS-IF97 and linearly interpolated:

    the saturation line    drum water, condenser and feedwater, plus a secant heat capacity
                           of superheated steam
    isobars of steam       temperature and entropy by enthalpy, from saturated liquid through
                           the wet region to superheated steam, for the turbine expansion

Between tabulated points every property is continuous, so the steady-state solver converges
and a slow transient moves the plant smoothly. `steam_tables` stays the exact reference the
tables are tested against.

Subcooled feedwater is represented by saturated liquid at the same temperature; at drum
pressure that understates enthalpy by about 1.5 %, well inside the model's accuracy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
from iapws import IAPWS97

T_TABLE_MIN_K: float = 275.0
T_TABLE_MAX_K: float = 645.0
T_TABLE_STEP_K: float = 0.5

# Superheated-steam secant heat capacity is taken between saturation and this design
# outlet temperature, which is what the superheater effectiveness-NTU model needs.
SUPERHEAT_REFERENCE_TEMP_K: float = 811.0

# Isobars of steam are spaced evenly in ln(P), in which saturation temperature, enthalpy and
# entropy are close to linear, from below the best condenser vacuum to just under the critical
# pressure the drum can reach.
STEAM_PRESSURE_MIN_PA: float = 2.0e3
STEAM_PRESSURE_MAX_PA: float = 21.5e6
STEAM_ISOBARS: int = 64

# Superheat above saturation at which each isobar is tabulated [K]: dense near saturation,
# where the heat capacity changes fast, and wide where steam is close to an ideal gas.
STEAM_SUPERHEAT_GRID_K: tuple[float, ...] = (
    *(2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0),
    *(100.0, 120.0, 140.0, 160.0, 180.0, 200.0, 220.0, 240.0, 260.0, 280.0, 300.0),
    *(340.0, 380.0, 420.0, 460.0, 500.0, 600.0, 700.0, 800.0, 1000.0, 1200.0),
)


@dataclass(frozen=True)
class _SaturationTable:
    temp_k: np.ndarray
    log_pressure: np.ndarray
    liquid_density: np.ndarray
    liquid_cp: np.ndarray
    liquid_enthalpy: np.ndarray
    vapor_enthalpy: np.ndarray
    superheat_cp: np.ndarray


@cache
def _table() -> _SaturationTable:
    temps = np.arange(T_TABLE_MIN_K, T_TABLE_MAX_K + T_TABLE_STEP_K / 2, T_TABLE_STEP_K)
    size = temps.size
    log_p = np.empty(size)
    rho_f = np.empty(size)
    cp_f = np.empty(size)
    h_f = np.empty(size)
    h_g = np.empty(size)
    cp_sh = np.empty(size)
    for i, temp in enumerate(temps):
        liquid = IAPWS97(T=float(temp), x=0.0)
        vapor = IAPWS97(T=float(temp), x=1.0)
        pressure_mpa = float(liquid.P)
        log_p[i] = math.log(pressure_mpa * 1.0e6)
        rho_f[i] = float(liquid.rho)
        cp_f[i] = float(liquid.cp) * 1000.0
        h_f[i] = float(liquid.h) * 1000.0
        h_g[i] = float(vapor.h) * 1000.0
        superheated = IAPWS97(T=SUPERHEAT_REFERENCE_TEMP_K, P=pressure_mpa)
        cp_sh[i] = (float(superheated.h) * 1000.0 - h_g[i]) / (
            SUPERHEAT_REFERENCE_TEMP_K - float(temp)
        )
    return _SaturationTable(
        temp_k=temps,
        log_pressure=log_p,
        liquid_density=rho_f,
        liquid_cp=cp_f,
        liquid_enthalpy=h_f,
        vapor_enthalpy=h_g,
        superheat_cp=cp_sh,
    )


@dataclass(frozen=True)
class Isobar:
    """Steam at one pressure: saturated liquid, saturated vapour, then rising superheat.

    In the wet region temperature is constant and dh = T ds, so the straight line between
    the two saturated points is exact there. Every lookup reads the same polyline, so a
    temperature turned into an enthalpy and back is the same temperature.
    """

    enthalpy: np.ndarray
    entropy: np.ndarray
    temp_k: np.ndarray

    def temperature_at(self, enthalpy: float) -> float:
        """Temperature [K] at an enthalpy [J/kg]."""
        return float(np.interp(enthalpy, self.enthalpy, self.temp_k))

    def entropy_at(self, enthalpy: float) -> float:
        """Specific entropy [J/(kg·K)] at an enthalpy [J/kg]."""
        return float(np.interp(enthalpy, self.enthalpy, self.entropy))

    def enthalpy_at_entropy(self, entropy: float) -> float:
        """Enthalpy [J/kg] at an entropy [J/(kg·K)]: the end of a lossless expansion."""
        return float(np.interp(entropy, self.entropy, self.enthalpy))

    def enthalpy_of_vapor(self, temp_k: float) -> float:
        """Enthalpy [J/kg] of dry steam at a temperature [K], at saturation at the least."""
        return float(np.interp(temp_k, self.temp_k[1:], self.enthalpy[1:]))


_LOG_PRESSURE_MIN: float = math.log(STEAM_PRESSURE_MIN_PA)
_LOG_PRESSURE_STEP: float = (math.log(STEAM_PRESSURE_MAX_PA) - _LOG_PRESSURE_MIN) / (
    STEAM_ISOBARS - 1
)


@cache
def _isobars() -> tuple[Isobar, ...]:
    return tuple(
        _exact_isobar(math.exp(_LOG_PRESSURE_MIN + _LOG_PRESSURE_STEP * index))
        for index in range(STEAM_ISOBARS)
    )


def _exact_isobar(pressure_pa: float) -> Isobar:
    pressure_mpa = pressure_pa / 1.0e6
    liquid = IAPWS97(P=pressure_mpa, x=0.0)
    vapor = IAPWS97(P=pressure_mpa, x=1.0)
    superheated = [
        IAPWS97(T=float(vapor.T) + superheat, P=pressure_mpa)
        for superheat in STEAM_SUPERHEAT_GRID_K
    ]
    states = [liquid, vapor, *superheated]
    return Isobar(
        enthalpy=np.array([float(state.h) * 1000.0 for state in states]),
        entropy=np.array([float(state.s) * 1000.0 for state in states]),
        temp_k=np.array([float(state.T) for state in states]),
    )


def warm_up() -> None:
    """Build the tables now instead of on the first integration step."""
    _table()
    _isobars()


def _clamp_temp(temp_k: float) -> float:
    return min(max(temp_k, T_TABLE_MIN_K), T_TABLE_MAX_K)


def _at_temp(values: np.ndarray, temp_k: float) -> float:
    table = _table()
    return float(np.interp(_clamp_temp(temp_k), table.temp_k, values))


def saturation_pressure(temp_k: float) -> float:
    """Saturation pressure [Pa] at a temperature [K]."""
    return math.exp(_at_temp(_table().log_pressure, temp_k))


def saturation_temperature(pressure_pa: float) -> float:
    """Saturation temperature [K] at a pressure [Pa]."""
    table = _table()
    log_p = math.log(max(pressure_pa, 1.0))
    return float(np.interp(log_p, table.log_pressure, table.temp_k))


def liquid_density(temp_k: float) -> float:
    """Density of saturated liquid water [kg/m³] at a temperature [K]."""
    return _at_temp(_table().liquid_density, temp_k)


def liquid_cp(temp_k: float) -> float:
    """Isobaric heat capacity of saturated liquid water [J/(kg·K)]."""
    return _at_temp(_table().liquid_cp, temp_k)


def liquid_enthalpy(temp_k: float) -> float:
    """Specific enthalpy of saturated liquid water [J/kg] at a temperature [K]."""
    return _at_temp(_table().liquid_enthalpy, temp_k)


def vapor_enthalpy_at_pressure(pressure_pa: float) -> float:
    """Specific enthalpy of saturated steam [J/kg] at a pressure [Pa]."""
    return _at_temp(_table().vapor_enthalpy, saturation_temperature(pressure_pa))


def liquid_enthalpy_at_pressure(pressure_pa: float) -> float:
    """Specific enthalpy of saturated liquid [J/kg] at a pressure [Pa]."""
    return _at_temp(_table().liquid_enthalpy, saturation_temperature(pressure_pa))


def superheat_cp(pressure_pa: float) -> float:
    """Secant heat capacity of steam [J/(kg·K)] from saturation to the design outlet."""
    return _at_temp(_table().superheat_cp, saturation_temperature(pressure_pa))


def isobar(pressure_pa: float) -> Isobar:
    """Steam at a pressure [Pa]: the two nearest tabulated isobars, blended in ln(P).

    Isobars are tabulated at the same superheats above saturation, so the blend follows the
    saturation line instead of cutting across it.
    """
    log_p = math.log(max(pressure_pa, STEAM_PRESSURE_MIN_PA))
    position = min(
        (log_p - _LOG_PRESSURE_MIN) / _LOG_PRESSURE_STEP, STEAM_ISOBARS - 1.0
    )
    index = min(int(position), STEAM_ISOBARS - 2)
    weight = position - index
    lower, upper = _isobars()[index], _isobars()[index + 1]
    return Isobar(
        enthalpy=lower.enthalpy + (upper.enthalpy - lower.enthalpy) * weight,
        entropy=lower.entropy + (upper.entropy - lower.entropy) * weight,
        temp_k=lower.temp_k + (upper.temp_k - lower.temp_k) * weight,
    )
