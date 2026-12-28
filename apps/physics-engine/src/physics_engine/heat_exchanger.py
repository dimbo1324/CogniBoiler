"""
Convective heat exchangers in the flue gas path of the drum boiler.

Flue gas leaves the furnace and crosses, in order of falling temperature:

    Superheater:
        Heats saturated steam from the drum to superheated conditions.

    Evaporator bank:
        Convective boiler tubes that raise more steam from drum water.

    Economizer:
        Preheats feedwater before it enters the drum, recovering residual heat
        before the gas reaches the stack.

Heat transfer method: effectiveness-NTU. Every exchanger conserves energy exactly: the
gas loses what the water or steam gains. The design surfaces come from the rated heat
balance of the 300 MW unit (furnace exit 1 400 K, bank exit ~690 K, stack ~443 K).

The superheater alone also stores heat: its tubes, the outlet header and the main steam
line are hundreds of tonnes of steel at steam temperature, and with little steam flowing
they decide how fast that temperature can move. The attemperator sprays between its two
stages, so the metal is two masses, one before the spray and one after it. Steam leaves
each at the temperature of its metal; what the gas gives and the steam does not take warms
the metal, so nothing is lost in between.
"""

import math
from dataclasses import dataclass

from physics_engine import properties
from physics_engine.constants import FLUE_GAS_CP

# ─── Heat exchanger design constants ─────────────────────────────────────────

# Superheater: ~213 MW at rated load, steam 610 K -> ~855 K before spray.
SH_HEAT_TRANSFER_AREA: float = 4_000.0  # m²
SH_OVERALL_HTC: float = 130.0  # W/(m²·K)

# Superheater metal: 4 000 m² of tube at a 6 mm wall is ~190 t of steel, the outlet header
# and the main steam line add ~65 t, at 600 J/(kg·K). The spray enters after the primary
# stage, 60 % of the tubes; the final stage, the header and the line lie behind it. At
# rated flow either mass follows the steam with a time constant of about 100 s, and
# proportionally slower with less steam.
SH_PRIMARY_METAL_HEAT_CAPACITY: float = 6.8e7  # J/K
SH_FINAL_METAL_HEAT_CAPACITY: float = 8.5e7  # J/K

# Steam condenses on metal colder than saturation, which warms a cold superheater along
# with the drum: about 1 kW/(m²·K) of tube, a modest film coefficient, gives either mass a
# lag of some 30 s behind a saturation temperature that moves by a few kelvin a minute.
SH_CONDENSING_CONDUCTANCE: float = 2.5e6  # W/K, each mass

# Evaporator bank: ~90 MW at rated load, gas ~900 K -> ~690 K.
BANK_HEAT_TRANSFER_AREA: float = 6_000.0  # m²
BANK_OVERALL_HTC: float = 91.0  # W/(m²·K)

# Economizer: ~105 MW at rated load, feedwater 423 K -> ~522 K (finned tubes).
ECO_HEAT_TRANSFER_AREA: float = 25_000.0  # m²
ECO_OVERALL_HTC: float = 60.0  # W/(m²·K)

# Feedwater leaving the economizer stays this far below saturation (no steaming).
ECO_SUBCOOLING_MARGIN: float = 10.0  # K


# Above this ratio of capacity rates the general formula divides nearly nothing by nearly
# nothing, and the exact limit for equal rates is used instead.
BALANCED_CAPACITY_RATIO: float = 0.999


def counterflow_effectiveness(ua: float, c_a: float, c_b: float) -> float:
    """Effectiveness of a counterflow exchanger with conductance `ua` [W/K]."""
    c_min = min(c_a, c_b)
    c_max = max(c_a, c_b)
    if c_min <= 0.0:
        return 0.0
    ntu = ua / c_min
    ratio = c_min / c_max
    if ratio > BALANCED_CAPACITY_RATIO:
        return ntu / (1.0 + ntu)
    decay = math.exp(-ntu * (1.0 - ratio))
    return (1.0 - decay) / (1.0 - ratio * decay)


@dataclass(frozen=True)
class AttemperatorSpray:
    """Water sprayed into the steam between the two stages of the superheater."""

    flow: float  # kg/s
    enthalpy: float  # J/kg


@dataclass
class SuperheaterState:
    """
    Operating state of the superheater at a given time step.

    Tracks the steam before and after the spray, the heat the flue gas gives, and how fast
    the metal of each stage warms.
    """

    steam_temp_in: float  # K    — saturated steam temperature entering
    steam_temp_out: float  # K   — superheated steam temperature before the spray
    steam_enthalpy_in: float  # J/kg — specific enthalpy of steam entering
    steam_enthalpy_out: float  # J/kg — specific enthalpy of steam before the spray
    main_steam_temp: float  # K  — steam temperature after the spray and the final metal
    main_steam_enthalpy: float  # J/kg — specific enthalpy of the main steam
    flue_gas_temp_in: float  # K  — flue gas temperature entering superheater
    flue_gas_temp_out: float  # K — flue gas temperature leaving superheater
    heat_transferred: float  # W  — heat given by the flue gas
    condensing_heat: float  # W   — heat of drum steam condensing on colder metal
    primary_metal_rate: float  # K/s — warming of the metal before the spray
    final_metal_rate: float  # K/s — warming of the metal after the spray


@dataclass
class EvaporatorBankState:
    """Operating state of the convective evaporator bank."""

    flue_gas_temp_in: float  # K
    flue_gas_temp_out: float  # K
    heat_transferred: float  # W — heat raising steam from drum water


@dataclass
class EconomizerState:
    """
    Operating state of the economizer at a given time step.

    Tracks feedwater conditions and residual flue gas heat recovery.
    """

    water_temp_in: float  # K   — feedwater temperature entering economizer
    water_temp_out: float  # K  — feedwater temperature leaving (-> drum)
    flue_gas_temp_in: float  # K  — flue gas temperature entering economizer
    flue_gas_temp_out: float  # K — flue gas temperature leaving (stack)
    heat_transferred: float  # W  — heat actually transferred (energy-balanced)
    water_enthalpy_gain: float  # J/kg — enthalpy gain per kg of feedwater


class SuperheaterModel:
    """
    Superheater heat exchanger model.

    Takes saturated steam from the boiler drum and superheats it
    using the flue gas leaving the furnace — the hottest exchanger in the gas path.

    Without steam flow the gas gives the metal no heat: the start-up vent that keeps the
    tubes cooled on a real unit is not modelled, so the metal simply keeps its temperature.

    Key output: main_steam_enthalpy — the state of the steam at the governing valve.
    """

    def __init__(
        self,
        area: float = SH_HEAT_TRANSFER_AREA,
        htc: float = SH_OVERALL_HTC,
    ) -> None:
        self.area = area
        self.htc = htc
        self.ua = area * htc  # W/K — overall conductance

    def calculate(
        self,
        pressure_pa: float,
        steam_flow: float,
        spray: AttemperatorSpray,
        primary_metal_temp: float,
        final_metal_temp: float,
        flue_gas_temp_in: float,
        flue_gas_flow: float,
        cp_flue_gas: float = FLUE_GAS_CP,
    ) -> SuperheaterState:
        """
        Calculate superheater performance at given operating conditions.

        Args:
            pressure_pa: Steam drum pressure [Pa].
            steam_flow: Steam mass flow from the drum [kg/s].
            spray: Attemperator water mixed in between the stages.
            primary_metal_temp: Metal temperature before the spray [K].
            final_metal_temp: Metal temperature after the spray [K].
            flue_gas_temp_in: Flue gas temperature entering superheater [K].
            flue_gas_flow: Flue gas mass flow [kg/s].
            cp_flue_gas: Specific heat of flue gas [J/(kg·K)].

        Returns:
            SuperheaterState with all calculated temperatures and heat transfer.
        """
        t_sat = properties.saturation_temperature(pressure_pa)
        cp_steam = properties.superheat_cp(pressure_pa)
        h_steam_in = properties.vapor_enthalpy_at_pressure(pressure_pa)
        c_steam = max(steam_flow, 0.0) * cp_steam
        c_gas = max(flue_gas_flow, 0.0) * cp_flue_gas

        q_gas = self._heat_from_gas(c_steam, c_gas, flue_gas_temp_in - t_sat)
        steam_temp_out = max(primary_metal_temp, t_sat)
        heat_to_steam = c_steam * (steam_temp_out - t_sat)
        h_steam_out = h_steam_in + cp_steam * (steam_temp_out - t_sat)

        main_steam_temp = max(final_metal_temp, t_sat)
        h_main = properties.isobar(pressure_pa).enthalpy_of_vapor(main_steam_temp)
        heat_to_final_metal = max(steam_flow, 0.0) * (h_steam_out - h_main) + (
            spray.flow * (spray.enthalpy - h_main)
        )

        condensing_primary = SH_CONDENSING_CONDUCTANCE * max(t_sat - primary_metal_temp, 0.0)
        condensing_final = SH_CONDENSING_CONDUCTANCE * max(t_sat - final_metal_temp, 0.0)

        return SuperheaterState(
            steam_temp_in=t_sat,
            steam_temp_out=steam_temp_out,
            steam_enthalpy_in=h_steam_in,
            steam_enthalpy_out=h_steam_out,
            main_steam_temp=main_steam_temp,
            main_steam_enthalpy=h_main,
            flue_gas_temp_in=flue_gas_temp_in,
            flue_gas_temp_out=(
                flue_gas_temp_in - q_gas / c_gas if c_gas > 0.0 else flue_gas_temp_in
            ),
            heat_transferred=q_gas,
            condensing_heat=condensing_primary + condensing_final,
            primary_metal_rate=(q_gas - heat_to_steam + condensing_primary)
            / SH_PRIMARY_METAL_HEAT_CAPACITY,
            final_metal_rate=(heat_to_final_metal + condensing_final)
            / SH_FINAL_METAL_HEAT_CAPACITY,
        )

    def settled_metal(
        self,
        pressure_pa: float,
        steam_flow: float,
        spray: AttemperatorSpray,
        flue_gas_temp_in: float,
        flue_gas_flow: float,
        cp_flue_gas: float = FLUE_GAS_CP,
    ) -> tuple[float, float]:
        """Metal temperatures [K] before and after the spray once neither moves."""
        t_sat = properties.saturation_temperature(pressure_pa)
        if steam_flow <= 0.0:
            return t_sat, t_sat
        c_steam = steam_flow * properties.superheat_cp(pressure_pa)
        q_gas = self._heat_from_gas(c_steam, flue_gas_flow * cp_flue_gas, flue_gas_temp_in - t_sat)
        mixed_enthalpy = (
            steam_flow * properties.vapor_enthalpy_at_pressure(pressure_pa)
            + q_gas
            + spray.flow * spray.enthalpy
        ) / (steam_flow + spray.flow)
        return (
            t_sat + q_gas / c_steam,
            properties.isobar(pressure_pa).temperature_at(mixed_enthalpy),
        )

    def _heat_from_gas(self, c_steam: float, c_gas: float, temp_difference: float) -> float:
        if c_steam <= 0.0 or c_gas <= 0.0 or temp_difference <= 0.0:
            return 0.0
        effectiveness = counterflow_effectiveness(self.ua, c_steam, c_gas)
        return effectiveness * min(c_steam, c_gas) * temp_difference


class EvaporatorBankModel:
    """
    Convective evaporator bank between the superheater and the economizer.

    The water side boils at saturation temperature, so its capacity rate is unbounded
    and the effectiveness reduces to 1 − exp(−NTU).
    """

    def __init__(
        self,
        area: float = BANK_HEAT_TRANSFER_AREA,
        htc: float = BANK_OVERALL_HTC,
    ) -> None:
        self.ua = area * htc  # W/K

    def calculate(
        self,
        saturation_temp: float,
        flue_gas_temp_in: float,
        flue_gas_flow: float,
        cp_flue_gas: float = FLUE_GAS_CP,
    ) -> EvaporatorBankState:
        """Heat raised into the drum circuit and the gas temperature leaving."""
        c_gas = flue_gas_flow * cp_flue_gas
        if c_gas <= 0.0 or flue_gas_temp_in <= saturation_temp:
            return EvaporatorBankState(flue_gas_temp_in, flue_gas_temp_in, 0.0)
        effectiveness = 1.0 - math.exp(-self.ua / c_gas)
        q_actual = effectiveness * c_gas * (flue_gas_temp_in - saturation_temp)
        return EvaporatorBankState(
            flue_gas_temp_in=flue_gas_temp_in,
            flue_gas_temp_out=flue_gas_temp_in - q_actual / c_gas,
            heat_transferred=q_actual,
        )


class EconomizerModel:
    """
    Economizer (feedwater preheater) heat exchanger model.

    Recovers residual heat from flue gas leaving the evaporator bank
    and uses it to preheat feedwater before it enters the drum.

    Energy balance is strictly enforced: if the subcooling limit clamps
    the water outlet temperature, q_actual and t_gas_out are recalculated
    from the clamped delta — no energy disappears into a 'black hole'.
    """

    def __init__(
        self,
        area: float = ECO_HEAT_TRANSFER_AREA,
        htc: float = ECO_OVERALL_HTC,
    ) -> None:
        self.area = area
        self.htc = htc
        self.ua = area * htc  # W/K

    def calculate(
        self,
        feedwater_flow: float,
        feedwater_temp_in: float,
        pressure_pa: float,
        flue_gas_temp_in: float,
        flue_gas_flow: float,
        cp_flue_gas: float = FLUE_GAS_CP,
    ) -> EconomizerState:
        """
        Calculate economizer performance at given operating conditions.

        Energy balance is always consistent: q_water_absorbed == q_gas_released,
        and `water_enthalpy_gain` is exactly q_actual per kg of feedwater.

        Args:
            feedwater_flow: Feedwater mass flow [kg/s].
            feedwater_temp_in: Feedwater inlet temperature [K].
            pressure_pa: Drum pressure [Pa] — used to find saturation temp.
            flue_gas_temp_in: Flue gas temperature entering economizer [K].
            flue_gas_flow: Flue gas mass flow [kg/s].
            cp_flue_gas: Specific heat of flue gas [J/(kg·K)].

        Returns:
            EconomizerState with energy-balanced temperatures and heat transfer.
        """
        if feedwater_flow <= 0.0 or flue_gas_flow <= 0.0 or flue_gas_temp_in <= feedwater_temp_in:
            return EconomizerState(
                water_temp_in=feedwater_temp_in,
                water_temp_out=feedwater_temp_in,
                flue_gas_temp_in=flue_gas_temp_in,
                flue_gas_temp_out=flue_gas_temp_in,
                heat_transferred=0.0,
                water_enthalpy_gain=0.0,
            )

        # Feedwater must not reach saturation inside the economizer (steaming).
        t_sat = properties.saturation_temperature(pressure_pa)
        t_water_max = max(t_sat - ECO_SUBCOOLING_MARGIN, feedwater_temp_in)

        cp_water = properties.liquid_cp(0.5 * (feedwater_temp_in + t_water_max))
        c_water = feedwater_flow * cp_water
        c_gas = flue_gas_flow * cp_flue_gas

        effectiveness = counterflow_effectiveness(self.ua, c_water, c_gas)
        q_actual = effectiveness * min(c_water, c_gas) * (flue_gas_temp_in - feedwater_temp_in)
        t_water_out = feedwater_temp_in + q_actual / c_water

        if t_water_out > t_water_max:
            t_water_out = t_water_max
            q_actual = c_water * (t_water_out - feedwater_temp_in)

        return EconomizerState(
            water_temp_in=feedwater_temp_in,
            water_temp_out=t_water_out,
            flue_gas_temp_in=flue_gas_temp_in,
            flue_gas_temp_out=flue_gas_temp_in - q_actual / c_gas,
            heat_transferred=q_actual,
            water_enthalpy_gain=q_actual / feedwater_flow,
        )
