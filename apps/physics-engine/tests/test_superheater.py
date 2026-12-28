"""The superheater: two masses of metal, the spray between them, and where heat goes.

The model once had no heat capacity: with little steam flowing its outlet jumped to the
furnace gas temperature within a step, or below saturation, and a restart after a trip
could trip the unit again. These tests hold the behaviour that replaced it.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from physics_engine import properties, steam_tables
from physics_engine.boiler import BoilerModel
from physics_engine.heat_exchanger import (
    SH_FINAL_METAL_HEAT_CAPACITY,
    SH_PRIMARY_METAL_HEAT_CAPACITY,
    AttemperatorSpray,
    SuperheaterModel,
    SuperheaterState,
)
from physics_engine.models import BoilerParameters
from physics_engine.operating_point import OperatingPoint, solve_operating_point
from physics_engine.plant import PlantSimulator
from physics_engine.scenarios import ScenarioName
from physics_engine.sensors import SensorId

DRUM_PA = 140.0e5
GAS_K = 1_330.0
RATED_GAS_FLOW = 270.0
FEEDWATER_J_KG = 632.0e3
NO_SPRAY = AttemperatorSpray(0.0, FEEDWATER_J_KG)


def at(
    steam_flow: float = 200.0,
    spray: AttemperatorSpray = NO_SPRAY,
    primary: float = 840.0,
    final: float = 811.0,
    gas_flow: float = RATED_GAS_FLOW,
    gas_temp: float = GAS_K,
    pressure: float = DRUM_PA,
) -> SuperheaterState:
    return SuperheaterModel().calculate(
        pressure_pa=pressure,
        steam_flow=steam_flow,
        spray=spray,
        primary_metal_temp=primary,
        final_metal_temp=final,
        flue_gas_temp_in=gas_temp,
        flue_gas_flow=gas_flow,
    )


class TestEnergy:
    @pytest.mark.parametrize("steam_flow", [0.0, 2.0, 60.0, 245.0])
    @pytest.mark.parametrize("spray_flow", [0.0, 9.0])
    @pytest.mark.parametrize("final", [450.0, 700.0, 900.0])
    def test_heat_goes_into_the_steam_or_the_metal_and_nowhere_else(
        self, steam_flow: float, spray_flow: float, final: float
    ) -> None:
        spray = AttemperatorSpray(spray_flow, FEEDWATER_J_KG)
        state = at(steam_flow=steam_flow, spray=spray, primary=500.0, final=final)
        into_metal = (
            state.primary_metal_rate * SH_PRIMARY_METAL_HEAT_CAPACITY
            + state.final_metal_rate * SH_FINAL_METAL_HEAT_CAPACITY
        )
        carried_out = (steam_flow + spray_flow) * state.main_steam_enthalpy
        carried_in = steam_flow * state.steam_enthalpy_in + spray_flow * spray.enthalpy
        assert into_metal == pytest.approx(
            state.heat_transferred + state.condensing_heat + carried_in - carried_out,
            abs=1.0,
        )

    def test_the_gas_loses_what_the_superheater_gains(self) -> None:
        state = at()
        gas_loss = (
            RATED_GAS_FLOW
            * 1_300.0
            * (state.flue_gas_temp_in - state.flue_gas_temp_out)
        )
        assert gas_loss == pytest.approx(state.heat_transferred)

    def test_settled_metal_stops_moving(self) -> None:
        spray = AttemperatorSpray(8.0, FEEDWATER_J_KG)
        primary, final = SuperheaterModel().settled_metal(
            DRUM_PA, 200.0, spray, GAS_K, RATED_GAS_FLOW
        )
        state = at(spray=spray, primary=primary, final=final)
        assert state.primary_metal_rate == pytest.approx(0.0, abs=1.0e-9)
        assert state.final_metal_rate == pytest.approx(0.0, abs=1.0e-9)
        assert primary > final > properties.saturation_temperature(DRUM_PA)

    def test_without_steam_the_metal_settles_at_saturation(self) -> None:
        settled = SuperheaterModel().settled_metal(
            DRUM_PA, 0.0, NO_SPRAY, GAS_K, RATED_GAS_FLOW
        )
        saturation = properties.saturation_temperature(DRUM_PA)
        assert settled == (saturation, saturation)


class TestInertia:
    def test_steam_leaves_each_stage_at_the_temperature_of_its_metal(self) -> None:
        state = at(primary=830.0, final=805.0)
        assert state.steam_temp_out == 830.0
        assert state.main_steam_temp == 805.0
        assert state.main_steam_enthalpy == pytest.approx(
            steam_tables.steam_enthalpy(805.0, DRUM_PA), rel=1.0e-3
        )

    def test_a_trickle_of_steam_does_not_jump_to_the_gas_temperature(self) -> None:
        # The defect: at 2 kg/s the outlet was the gas temperature within one step.
        state = at(steam_flow=2.0, primary=620.0, final=620.0)
        assert state.main_steam_temp == 620.0
        assert 0.0 < state.primary_metal_rate < 0.1  # K/s

    def test_steam_is_never_colder_than_saturation(self) -> None:
        saturation = properties.saturation_temperature(DRUM_PA)
        state = at(steam_flow=200.0, primary=450.0, final=450.0)
        assert state.steam_temp_out == saturation
        assert state.main_steam_temp == saturation

    def test_drum_steam_warms_metal_colder_than_saturation(self) -> None:
        state = at(steam_flow=0.0, primary=450.0, final=450.0)
        assert state.condensing_heat > 0.0
        assert state.primary_metal_rate > 1.0  # K/s
        assert state.final_metal_rate > 1.0  # K/s
        assert at(steam_flow=0.0).condensing_heat == 0.0

    def test_losing_the_spray_takes_minutes_to_reach_the_turbine(self) -> None:
        sprayed = solve_operating_point(300.0e6)
        dry = replace(sprayed.controls.copy(), spray_valve_command=0.0)
        model = BoilerModel(BoilerParameters())
        state = sprayed.boiler_state
        after = {}
        for second in range(1, 601):
            state = model.step(state, dry, dt=1.0)
            after[second] = state.main_steam_temp
        start = sprayed.boiler_state.main_steam_temp
        assert after[10] - start < 5.0
        assert after[600] - start > 20.0


class TestMeasurement:
    def test_main_steam_is_measured_before_the_governing_valve(self) -> None:
        # At part load the valve throttles the steam, which cools it: the attemperator
        # and the protection must see the steam the superheater made.
        snapshot = PlantSimulator(scenario=ScenarioName.PART_LOAD).snapshot
        measured = snapshot.measured(SensorId.STEAM_TEMP)
        assert measured == pytest.approx(snapshot.boiler.main_steam_temp)
        assert measured == pytest.approx(811.0, abs=0.2)
        assert snapshot.turbine.steam_temp_in < measured - 10.0


class TestOperatingPoints:
    @pytest.mark.parametrize("cooling_water_k", [276.15, 281.0, 286.0, 293.0, 300.0])
    def test_a_steady_point_exists_at_any_season(self, cooling_water_k: float) -> None:
        # At 286 K the rounded expansion once left the solver 0.1 MW from every solution.
        point: OperatingPoint = solve_operating_point(
            250.0e6, cooling_water_temp_k=cooling_water_k
        )
        assert point.balance.derivatives == pytest.approx((0.0,) * 7, abs=1.0)
        assert 0.0 < point.controls.fuel_valve_command < 1.0
