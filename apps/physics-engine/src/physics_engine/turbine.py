"""
Thermodynamic model of a steam turbine stage.

Models isentropic expansion of superheated steam through a turbine,
calculating shaft power output and exhaust steam conditions.

Physics:
    W_ideal  = h_in − h_out_isentropic          [J/kg]
    W_actual = η_is × W_ideal                   [J/kg]
    P_shaft  = m_steam × W_actual               [W]
    h_out    = h_in − W_actual                  [J/kg]

Isentropic efficiency η_is accounts for:
    - Blade friction and aerodynamic losses
    - Steam leakage through seals
    - Mechanical friction in bearings
    Typical range for HP turbines: 0.85–0.92
"""

from dataclasses import dataclass

from physics_engine import properties, steam_tables
from physics_engine.constants import PRESSURE_NOMINAL, RATED_STEAM_FLOW

# ─── Turbine design constants ──────────────────────────────────────────────────

# Isentropic efficiency of the turbine [-]
# 0.88 is representative of a modern HP steam turbine at design point.
TURBINE_ISENTROPIC_EFFICIENCY: float = 0.88

# Turbine exhaust (condenser) pressure [Pa]
# Typical condensing turbine back-pressure: 0.05–0.10 bar absolute.
# 0.07 bar = 7 kPa is a common design value.
TURBINE_EXHAUST_PRESSURE: float = 7_000.0  # Pa  (0.07 bar)

# Mechanical efficiency of turbine-generator coupling [-]
# Accounts for bearing friction and gear losses.
TURBINE_MECHANICAL_EFFICIENCY: float = 0.98

# Minimum steam flow to sustain rotation [kg/s]
# Below this, turbine is considered offline.
TURBINE_MIN_STEAM_FLOW: float = 10.0  # kg/s

# Part-load penalty on the isentropic efficiency [-]
# Nozzles and blades are shaped for the design flow; away from it the velocity triangles
# no longer match and stage losses grow. eta_is = eta_design * (1 - k * (1 - x)^2) with
# x = steam flow / rated flow costs 1.9 % relative at 60 % flow and 4.3 % at 40 %, the
# order of magnitude of a real condensing turbine, and nothing at the design point.
TURBINE_PART_LOAD_PENALTY: float = 0.12


def admission_pressure(inlet_pressure: float, steam_flow: float) -> float:
    """
    Steam pressure after the governing valve [Pa].

    The unit runs at constant drum pressure, so at part load the governing valve throttles
    the steam. A fixed nozzle area passes a flow proportional to the pressure behind it
    (Stodola for p_exhaust << p_in), so the first-stage pressure follows the flow:
    rated flow needs the full nominal pressure, half the flow only half of it. Throttling
    keeps the enthalpy and raises the entropy, which is exactly the part-load loss of
    constant-pressure operation; sliding pressure would avoid it.
    """
    if steam_flow <= 0.0:
        return inlet_pressure
    stage_pressure = PRESSURE_NOMINAL * steam_flow / RATED_STEAM_FLOW
    return min(inlet_pressure, stage_pressure)


def part_load_efficiency(design_efficiency: float, steam_flow: float) -> float:
    """Isentropic efficiency at a steam flow, with the part-load penalty applied."""
    load = min(max(steam_flow / RATED_STEAM_FLOW, 0.0), 1.0)
    penalty = TURBINE_PART_LOAD_PENALTY * (1.0 - load) ** 2
    return design_efficiency * (1.0 - penalty)


@dataclass(frozen=True)
class TurbineState:
    """
    Operating state of the turbine at a single time step.

    All values in SI units.
    """

    # Inlet conditions
    steam_temp_in: float  # K      — steam temperature behind the governing valve
    steam_pressure_in: float  # Pa     — steam pressure behind the governing valve
    steam_flow: float  # kg/s   — steam mass flow through turbine

    # Thermodynamic quantities
    enthalpy_in: float  # J/kg   — specific enthalpy at inlet
    entropy_in: float  # J/(kg·K) — specific entropy at inlet
    enthalpy_out_isentropic: float  # J/kg — enthalpy at ideal (isentropic) outlet
    enthalpy_out_actual: float  # J/kg   — enthalpy at real outlet

    # Work and power
    specific_work_ideal: float  # J/kg   — isentropic specific work
    specific_work_actual: float  # J/kg   — actual specific work
    shaft_power: float  # W      — mechanical power at shaft
    electrical_power: float  # W      — power after mechanical losses

    # Outlet conditions
    exhaust_pressure: float  # Pa     — turbine exhaust pressure
    exhaust_temp: float  # K      — exhaust steam temperature

    # Efficiency metrics
    isentropic_efficiency: float  # —    — η_is used in this calculation

    @property
    def shaft_power_mw(self) -> float:
        """Shaft power in megawatts (convenience property)."""
        return self.shaft_power / 1.0e6

    @property
    def electrical_power_mw(self) -> float:
        """Electrical power output in megawatts (convenience property)."""
        return self.electrical_power / 1.0e6


@dataclass
class TurbineParameters:
    """
    Fixed design parameters for a turbine instance.

    These describe the physical design and do not change during simulation.
    """

    isentropic_efficiency: float = TURBINE_ISENTROPIC_EFFICIENCY
    mechanical_efficiency: float = TURBINE_MECHANICAL_EFFICIENCY
    exhaust_pressure: float = TURBINE_EXHAUST_PRESSURE  # Pa
    min_steam_flow: float = TURBINE_MIN_STEAM_FLOW  # kg/s


@dataclass(frozen=True)
class _Expansion:
    """Specific quantities of one expansion, independent of mass flow."""

    isentropic_efficiency: float
    temp_in: float
    entropy_in: float
    enthalpy_out_isentropic: float
    specific_work_ideal: float
    specific_work_actual: float
    enthalpy_out_actual: float
    exhaust_temp: float


def _expand(
    enthalpy_in: float,
    pressure_in: float,
    exhaust_pressure: float,
    isentropic_efficiency: float,
) -> _Expansion:
    inlet = properties.isobar(pressure_in)
    exhaust = properties.isobar(exhaust_pressure)
    entropy_in = inlet.entropy_at(enthalpy_in)
    h_out_isentropic = exhaust.enthalpy_at_entropy(entropy_in)
    # η_is < 1 means less work extracted, so h_out_actual > h_out_isentropic
    w_ideal = max(enthalpy_in - h_out_isentropic, 0.0)
    w_actual = isentropic_efficiency * w_ideal
    h_out_actual = enthalpy_in - w_actual
    return _Expansion(
        isentropic_efficiency=isentropic_efficiency,
        temp_in=inlet.temperature_at(enthalpy_in),
        entropy_in=entropy_in,
        enthalpy_out_isentropic=h_out_isentropic,
        specific_work_ideal=w_ideal,
        specific_work_actual=w_actual,
        enthalpy_out_actual=h_out_actual,
        exhaust_temp=exhaust.temperature_at(h_out_actual),
    )


class TurbineModel:
    """
    Isentropic expansion model of a steam turbine.

    Given inlet steam conditions (T, P) and mass flow, calculates:
        - Shaft power output
        - Electrical power output (after mechanical losses)
        - Exhaust steam conditions

    Usage:
        params  = TurbineParameters()
        turbine = TurbineModel(params)
        state   = turbine.calculate(
            steam_temp_in=825.65,
            steam_pressure_in=140e5,
            steam_flow=200.0,
        )
        print(f"Power: {state.electrical_power_mw:.1f} MW")
    """

    def __init__(self, params: TurbineParameters | None = None) -> None:
        self.params = params or TurbineParameters()

    def calculate(
        self,
        steam_temp_in: float,
        steam_pressure_in: float,
        steam_flow: float,
        exhaust_pressure: float | None = None,
    ) -> TurbineState:
        """
        Calculate turbine performance at given inlet conditions.

        Args:
            steam_temp_in:      Steam temperature at turbine inlet [K].
            steam_pressure_in:  Steam pressure at turbine inlet [Pa].
            steam_flow:         Steam mass flow rate [kg/s].
            exhaust_pressure:   Condenser pressure [Pa]; the design value if None.

        Returns:
            TurbineState with all calculated thermodynamic quantities.
        """
        h_in = steam_tables.steam_enthalpy(steam_temp_in, steam_pressure_in)
        return self.calculate_from_enthalpy(
            enthalpy_in=h_in,
            steam_pressure_in=steam_pressure_in,
            steam_flow=steam_flow,
            exhaust_pressure=exhaust_pressure,
        )

    def calculate_from_enthalpy(
        self,
        enthalpy_in: float,
        steam_pressure_in: float,
        steam_flow: float,
        exhaust_pressure: float | None = None,
    ) -> TurbineState:
        """
        Turbine performance for an inlet state given by enthalpy and pressure.

        This is the path the plant uses: spray water mixed into the superheated steam
        fixes the inlet enthalpy. The expansion starts behind the governing valve, at the
        admission pressure the flow implies, and with the isentropic efficiency of that
        flow.
        """
        p_out = (
            exhaust_pressure
            if exhaust_pressure is not None
            else self.params.exhaust_pressure
        )
        p_in = max(admission_pressure(steam_pressure_in, steam_flow), p_out * 1.01)
        efficiency = part_load_efficiency(self.params.isentropic_efficiency, steam_flow)
        expansion = _expand(enthalpy_in, p_in, p_out, efficiency)
        return self._state(expansion, enthalpy_in, p_in, steam_flow, p_out)

    def _state(
        self,
        expansion: _Expansion,
        enthalpy_in: float,
        pressure_in: float,
        steam_flow: float,
        exhaust_pressure: float,
    ) -> TurbineState:
        # ── Turbine offline — no steam flow ───────────────────────────────────
        if steam_flow < self.params.min_steam_flow:
            return TurbineState(
                steam_temp_in=expansion.temp_in,
                steam_pressure_in=pressure_in,
                steam_flow=0.0,
                enthalpy_in=enthalpy_in,
                entropy_in=expansion.entropy_in,
                enthalpy_out_isentropic=expansion.enthalpy_out_isentropic,
                enthalpy_out_actual=enthalpy_in,  # no expansion — outlet = inlet
                specific_work_ideal=0.0,
                specific_work_actual=0.0,
                shaft_power=0.0,
                electrical_power=0.0,
                exhaust_pressure=exhaust_pressure,
                exhaust_temp=expansion.temp_in,
                isentropic_efficiency=expansion.isentropic_efficiency,
            )

        p_shaft = steam_flow * expansion.specific_work_actual
        return TurbineState(
            steam_temp_in=expansion.temp_in,
            steam_pressure_in=pressure_in,
            steam_flow=steam_flow,
            enthalpy_in=enthalpy_in,
            entropy_in=expansion.entropy_in,
            enthalpy_out_isentropic=expansion.enthalpy_out_isentropic,
            enthalpy_out_actual=expansion.enthalpy_out_actual,
            specific_work_ideal=expansion.specific_work_ideal,
            specific_work_actual=expansion.specific_work_actual,
            shaft_power=p_shaft,
            electrical_power=p_shaft * self.params.mechanical_efficiency,
            exhaust_pressure=exhaust_pressure,
            exhaust_temp=expansion.exhaust_temp,
            isentropic_efficiency=expansion.isentropic_efficiency,
        )
