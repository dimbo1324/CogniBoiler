"""What a finding is called and what to look at first: words for the operator.

The advice names checks a shift can make. It never names a command: what to do with the unit is
the operator's decision, and the way to the valves leads through the PLC alone.
"""

from __future__ import annotations

from dataclasses import dataclass

INSTRUMENTS: dict[str, str] = {
    "drum_pressure": "drum pressure",
    "drum_level": "drum level",
    "drum_water_temp": "drum water temperature",
    "furnace_gas_temp": "furnace gas temperature",
    "steam_temp": "main steam temperature",
    "steam_flow": "steam flow",
    "feedwater_flow": "feedwater flow",
    "fuel_flow": "fuel flow",
    "electrical_power": "electrical power",
}
VALVES: dict[str, str] = {
    "fuel": "fuel valve",
    "feedwater": "feedwater valve",
    "steam": "turbine valve",
    "spray": "spray valve",
}


@dataclass(frozen=True)
class Advice:
    """A finding in words."""

    title: str
    check: str


def advise(label: str) -> Advice:
    """The words for a model label, such as `steam_leak` or `sensor_drift:drum_level`."""
    kind, _, target = label.partition(":")
    match kind:
        case "burner_fouling":
            return Advice(
                "Burner fouling",
                "Compare the fuel flow with the last clean run at this load and look at the "
                "flame. The loss grows slowly: plan the cleaning.",
            )
        case "steam_leak":
            return Advice(
                "Steam leak",
                "Listen and look along the drum and the superheater, and watch the make-up "
                "water. A leak that grows is a reason to unload the unit.",
            )
        case "feedwater_pump_failure":
            return Advice(
                "Feedwater pump is losing capacity",
                "Check the suction pressure, the vibration and the bearing temperature of the "
                "pump, and have the standby pump ready.",
            )
        case "valve_stuck":
            valve = VALVES.get(target, f"{target} valve")
            return Advice(
                f"{valve.capitalize()} is stuck",
                "Compare its position with the command, and check the actuator's air or power "
                "supply. The loop behind this valve is not in control.",
            )
        case "sensor_drift" if target == "drum_level":
            return Advice(
                "Drum level reading drifts",
                "Compare it with a second instrument. A steam leak looks the same in its first "
                "minutes: if the fuel or the make-up water rises too, look for the leak.",
            )
        case "sensor_drift":
            instrument = INSTRUMENTS.get(target, target)
            return Advice(
                f"{instrument.capitalize()} reading drifts",
                "Compare it with a second instrument and calibrate it. Until then do not trust "
                "the loop that uses it.",
            )
    return Advice(label.replace("_", " ").capitalize(), "Compare the readings of the unit.")
