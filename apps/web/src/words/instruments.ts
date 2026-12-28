// The names an operator uses for what the contracts call `water_level_m` or `drum_level`.

const PARAMETERS: Record<string, string> = {
  pressure_pa: "drum pressure",
  pressure_rate_pa_s: "drum pressure rate",
  water_level_m: "drum level",
  water_temp_k: "drum water temperature",
  flue_gas_temp_k: "furnace gas temperature",
  steam_temp_k: "main steam temperature",
  load_w: "load",
  fuel_permissive: "drum level for firing",
  latch_memory: "the memory of the trip latch",
};

const INSTRUMENTS: Record<string, string> = {
  drum_pressure: "drum pressure",
  drum_level: "drum level",
  drum_water_temp: "drum water temperature",
  furnace_gas_temp: "furnace gas temperature",
  steam_temp: "main steam temperature",
  steam_flow: "main steam flow",
  feedwater_flow: "feedwater flow",
  fuel_flow: "fuel flow",
  electrical_power: "electrical output",
};

const VALVES: Record<string, string> = {
  fuel: "fuel valve",
  feedwater: "feedwater valve",
  steam: "turbine valve",
  spray: "spray valve",
};

const LOOPS: Record<string, string> = {
  load: "Load",
  pressure: "Drum pressure",
  fuel_flow: "Fuel flow",
  drum_level: "Drum level",
  feedwater_flow: "Feedwater flow",
  steam_temp: "Main steam temperature",
};

const SCENARIOS: Record<string, string> = {
  steady_state: "Nominal load",
  part_load: "Part load",
  full_load: "Full load",
  hot_start: "Hot start",
  cold_start: "Cold start",
  feedwater_pump_drill: "Feedwater pump failure drill",
};

export function sentence(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function plain(name: string): string {
  return name.replaceAll("_", " ");
}

/** An instrument or a valve by the name a fault or a reading carries. */
export function targetName(target: string): string {
  return INSTRUMENTS[target] ?? VALVES[target] ?? plain(target);
}

export function instrumentName(sensorId: string): string {
  return INSTRUMENTS[sensorId] ?? plain(sensorId);
}

/** A parameter of an alarm or a trip. `drum_level_quality` is about the instrument itself. */
export function parameterName(parameter: string): string {
  const known = PARAMETERS[parameter];
  if (known !== undefined) {
    return known;
  }
  if (parameter.endsWith("_quality")) {
    return `${instrumentName(parameter.slice(0, -"_quality".length))} instrument`;
  }
  return plain(parameter.replace(/_(pa_s|kg_s|pa|k|m|w)$/u, ""));
}

export function loopName(loop: string): string {
  return LOOPS[loop] ?? sentence(plain(loop));
}

export function scenarioName(scenario: string): string {
  return SCENARIOS[scenario] ?? sentence(plain(scenario));
}
