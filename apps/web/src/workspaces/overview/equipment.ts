// Which piece of equipment an alarm of the PLC belongs to, for the mimic to mark it.

import { isCritical, type Severity, severityOf } from "@/alarms/severity";
import type { AlarmCondition } from "@/api/types";

export type Equipment = "drum" | "furnace" | "superheater" | "generator" | "feedwater";

const EQUIPMENT_OF_PARAMETER: Record<string, Equipment> = {
  pressure_pa: "drum",
  pressure_rate_pa_s: "drum",
  water_level_m: "drum",
  water_temp_k: "drum",
  drum_pressure_quality: "drum",
  drum_level_quality: "drum",
  drum_water_temp_quality: "drum",
  flue_gas_temp_k: "furnace",
  furnace_gas_temp_quality: "furnace",
  fuel_flow_quality: "furnace",
  steam_temp_k: "superheater",
  steam_temp_quality: "superheater",
  steam_flow_quality: "superheater",
  electrical_power_quality: "generator",
  feedwater_flow_quality: "feedwater",
};

/** The gravest severity that stands on each piece of equipment. */
export function equipmentInAlarm(
  conditions: readonly AlarmCondition[],
): Partial<Record<Equipment, Severity>> {
  const result: Partial<Record<Equipment, Severity>> = {};
  for (const { parameter, severity } of conditions) {
    const equipment = EQUIPMENT_OF_PARAMETER[parameter];
    if (equipment !== undefined && (isCritical(severity) || result[equipment] === undefined)) {
      result[equipment] = severityOf(severity);
    }
  }
  return result;
}

/** The severity that stands on one measured parameter. */
export function severityOn(
  conditions: readonly AlarmCondition[],
  parameter: string,
): Severity | undefined {
  const own = conditions.filter((condition) => condition.parameter === parameter);
  if (own.length === 0) {
    return undefined;
  }
  return own.some((condition) => isCritical(condition.severity)) ? "critical" : "warning";
}
