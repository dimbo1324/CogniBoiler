// An alarm, a trip and what blocks a reset, in the words of an operator and in the units on
// their instruments. The contracts carry field names and SI values.

import type { Alarm, AlarmState, PlcStatus } from "@/api/types";
import { formatQuantity, siUnitOf } from "@/units";
import { parameterName, sentence } from "./instruments";

type Condition = Pick<Alarm, "parameter" | "direction">;

/** "Drum level low", or for an instrument "Steam flow instrument doubtful". */
export function alarmTitle({ parameter, direction }: Condition): string {
  const name = sentence(parameterName(parameter));
  return parameter.endsWith("_quality") ? `${name} in doubt` : `${name} ${direction}`;
}

/** "0.42 m, limit 0.50 m"; an instrument has a state instead of a limit. */
export function alarmReading({
  parameter,
  value,
  threshold,
  unit,
}: Pick<Alarm, "parameter" | "value" | "threshold" | "unit">): string {
  if (parameter.endsWith("_quality")) {
    // SignalQuality of the PLC: 1 is uncertain, 2 is bad.
    return value >= 2 ? "failed, its reading is frozen" : "uncertain";
  }
  return `${formatQuantity(value, unit)}, limit ${formatQuantity(threshold, unit)}`;
}

export const ALARM_STATE: Record<AlarmState, string> = {
  ACTIVE_UNACK: "standing, not acknowledged",
  ACTIVE_ACK: "standing, acknowledged",
  CLEARED_UNACK: "over, not acknowledged",
  CLEARED: "over",
};

const TRIPS: Record<string, string> = {
  manual_trip: "Tripped by hand",
  latch_memory: "The trip latch could not be read after the PLC restarted, so it holds",
};

/** What tripped the unit: "Drum level at 0.42 m, limit 0.50 m". */
export function tripText(parameter: string, value: number, threshold: number): string {
  const known = TRIPS[parameter];
  if (known !== undefined) {
    return known;
  }
  const unit = siUnitOf(parameter);
  const name = sentence(parameterName(parameter));
  return `${name} at ${formatQuantity(value, unit)}, limit ${formatQuantity(threshold, unit)}`;
}

/** Why the unit is tripped, or null while it is not. */
export function tripReason(plc: PlcStatus): string | null {
  if (!plc.emergency_stop_active) {
    return null;
  }
  const cause = plc.trip_cause;
  return cause === null
    ? "Tripped by hand"
    : tripText(cause.parameter, cause.value, cause.threshold);
}

/**
 * What a reset still waits for, a line each: "Drum level above 2.00 m, now 0.42 m". The PLC
 * blocks with every limit a value has crossed; the operator needs the one it has to reach.
 */
export function resetBlockers(plc: PlcStatus): string[] {
  const lines = new Map<string, { limit: number; line: string }>();
  for (const blocker of plc.reset_blockers) {
    // The PLC blocks with the message of a condition that is in the same status.
    const condition = plc.active_conditions.find((item) => item.message === blocker);
    if (condition === undefined) {
      lines.set(blocker, { limit: 0, line: sentence(blocker) });
      continue;
    }
    const { parameter, direction, value, threshold } = condition;
    const key = `${parameter}:${direction}`;
    const low = direction === "low";
    const known = lines.get(key);
    if (known !== undefined && (low ? known.limit >= threshold : known.limit <= threshold)) {
      continue;
    }
    const unit = siUnitOf(parameter);
    const name = sentence(parameterName(parameter));
    const line = parameter.endsWith("_quality")
      ? `${name} in order again`
      : `${name} ${low ? "above" : "below"} ${formatQuantity(threshold, unit)}, now ${formatQuantity(value, unit)}`;
    lines.set(key, { limit: threshold, line });
  }
  return [...lines.values()].map(({ line }) => line);
}
