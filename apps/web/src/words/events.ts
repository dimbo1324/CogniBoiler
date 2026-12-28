// What the PLC did, as a line of a log an operator reads. The PLC names what happened and gives
// the numbers in SI units; the sentence is made here.

import type { PlcEvent } from "@/api/types";
import type { Tone } from "@/ui/Icon";
import { formatQuantity } from "@/units";
import { tripText } from "./alarms";
import { sentence } from "./instruments";

export interface EventLine {
  text: string;
  /** Who asked for it; empty when it was the PLC or the plant itself. */
  by: string;
  tone: Tone;
}

// The PLC signs what nobody asked for with names of its own.
const NOBODY = new Set(["", "plc-auto", "safety-interlock", "physics-engine", "unattributed"]);

function number(detail: Record<string, unknown>, field: string): number | null {
  const value = detail[field];
  return typeof value === "number" ? value : null;
}

function text(detail: Record<string, unknown>, field: string): string {
  const value = detail[field];
  return typeof value === "string" ? value : "";
}

function trip(detail: Record<string, unknown>): string {
  return tripText(
    text(detail, "parameter"),
    number(detail, "value") ?? Number.NaN,
    number(detail, "threshold") ?? Number.NaN,
  );
}

function setpoints(detail: Record<string, unknown>): string {
  const parts = [
    ["drum pressure", number(detail, "pressure_pa"), "Pa"],
    ["drum level", number(detail, "water_level_m"), "m"],
    ["main steam", number(detail, "steam_temp_k"), "K"],
  ] as const;
  return parts
    .filter(([, value]) => value !== null)
    .map(([name, value, unit]) => `${name} ${formatQuantity(value, unit)}`)
    .join(", ");
}

function describe(kind: string, detail: Record<string, unknown>): [string, Tone] {
  switch (kind) {
    case "load_demand_changed":
      return [
        `Load demand ${formatQuantity(number(detail, "load_w"), "W")}, was ${formatQuantity(number(detail, "previous_load_w"), "W")}`,
        "accent",
      ];
    case "setpoints_changed":
      return [`New setpoints: ${setpoints(detail)}`, "accent"];
    case "mode_changed":
      return [`Mode ${text(detail, "to").toUpperCase()}`, "accent"];
    case "interlock_tripped":
      return [`The interlock tripped the unit. ${trip(detail)}`, "crit"];
    case "manual_trip":
      return ["The unit was tripped by hand", "crit"];
    case "estop_restored":
      return ["The PLC restarted and holds the trip it had latched", "crit"];
    case "estop_reset":
      return ["The trip was reset", "ok"];
    case "estop_reset_refused":
      return ["A reset of the trip was refused: its cause still stands", "warn"];
    case "run_changed":
      return ["The plant started a new run", "muted"];
    default:
      return [sentence(kind.replaceAll("_", " ")), "muted"];
  }
}

export function eventLine(event: PlcEvent): EventLine {
  const [line, tone] = describe(event.kind, event.detail);
  return { text: line, by: NOBODY.has(event.operator_id) ? "" : event.operator_id, tone };
}
