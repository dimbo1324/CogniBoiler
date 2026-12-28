// What an operator may type: the gateway's limits, in the units on the panel.

import { GATEWAY_LIMITS } from "@/api/limits";
import type { Range } from "@/ui/Field";
import {
  convertRange,
  fractionToPercent,
  kelvinToCelsius,
  parseDecimal,
  pascalsToBar,
  wattsToMegawatts,
} from "@/units";

// The rates the PLC ramps at (plc_controller/control.py), for the sentences that promise them:
// an operator asks for a target, never for a step.
export const LOAD_RAMP_MW_PER_MIN = 30;
export const PRESSURE_RAMP_BAR_PER_MIN = 5;

export const LIMITS = {
  loadMw: convertRange(GATEWAY_LIMITS.loadW, wattsToMegawatts, 1),
  pressureBar: convertRange(GATEWAY_LIMITS.pressurePa, pascalsToBar, 2),
  levelM: GATEWAY_LIMITS.waterLevelM,
  steamTempC: convertRange(GATEWAY_LIMITS.steamTempK, kelvinToCelsius, 2),
  valvePct: convertRange(GATEWAY_LIMITS.valveFraction, fractionToPercent, 1),
} as const;

/** The typed value when it is a number inside the range; null for anything else. */
export function readInRange(text: string, [low, high]: Range): number | null {
  const value = parseDecimal(text);
  return value !== null && value >= low && value <= high ? value : null;
}
