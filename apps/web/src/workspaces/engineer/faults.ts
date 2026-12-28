// What an engineer can break: the kinds of fault the plant knows, what each needs, and what its
// severity means. Mirrors physics_engine/faults.py; a test holds the kinds to the contract.

import type { FaultKind } from "@/api/types";
import { sentence } from "@/words/instruments";

export interface FaultSpec {
  kind: FaultKind;
  name: string;
  target: "none" | "valve" | "sensor";
  /** Admissible severity and its meaning; null where the kind has none. */
  severity: { min: number; max: number; first: number; meaning: string } | null;
}

export const FAULT_SPECS: readonly FaultSpec[] = [
  {
    kind: "feedwater_pump_failure",
    name: "Feedwater pump failure",
    target: "none",
    severity: { min: 0, max: 1, first: 1, meaning: "part of the pump's capacity lost; 1 stops it" },
  },
  {
    kind: "burner_fouling",
    name: "Burner fouling",
    target: "none",
    severity: { min: 0, max: 0.5, first: 0.2, meaning: "part of the combustion lost" },
  },
  {
    kind: "steam_leak",
    name: "Steam leak",
    target: "none",
    severity: { min: 0, max: 0.3, first: 0.1, meaning: "leak as a part of the rated steam flow" },
  },
  { kind: "valve_stuck", name: "Valve stuck", target: "valve", severity: null },
  {
    kind: "sensor_drift",
    name: "Instrument drifts",
    target: "sensor",
    severity: {
      min: -0.2,
      max: 0.2,
      first: 0.05,
      meaning: "drift a minute as a part of the instrument's span",
    },
  },
  { kind: "sensor_failure", name: "Instrument fails", target: "sensor", severity: null },
];

export const VALVE_TARGETS = ["fuel", "feedwater", "steam", "spray"] as const;

export function faultSpec(kind: FaultKind): FaultSpec {
  // The list has every kind of the contract; contract.test.ts holds it to that.
  return FAULT_SPECS.find((spec) => spec.kind === kind) as FaultSpec;
}

/** A fault as the plant reports it. A kind this console does not know yet keeps its own word. */
export function faultName(kind: string): string {
  const known = FAULT_SPECS.find((spec) => spec.kind === kind);
  return known?.name ?? sentence(kind.replaceAll("_", " "));
}
