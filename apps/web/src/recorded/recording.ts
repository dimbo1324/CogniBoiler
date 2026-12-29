// One recorded incident: what the gateway sent over its live channels while it happened, and
// what its REST routes knew about it afterwards. The recorder writes it (recorder/), the build
// without a server plays it.

import type {
  AlarmChange,
  AlarmDetail,
  AuditEntry,
  DataFrame,
  Finding,
  Insight,
  PlantState,
  Platform,
  PlcEvent,
  PlcStatus,
  ScenarioList,
  ScenarioRunPage,
  User,
} from "../api/types";
import { type Packed, type Timed, unpack } from "./packed";

/** Raise it when the form changes: an older file is then refused instead of misread. */
export const RECORDING_VERSION = 1;

/** A point of the story worth a stop. */
export interface Moment {
  atMs: number;
  /** What happens. */
  title: string;
  /** What to make of it. */
  text: string;
  /** The workspace where it shows best: "/alarms". */
  look: string;
}

export type ScenarioRun = ScenarioRunPage["items"][number];

/** What stays the same whichever way the live frames are kept. Times are UTC epoch ms. */
interface Incident {
  version: number;
  id: string;
  title: string;
  /** What the visitor will see, in a sentence or two. */
  summary: string;
  /** The commit of the platform that was recorded. */
  commit: string;
  /** The past begins here. It fills the charts and is not played. */
  startMs: number;
  /** The showing begins here. */
  opensAtMs: number;
  endMs: number;
  moments: Moment[];
  events: Timed<PlcEvent>[];
  alarmChanges: Timed<AlarmChange>[];
  /** Every alarm with all its transitions, so its state at any moment can be told. */
  alarms: AlarmDetail[];
  findings: Finding[];
  runs: ScenarioRun[];
  audit: AuditEntry[];
  users: User[];
  scenarios: ScenarioList;
  platform: Platform;
}

/** As it is written to a file. */
export interface Recording extends Incident {
  plant: Packed;
  plc: Packed;
  insight: Packed;
}

/** As it is played. */
export interface Opened extends Incident {
  plant: Timed<PlantState>[];
  plc: Timed<PlcStatus>[];
  insight: Timed<Insight>[];
  /** Every frame of every channel in the order it was sent. */
  frames: DataFrame[];
}

export function open(recording: Recording): Opened {
  if (recording.version !== RECORDING_VERSION) {
    throw new Error(`a recording of version ${String(recording.version)} cannot be played`);
  }
  const plant = unpack<PlantState>(recording.plant);
  const plc = unpack<PlcStatus>(recording.plc);
  const insight = unpack<Insight>(recording.insight);
  const frames: DataFrame[] = [
    ...plant.map(
      ({ atMs, data }) =>
        ({ type: "data", channel: "telemetry", kind: "state", ts_ms: atMs, data }) as const,
    ),
    ...plc.map(
      ({ atMs, data }) =>
        ({ type: "data", channel: "plc", kind: "status", ts_ms: atMs, data }) as const,
    ),
    ...recording.events.map(
      ({ atMs, data }) =>
        ({ type: "data", channel: "plc", kind: "event", ts_ms: atMs, data }) as const,
    ),
    ...recording.alarmChanges.map(
      ({ atMs, data }) =>
        ({ type: "data", channel: "alarms", kind: "change", ts_ms: atMs, data }) as const,
    ),
    ...insight.map(
      ({ atMs, data }) =>
        ({ type: "data", channel: "insights", kind: "state", ts_ms: atMs, data }) as const,
    ),
  ];
  return { ...recording, plant, plc, insight, frames: frames.sort((a, b) => a.ts_ms - b.ts_ms) };
}
