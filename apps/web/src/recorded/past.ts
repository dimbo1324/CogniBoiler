// What the platform knew at a moment of a recording. An alarm is told from its transitions, the
// history and the KPIs from the states recorded up to then; the formulas of the KPIs are those of
// the gateway (routers/kpi.py).

import type {
  Alarm,
  AlarmDetail,
  Finding,
  HistoryMeasurement,
  HistoryResponse,
  Kpi,
  PlantState,
} from "../api/types";
import { TREND_PARAMETERS } from "../trends/parameters";
import type { Timed } from "./packed";
import type { Opened } from "./recording";

/** One alarm as it stood then, or null while it had not been raised yet. */
export function alarmThen({ alarm, transitions }: AlarmDetail, nowMs: number): AlarmDetail | null {
  const past = transitions.filter((transition) => transition.at_ms <= nowMs);
  const last = past.at(-1);
  if (last === undefined) {
    return null;
  }
  const raised = past.filter(
    ({ from_state: from, to_state: to }) => from === null || to === "ACTIVE_UNACK",
  );
  const seen = alarm.acknowledged_at_ms !== null && alarm.acknowledged_at_ms <= nowMs;
  const over = last.to_state.startsWith("CLEARED");
  const then: Alarm = {
    ...alarm,
    state: last.to_state,
    value: raised.at(-1)?.value ?? alarm.value,
    occurrence_count: Math.min(alarm.occurrence_count, Math.max(raised.length, 1)),
    acknowledged: seen,
    acknowledged_at_ms: seen ? alarm.acknowledged_at_ms : null,
    acknowledged_by: seen ? alarm.acknowledged_by : null,
    ack_comment: seen ? alarm.ack_comment : null,
    cleared: over,
    cleared_at_ms: over ? alarm.cleared_at_ms : null,
    updated_at_ms: last.at_ms,
  };
  return { alarm: then, transitions: past };
}

/** Every alarm raised by then, the newest first. */
export function alarmsThen({ alarms }: Opened, nowMs: number): Alarm[] {
  return alarms
    .map((detail) => alarmThen(detail, nowMs)?.alarm)
    .filter((alarm) => alarm !== undefined)
    .sort((a, b) => b.raised_at_ms - a.raised_at_ms || b.id - a.id);
}

/**
 * Findings raised by then. The historian keeps the last word on each; one that still stood is told
 * with what the diagnosis said at that moment, which was often less sure.
 */
export function findingsThen({ findings, insight }: Opened, nowMs: number): Finding[] {
  return findings
    .filter((finding) => finding.since_ms <= nowMs)
    .map((finding) => {
      const said = insight.findLast(
        ({ atMs, data }) => atMs <= nowMs && data.diagnosis?.since_ms === finding.since_ms,
      )?.data.diagnosis;
      return {
        ...finding,
        last_seen_ms: Math.min(finding.last_seen_ms, nowMs),
        confidence: said?.confidence ?? finding.confidence,
        evidence: said?.evidence.map(({ text }) => text).join("; ") ?? finding.evidence,
      };
    })
    .sort((a, b) => b.since_ms - a.since_ms);
}

function within<T>(frames: readonly Timed<T>[], startMs: number, endMs: number): Timed<T>[] {
  return frames.filter((frame) => frame.atMs >= startMs && frame.atMs <= endMs);
}

type Point = HistoryResponse["points"][number];

function pointsOf(
  recording: Opened,
  measurement: HistoryMeasurement,
  fields: readonly string[],
  startMs: number,
  endMs: number,
): Point[] {
  if (measurement === "diagnosis") {
    return within(recording.insight, startMs, endMs).flatMap(({ atMs, data }) => {
      const suspicion = data.diagnosis?.suspicion ?? null;
      return suspicion === null ? [] : [{ measurement, timestamp_ms: atMs, values: { suspicion } }];
    });
  }
  const wanted = TREND_PARAMETERS.filter(
    ({ history }) => history.measurement === measurement && fields.includes(history.field),
  );
  return within(recording.plant, startMs, endMs).map(({ data }) => ({
    measurement,
    timestamp_ms: data.timestamp_ms,
    values: Object.fromEntries(wanted.map(({ history, live }) => [history.field, live(data)])),
  }));
}

export function historyThen(
  recording: Opened,
  measurement: HistoryMeasurement,
  fields: readonly string[],
  startMs: number,
  endMs: number,
  limit: number,
): HistoryResponse {
  const points = pointsOf(recording, measurement, fields, startMs, endMs);
  const every = Math.max(Math.ceil(points.length / limit), 1);
  return {
    measurement,
    start_ms: startMs,
    end_ms: endMs,
    window_s: 0,
    points: points.filter((_, index) => index % every === 0),
  };
}

/** Below this mean output the unit did not generate, and no ratio to its output means much. */
const LEAST_GENERATING_W = 1e6;

function mean(values: readonly number[]): number | null {
  return values.length === 0 ? null : values.reduce((sum, value) => sum + value, 0) / values.length;
}

function ratio(above: number | null, below: number | null): number | null {
  return above === null || below === null || below <= 0 ? null : above / below;
}

/** Ratios of means over the range, so that every moment counts by the energy that flowed then. */
export function kpiThen(recording: Opened, startMs: number, endMs: number): Kpi {
  const states = within(recording.plant, startMs, endMs).map(({ data }) => data);
  const over = (of: (state: PlantState) => number) => mean(states.map(of));
  const power = over((state) => state.performance.electrical_power_w);
  const generating = power !== null && power >= LEAST_GENERATING_W ? power : null;
  const fuel = over((state) => state.performance.fuel_heat_input_w);
  const cycle = over((state) => state.performance.heat_to_cycle_w);
  const nox = states.map((state) => state.emissions.nox_ppmv);
  const health = states.map((state) => state.health.overall_health_pct);
  return {
    start_ms: startMs,
    end_ms: endMs,
    source: "raw",
    samples: states.length,
    mean_electrical_power_w: power,
    mean_fuel_heat_input_w: fuel,
    net_efficiency: ratio(generating, fuel),
    boiler_efficiency: ratio(cycle, fuel),
    turbine_heat_rate_j_per_j: ratio(cycle, generating),
    plant_heat_rate_j_per_j: ratio(fuel, generating),
    co2_intensity_kg_per_j: ratio(
      over((state) => state.emissions.co2_kg_s),
      generating,
    ),
    mean_nox_ppmv: over((state) => state.emissions.nox_ppmv),
    peak_nox_ppmv: nox.length === 0 ? null : Math.max(...nox),
    mean_health_pct: over((state) => state.health.overall_health_pct),
    lowest_health_pct: health.length === 0 ? null : Math.min(...health),
  };
}
