// The early diagnosis in full: what it says, why, what else it may be, how the suspicion went,
// what it found before, and how far it can be trusted.

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { type CSSProperties, useMemo } from "react";

import { fetchFindings, fetchHistory } from "@/api/endpoints";
import { queryKeys } from "@/api/queryKeys";
import type { Diagnosis as Said } from "@/api/types";
import { Board } from "@/board/Board";
import { TimeChart } from "@/charts/TimeChart";
import { useLive } from "@/live/LiveProvider";
import { Meter } from "@/ui/Facts";
import {
  DiagnosisIcon,
  HistoryIcon,
  InfoIcon,
  SearchIcon,
  TrendsIcon,
  WarningIcon,
} from "@/ui/icons";
import { EmptyNote, ErrorOf } from "@/ui/Note";
import { formatDateTime, formatDuration, formatReading, fractionToPercent } from "@/units";
import { scenarioName, sentence } from "@/words/instruments";
import { DiagnosisBadge, DiagnosisState, NoDiagnosis } from "./DiagnosisState";

const HOUR_MS = 3_600_000;
const DAY_MS = 24 * HOUR_MS;
const CHART_POINTS = 360;
const CHART_REFRESH_MS = 10_000;
// The model speaks every ten seconds of plant time; a finding must not stand above an empty list.
const FINDINGS_REFRESH_MS = 10_000;
const FINDINGS_SHOWN = 50;
/** The scale of the deviation bars, in healthy standard deviations to either side. The model
 *  counts no further (insight/model.py, MAX_DEVIATION). */
const DEVIATION_SCALE = 12;
/** What a healthy unit does nearly always. */
const QUIET = 2;
const WHOLE: readonly [number, number] = [0, 100];

function useSaid(): Said | null {
  const { insight } = useLive();
  return insight?.available ? insight.diagnosis : null;
}

/** The readings that led to the finding, each against its healthy scatter. */
function Evidence() {
  const { insight } = useLive();
  const said = useSaid();
  if (said === null) {
    return <NoDiagnosis insight={insight} />;
  }
  if (said.evidence.length === 0) {
    return (
      <EmptyNote>
        With a finding, the readings that led to it stand here, measured against the scatter of a
        healthy unit.
      </EmptyNote>
    );
  }
  return (
    <ul className="rows" style={{ "--quiet": QUIET / DEVIATION_SCALE } as CSSProperties}>
      {said.evidence.map(({ signal, text, deviation }) => {
        const reach = (Math.min(Math.abs(deviation), DEVIATION_SCALE) / DEVIATION_SCALE) * 50;
        return (
          <li key={signal}>
            <p className="mb-1 flex justify-between gap-3">
              <span>{sentence(text)}</span>
              <span className="shrink-0 text-ink-2">
                {Math.abs(deviation) >= DEVIATION_SCALE && "beyond "}
                {deviation > 0 ? "+" : "−"}
                {formatReading(Math.abs(deviation), 1)} σ
              </span>
            </p>
            <div className="deviation" aria-hidden="true">
              <i
                style={{
                  left: `${String(deviation > 0 ? 50 : 50 - reach)}%`,
                  width: `${String(reach)}%`,
                  borderRadius: deviation > 0 ? "0 4px 4px 0" : "4px 0 0 4px",
                }}
              />
            </div>
          </li>
        );
      })}
      <li className="text-[0.75rem] text-ink-3">
        σ is the scatter of a healthy unit; within the shaded ±{QUIET} σ nothing is unusual.
      </li>
    </ul>
  );
}

function Candidates() {
  const said = useSaid();
  if (said === null || said.candidates.length === 0) {
    return <EmptyNote>No fault is under suspicion.</EmptyNote>;
  }
  return (
    <ul className="rows gap-2.5!">
      {said.candidates.map(({ label, title, probability }) => (
        <li key={label}>
          <p className="mb-1 flex justify-between gap-3">
            <span>{title}</span>
            <span className="text-ink-2">{formatReading(fractionToPercent(probability), 0)} %</span>
          </p>
          <Meter name={title} value={probability} />
        </li>
      ))}
    </ul>
  );
}

function Suspicion() {
  const history = useQuery({
    queryKey: queryKeys.history("diagnosis", "suspicion", "1h"),
    queryFn: ({ signal }) => {
      const endMs = Date.now();
      return fetchHistory("diagnosis", ["suspicion"], endMs - HOUR_MS, endMs, CHART_POINTS, signal);
    },
    placeholderData: keepPreviousData,
    refetchInterval: CHART_REFRESH_MS,
  });
  const data = useMemo(() => {
    const points = history.data?.points ?? [];
    return {
      times: points.map((point) => point.timestamp_ms / 1000),
      values: points.map((point) => {
        const value = point.values?.suspicion;
        return typeof value === "number" ? fractionToPercent(value) : null;
      }),
    };
  }, [history.data]);
  if (history.isError) {
    return <ErrorOf error={history.error} />;
  }
  if (data.times.length === 0) {
    return <EmptyNote>The unit was not judged in the last hour.</EmptyNote>;
  }
  return (
    <TimeChart
      name="Suspicion, the last hour"
      unit="%"
      digits={0}
      leastSpan={100}
      bounds={WHOLE}
      data={data}
      group="diagnosis"
      testId="suspicion"
    />
  );
}

function Findings() {
  const findings = useQuery({
    queryKey: queryKeys.findings,
    queryFn: ({ signal }) => {
      const endMs = Date.now();
      return fetchFindings(endMs - DAY_MS, endMs, FINDINGS_SHOWN, signal);
    },
    refetchInterval: FINDINGS_REFRESH_MS,
  });
  if (findings.isError) {
    return <ErrorOf error={findings.error} />;
  }
  if (findings.data?.length === 0) {
    return <EmptyNote>Nothing was found in the last 24 hours.</EmptyNote>;
  }
  return (
    <ol className="rows">
      {findings.data?.map((finding) => (
        <li
          key={`${String(finding.since_ms)}:${finding.label}`}
          className="rounded-md border border-line bg-raised px-2.5 py-2"
        >
          <p className="flex justify-between gap-3 font-semibold">
            {finding.title}
            <span className="shrink-0 font-normal text-ink-2">
              {formatReading(fractionToPercent(finding.confidence), 0)} % sure
            </span>
          </p>
          <p className="text-ink-2">{sentence(finding.evidence)}</p>
          <p className="text-[0.75rem] text-ink-3">
            {formatDateTime(finding.since_ms)}, stood for{" "}
            {formatDuration((finding.last_seen_ms - finding.since_ms) / 1000)} ·{" "}
            {scenarioName(finding.scenario)}
          </p>
        </li>
      ))}
    </ol>
  );
}

/** What the model did in its test, on episodes it had never seen. */
function Trust() {
  const said = useSaid();
  if (said === null) {
    return <EmptyNote>The model introduces itself with its first word.</EmptyNote>;
  }
  const { model } = said;
  const rows: [string, string][] = [
    ["Faults found", `${String(model.found ?? "—")} of ${String(model.episodes ?? "—")}`],
    ["Named right", `${String(model.named ?? "—")} of ${String(model.found ?? "—")}`],
    ["Usual delay", `${formatReading(model.median_delay_s, 0)} s`],
    [
      "False alarms",
      `${String(model.false_alarms ?? "—")} in ${formatReading(model.healthy_hours, 0)} h`,
    ],
  ];
  return (
    <div className="flex flex-col gap-2.5">
      <dl className="grid grid-cols-2 gap-x-4 gap-y-2">
        {rows.map(([name, value]) => (
          <div key={name}>
            <dt className="text-[0.75rem] text-ink-3">{name}</dt>
            <dd className="text-[0.9375rem] font-semibold">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="text-ink-2">
        A small model: thirteen balances of the readings, a healthy baseline and a weight for each
        fault. It was tested on episodes it had never seen.
      </p>
      <p className="font-mono text-[0.75rem] text-ink-3">{model.version}</p>
    </div>
  );
}

export function Diagnosis() {
  return (
    <Board
      id="diagnosis"
      specs={[
        {
          id: "state",
          title: "Right now",
          label: "Diagnosis right now",
          glyph: DiagnosisIcon,
          badge: <DiagnosisBadge />,
          at: [0, 0, 5, 4],
          least: [3, 3],
          content: <DiagnosisState />,
        },
        {
          id: "evidence",
          title: "Why",
          glyph: SearchIcon,
          at: [5, 0, 4, 4],
          least: [3, 2],
          content: <Evidence />,
        },
        {
          id: "candidates",
          title: "What else it may be",
          glyph: WarningIcon,
          at: [9, 0, 3, 4],
          least: [2, 2],
          content: <Candidates />,
        },
        {
          id: "suspicion",
          title: "Suspicion over the last hour",
          glyph: TrendsIcon,
          at: [0, 4, 5, 4],
          least: [3, 2],
          content: <Suspicion />,
        },
        {
          id: "findings",
          title: "Found in the last 24 hours",
          label: "Past findings",
          glyph: HistoryIcon,
          at: [5, 4, 4, 4],
          least: [3, 2],
          content: <Findings />,
        },
        {
          id: "trust",
          title: "How far to trust it",
          glyph: InfoIcon,
          at: [9, 4, 3, 4],
          least: [2, 3],
          content: <Trust />,
        },
      ]}
    />
  );
}
