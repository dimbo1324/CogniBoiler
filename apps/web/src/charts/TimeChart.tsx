// One value over time. The readout over the plot shows the latest value, or the one under the
// pointer; charts that share a `group` share the pointer, so a moment is read off all of them
// at once. Left and right arrows walk through the points. The same data can be read as a table.

import { useEffect, useEffectEvent, useRef, useState, useSyncExternalStore } from "react";
import uPlot from "uplot";

import { appliedTheme, watchAppliedTheme } from "@/theme";
import { formatReading } from "@/units";
import { clock, timeLabels } from "./clock";
import { valueRange } from "./span";

export interface Column {
  /** Seconds since the epoch, ascending. */
  times: number[];
  values: (number | null)[];
}

const LINE_PX = 2;
const AXIS_PX = 52;
const TIME_AXIS_PX = 34;
const LEAST_PX = 60;
const MARK_SPACE_PX = 78;
const FONT = '11px "Plex Mono", ui-monospace, monospace';

function css(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888888";
}

function latest({ values }: Column): number | null {
  const index = values.findLastIndex((value) => value !== null);
  return index < 0 ? null : index;
}

export function TimeChart({
  name,
  unit,
  digits,
  leastSpan,
  bounds,
  data,
  group,
  testId,
}: {
  name: string;
  unit: string;
  digits: number;
  /** The smallest span of the value axis, in `unit`. */
  leastSpan: number;
  /** What the value cannot leave. */
  bounds?: readonly [number, number];
  data: Column;
  group: string;
  testId?: string;
}) {
  const plot = useRef<HTMLDivElement>(null);
  const chart = useRef<uPlot | null>(null);
  const theme = useSyncExternalStore(watchAppliedTheme, appliedTheme);
  const [pointed, setPointed] = useState<number | null>(null);
  const current = useEffectEvent((): uPlot.AlignedData => [data.times, data.values]);

  // biome-ignore lint/correctness/useExhaustiveDependencies: uPlot takes its colours when it is made, so a new theme makes it anew
  useEffect(() => {
    const element = plot.current;
    if (element === null) {
      return;
    }
    const size = () => ({
      width: Math.max(element.clientWidth, LEAST_PX),
      height: Math.max(element.clientHeight, LEAST_PX),
    });
    const text = css("--text-3");
    const line = css("--line");
    const axis = {
      stroke: text,
      font: FONT,
      ticks: { show: false },
      grid: { stroke: line, width: 1 },
    };
    const instance = new uPlot(
      {
        ...size(),
        // To the right there is room for half of the last time.
        padding: [6, 30, 0, 0],
        legend: { show: false },
        cursor: {
          sync: { key: group },
          y: false,
          points: { size: 9, width: 2, stroke: css("--tile"), fill: css("--series") },
          drag: { x: false, y: false },
        },
        scales: {
          x: { time: true },
          y: { range: (_, low, high) => valueRange(low, high, leastSpan, bounds) },
        },
        axes: [
          {
            ...axis,
            size: TIME_AXIS_PX,
            space: MARK_SPACE_PX,
            values: (_, marks, __, ___, step) => timeLabels(marks, step),
          },
          { ...axis, size: AXIS_PX, values: (_, marks) => marks.map(axisNumber(digits)) },
        ],
        series: [
          {},
          {
            stroke: css("--series"),
            fill: `color-mix(in srgb, ${css("--series")} 10%, transparent)`,
            width: LINE_PX,
            spanGaps: true,
            points: { show: false },
          },
        ],
        hooks: {
          setCursor: [
            (self) => {
              setPointed(self.cursor.idx ?? null);
            },
          ],
        },
      },
      current(),
      element,
    );
    chart.current = instance;
    const observer = new ResizeObserver(() => {
      instance.setSize(size());
    });
    observer.observe(element);
    return () => {
      observer.disconnect();
      instance.destroy();
      chart.current = null;
    };
  }, [bounds, digits, group, leastSpan, theme]);

  useEffect(() => {
    chart.current?.setData([data.times, data.values]);
  }, [data]);

  const at = pointed !== null && pointed < data.times.length ? pointed : latest(data);
  const value = at === null ? null : data.values[at];
  const time = at === null ? null : data.times[at];

  const walk = (step: number) => {
    const instance = chart.current;
    const from = pointed ?? data.times.length - 1;
    const to = Math.min(Math.max(from + step, 0), data.times.length - 1);
    const moment = data.times[to];
    if (instance !== null && moment !== undefined) {
      instance.setCursor({ left: instance.valToPos(moment, "x"), top: 1 });
    }
  };

  return (
    <div className="time-chart" data-testid={testId}>
      <output className="time-chart-readout" aria-label={`${name}, ${unit}`}>
        <strong>{formatReading(value, digits)}</strong> {unit}
        <span>{typeof time === "number" ? clock(time) : ""}</span>
      </output>
      <div
        ref={plot}
        className="time-chart-plot"
        role="img"
        aria-label={`${name} over time, in ${unit}`}
        data-owns-arrows=""
        // biome-ignore lint/a11y/noNoninteractiveTabindex: the points are walked with the arrow keys
        tabIndex={0}
        onKeyDown={(event) => {
          const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
          if (step !== undefined) {
            event.preventDefault();
            walk(event.shiftKey ? step * 10 : step);
          }
        }}
        onBlur={() => {
          chart.current?.setCursor({ left: -10, top: -10 });
        }}
      />
    </div>
  );
}

/** Axis numbers with as many decimals as their marks need, and never more than the value has. */
function axisNumber(digits: number): (mark: number) => string {
  return (mark) => String(Number(mark.toFixed(digits)));
}

const MOST_ROWS = 200;

/** The chart's twin for a reader who wants numbers: the newest first, thinned to a page. */
export function TimeTable({
  name,
  unit,
  digits,
  data,
}: {
  name: string;
  unit: string;
  digits: number;
  data: Column;
}) {
  const every = Math.max(Math.ceil(data.times.length / MOST_ROWS), 1);
  const rows = data.times
    .map((time, index) => ({ time, value: data.values[index] ?? null }))
    .filter((row, index) => row.value !== null && index % every === 0)
    .reverse();
  return (
    <table className="data">
      <caption className="sr-only">{name}</caption>
      <thead>
        <tr>
          <th scope="col">Time</th>
          <th scope="col" className="number">
            {unit}
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map(({ time, value }) => (
          <tr key={time}>
            <td>{clock(time)}</td>
            <td className="number">{formatReading(value, digits)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
