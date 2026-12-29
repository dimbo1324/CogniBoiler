// A figure with the last quarter of an hour behind it, for a glance and not for reading off.
// The pointer still gets an answer: the value of the moment it is over.

import { useState } from "react";

import { formatReading } from "@/units";
import { clock } from "./clock";
import { valueRange } from "./span";
import type { Column } from "./TimeChart";

const WIDTH = 100;
const HEIGHT = 30;

export function Spark({
  name,
  unit,
  digits,
  leastSpan,
  data,
}: {
  name: string;
  unit: string;
  digits: number;
  leastSpan: number;
  data: Column;
}) {
  const [pointed, setPointed] = useState<number | null>(null);
  const points = data.times
    .map((time, index) => ({ time, value: data.values[index] ?? null }))
    .filter((point): point is { time: number; value: number } => point.value !== null);
  const first = points[0];
  const last = points[points.length - 1];
  const shown = (pointed === null ? undefined : points[pointed]) ?? last;
  const values = points.map((point) => point.value);
  const [low, high] = valueRange(
    first && Math.min(...values),
    first && Math.max(...values),
    leastSpan,
  );
  const span = Math.max((last?.time ?? 0) - (first?.time ?? 0), 1);
  const x = (time: number) => ((time - (first?.time ?? 0)) / span) * WIDTH;
  const y = (value: number) => HEIGHT - ((value - low) / (high - low)) * HEIGHT;
  const line = points
    .map(
      ({ time, value }, index) =>
        `${index ? "L" : "M"}${x(time).toFixed(2)} ${y(value).toFixed(2)}`,
    )
    .join("");

  return (
    <figure className="spark">
      <figcaption>
        <span className="truncate text-ink-3">{name}</span>
        {pointed !== null && shown && <span className="text-ink-3">{clock(shown.time)}</span>}
      </figcaption>
      <div className="truncate text-lg leading-tight font-semibold">
        {formatReading(shown?.value, digits)}
        <span className="ml-1 text-[0.75rem] font-normal text-ink-2">{unit}</span>
      </div>
      <svg
        viewBox={`0 0 ${String(WIDTH)} ${String(HEIGHT)}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={`${name}, the last 15 minutes`}
        onPointerMove={(event) => {
          const box = event.currentTarget.getBoundingClientRect();
          const wanted = (first?.time ?? 0) + ((event.clientX - box.left) / box.width) * span;
          const after = points.findIndex((point) => point.time >= wanted);
          setPointed(after < 0 ? null : after);
        }}
        onPointerLeave={() => {
          setPointed(null);
        }}
      >
        {points.length > 1 && (
          <>
            <path
              d={`${line}L${String(WIDTH)} ${String(HEIGHT)}L0 ${String(HEIGHT)}Z`}
              className="wash"
            />
            <path d={line} className="line" />
          </>
        )}
        {pointed !== null && shown && (
          <line x1={x(shown.time)} x2={x(shown.time)} y1={0} y2={HEIGHT} className="hair" />
        )}
      </svg>
    </figure>
  );
}
