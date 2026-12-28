// Names and values under each other, and single figures with their unit.

import type { ReactNode } from "react";

import { cn } from "./cn";
import { TONE_TEXT, type Tone } from "./Icon";

export interface Fact {
  name: string;
  value: ReactNode;
  testId?: string;
}

/** A list of facts; two columns where the tile is wide enough. */
export function Facts({ facts, className }: { facts: readonly Fact[]; className?: string }) {
  return (
    <dl className={cn("facts", className)}>
      {facts.map(({ name, value, testId }) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd data-testid={testId}>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** One figure with its name and unit. */
export function Figure({
  name,
  value,
  unit,
  tone = "plain",
  note,
  className,
}: {
  name: string;
  value: string;
  unit?: string;
  tone?: Tone;
  note?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("min-w-0", className)}>
      <div className="truncate text-[0.75rem] text-ink-3">{name}</div>
      <div className={cn("truncate text-lg leading-tight font-semibold", TONE_TEXT[tone])}>
        {value}
        {unit && <span className="ml-1 text-[0.75rem] font-normal text-ink-2">{unit}</span>}
      </div>
      {note && <div className="truncate text-[0.75rem] text-ink-3">{note}</div>}
    </div>
  );
}

/** How much of a whole: a bar in the lighter step of its own colour. */
export function Meter({
  name,
  value,
  tone = "accent",
}: {
  name: string;
  /** 0..1 */
  value: number;
  tone?: "accent" | "warn" | "crit";
}) {
  const share = Math.min(Math.max(value, 0), 1);
  return (
    <>
      <meter className="sr-only" aria-label={name} max={100} value={Math.round(share * 100)} />
      <div className={cn("meter", TONE_TEXT[tone])} aria-hidden="true">
        <i style={{ width: `${String(share * 100)}%` }} />
      </div>
    </>
  );
}
