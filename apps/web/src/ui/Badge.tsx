// A short state: the live connection, the PLC's mode, a severity. The words say what it is; the
// colour and the glyph only make it quicker to find.

import type { ReactNode } from "react";

import { cn } from "./cn";
import { Icon, type IconGlyph } from "./Icon";

export type BadgeTone = "neutral" | "accent" | "ok" | "warn" | "crit";

const TONE: Record<BadgeTone, string> = {
  neutral: "border-line bg-raised text-ink-2",
  accent: "border-accent/40 bg-accent/12 text-accent",
  ok: "border-ok/35 bg-ok/10 text-ok",
  warn: "border-warn/45 bg-warn/12 text-warn",
  crit: "border-transparent bg-crit text-on-crit",
};

export function Badge({
  tone = "neutral",
  glyph,
  label,
  spin = false,
  className,
  children,
}: {
  tone?: BadgeTone;
  glyph?: IconGlyph;
  /** A named badge is a state that changes on its own, so a screen reader hears it change. */
  label?: string;
  spin?: boolean;
  className?: string;
  children: ReactNode;
}) {
  const classes = cn(
    "inline-flex min-h-6 shrink-0 items-center gap-1.5 rounded-md border px-2 text-[0.75rem] font-medium whitespace-nowrap",
    TONE[tone],
    className,
  );
  const content = (
    <>
      {glyph && <Icon glyph={glyph} spin={spin} className="size-3.5" />}
      {children}
    </>
  );
  return label === undefined ? (
    <span className={classes}>{content}</span>
  ) : (
    <output className={classes} aria-label={label}>
      {content}
    </output>
  );
}
