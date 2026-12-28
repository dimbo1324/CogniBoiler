// A glyph beside a word. An icon never carries meaning on its own in this console — a control
// room is read at a glance and in a hurry — so assistive technology skips it and reads the text
// next to it.

import type { LucideProps } from "lucide-react";
import type { ComponentType } from "react";

import { cn } from "./cn";

export type IconGlyph = ComponentType<LucideProps>;
export type Tone = "plain" | "muted" | "accent" | "ok" | "warn" | "crit";

export const TONE_TEXT: Record<Tone, string> = {
  plain: "",
  muted: "text-ink-3",
  accent: "text-accent",
  ok: "text-ok",
  warn: "text-warn",
  crit: "text-crit",
};

export function Icon({
  glyph: Glyph,
  tone = "plain",
  spin = false,
  className,
}: {
  glyph: IconGlyph;
  tone?: Tone;
  spin?: boolean;
  className?: string;
}) {
  return (
    <Glyph
      className={cn("size-4 shrink-0", TONE_TEXT[tone], spin && "animate-spin", className)}
      strokeWidth={1.75}
      aria-hidden="true"
      focusable="false"
    />
  );
}
