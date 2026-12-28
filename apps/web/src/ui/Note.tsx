// The one-line answers a tile gives instead of data: something failed, nothing is there yet, or
// here is a fact worth a frame. The glyph is a sibling of the text, so the line reads exactly
// as its words.

import type { ReactNode } from "react";

import { describeError } from "@/api/http";
import { cn } from "./cn";
import { Icon, type IconGlyph } from "./Icon";
import { CriticalIcon, InfoIcon, OkIcon } from "./icons";

const LINE = "flex items-start gap-2 [&>svg]:mt-0.5";

/**
 * A failure the operator must see. `role="alert"` interrupts a screen reader, which is right
 * for something that just happened; `standing` is for a condition that stays on the screen,
 * such as a latched trip, and would otherwise interrupt on every new reading.
 */
export function ErrorNote({
  children,
  glyph = CriticalIcon,
  standing = false,
}: {
  children: ReactNode;
  glyph?: IconGlyph;
  standing?: boolean;
}) {
  return (
    <p
      className={cn(LINE, "rounded-md border border-crit/45 bg-crit/10 px-2.5 py-1.5 text-ink")}
      role={standing ? "status" : "alert"}
    >
      <Icon glyph={glyph} tone="crit" />
      <span>{children}</span>
    </p>
  );
}

/** The same, for whatever the API client threw. */
export function ErrorOf({ error }: { error: unknown }) {
  return <ErrorNote>{describeError(error)}</ErrorNote>;
}

/**
 * Nothing to show. `status` announces it politely where the emptiness is news — a console
 * waiting for its first plant state — and stays off where it is the normal case.
 */
export function EmptyNote({
  children,
  glyph = InfoIcon,
  status = false,
}: {
  children: ReactNode;
  glyph?: IconGlyph;
  status?: boolean;
}) {
  return (
    <p className={cn(LINE, "text-ink-2")} {...(status ? { role: "status" } : {})}>
      <Icon glyph={glyph} tone="muted" />
      <span>{children}</span>
    </p>
  );
}

/** Good news worth a line. */
export function OkNote({ children }: { children: ReactNode }) {
  return (
    <p className={cn(LINE, "text-ink")} role="status">
      <Icon glyph={OkIcon} tone="ok" />
      <span>{children}</span>
    </p>
  );
}

/** A framed remark: a rule of this workspace, or why something is missing. */
export function InfoNote({
  children,
  glyph = InfoIcon,
}: {
  children: ReactNode;
  glyph?: IconGlyph;
}) {
  return (
    <p className={cn(LINE, "rounded-md border border-line bg-raised px-2.5 py-1.5")} role="status">
      <Icon glyph={glyph} tone="accent" />
      <span>{children}</span>
    </p>
  );
}
