// The commands given on this console since sign-in, newest first, each with its answer. The
// audit log is the record; this is the operator's own memory of the last minutes.

import { create } from "zustand";

export type Outcome = "running" | "accepted" | "refused";

export interface CommandEntry {
  id: number;
  atMs: number;
  label: string;
  outcome: Outcome;
  /** Why it was refused. */
  reason: string;
}

interface CommandLog {
  entries: readonly CommandEntry[];
}

const KEPT = 30;

export const useCommandLog = create<CommandLog>()(() => ({ entries: [] }));

let nextId = 1;

export function commandGiven(label: string): number {
  const id = nextId;
  nextId += 1;
  const entry: CommandEntry = { id, atMs: Date.now(), label, outcome: "running", reason: "" };
  useCommandLog.setState(({ entries }) => ({ entries: [entry, ...entries].slice(0, KEPT) }));
  return id;
}

export function commandAnswered(id: number, outcome: Outcome, reason = ""): void {
  useCommandLog.setState(({ entries }) => ({
    entries: entries.map((entry) => (entry.id === id ? { ...entry, outcome, reason } : entry)),
  }));
}

/** What one user did is not shown to the next. */
export function forgetCommands(): void {
  useCommandLog.setState({ entries: [] });
}
