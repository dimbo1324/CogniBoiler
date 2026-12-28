// What the command list finds, and how a few typed letters pick from it.

import type { IconGlyph } from "@/ui/Icon";

export interface Command {
  id: string;
  group: string;
  name: string;
  /** More words it is found by. */
  words?: string;
  glyph: IconGlyph;
  run: () => void;
}

/**
 * How well a command answers what was typed: every typed word must appear. Words that begin the
 * name count most, then words that begin any word of it. `null` when one is missing.
 */
export function rank(command: Command, typed: string): number | null {
  const wanted = typed.toLowerCase().split(/\s+/u).filter(Boolean);
  const name = command.name.toLowerCase();
  const all = `${name} ${command.group.toLowerCase()} ${command.words?.toLowerCase() ?? ""}`;
  let score = 0;
  for (const word of wanted) {
    if (!all.includes(word)) {
      return null;
    }
    if (name.startsWith(word)) {
      score += 3;
    } else if (` ${all}`.includes(` ${word}`)) {
      score += 2;
    }
  }
  return score;
}

/** Commands that answer, the best first; equal ones keep their order. */
export function find(commands: readonly Command[], typed: string): Command[] {
  return commands
    .map((command, order) => ({ command, order, score: rank(command, typed) }))
    .filter((item): item is typeof item & { score: number } => item.score !== null)
    .sort((a, b) => b.score - a.score || a.order - b.order)
    .map(({ command }) => command);
}
