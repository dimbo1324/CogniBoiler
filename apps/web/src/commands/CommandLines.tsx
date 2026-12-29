// The commands given on this console, as a list with their answers.

import { Icon, type IconGlyph, type Tone } from "@/ui/Icon";
import { OkIcon, PendingIcon, RefusedIcon } from "@/ui/icons";
import { EmptyNote } from "@/ui/Note";
import { formatDateTime } from "@/units";
import { type Outcome, useCommandLog } from "./log";

const LOOK: Record<Outcome, { word: string; glyph: IconGlyph; tone: Tone }> = {
  running: { word: "On its way…", glyph: PendingIcon, tone: "muted" },
  accepted: { word: "Accepted.", glyph: OkIcon, tone: "ok" },
  refused: { word: "Refused:", glyph: RefusedIcon, tone: "crit" },
};

/** The commands given on this console, newest first, with their answers. */
export function CommandLines() {
  const entries = useCommandLog((state) => state.entries);
  if (entries.length === 0) {
    return <EmptyNote>Commands given on this console stand here with their answers.</EmptyNote>;
  }
  return (
    <ol className="rows">
      {entries.map(({ id, atMs, label, outcome, reason }) => {
        const look = LOOK[outcome];
        return (
          <li key={id} className="flex items-start gap-2" data-outcome={outcome}>
            <Icon
              glyph={look.glyph}
              tone={look.tone}
              spin={outcome === "running"}
              className="mt-0.5"
            />
            <div className="min-w-0">
              <p>{label}</p>
              <p className="text-ink-2">
                {look.word} {reason}
              </p>
              <p className="text-[0.75rem] text-ink-3">{formatDateTime(atMs)}</p>
            </div>
          </li>
        );
      })}
    </ol>
  );
}
