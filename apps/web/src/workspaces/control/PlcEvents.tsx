// What the PLC did, as a list.

import type { PlcEvent } from "@/api/types";
import { cn } from "@/ui/cn";
import { TONE_TEXT } from "@/ui/Icon";
import { EmptyNote } from "@/ui/Note";
import { formatDateTime } from "@/units";
import { eventLine } from "@/words/events";

/** What the PLC did since this page was opened, newest first. */
export function PlcEvents({ events }: { events: readonly PlcEvent[] }) {
  if (events.length === 0) {
    return <EmptyNote>Nothing has happened since this page was opened.</EmptyNote>;
  }
  return (
    <ol className="rows">
      {events.map((event) => {
        const { text, by, tone } = eventLine(event);
        return (
          <li key={event.event_id} className="border-l-2 border-line pl-2.5">
            <p className={cn(tone === "crit" || tone === "warn" ? TONE_TEXT[tone] : "")}>{text}</p>
            <p className="text-[0.75rem] text-ink-3">
              {formatDateTime(event.timestamp_ms)}
              {by && ` · ${by}`}
            </p>
          </li>
        );
      })}
    </ol>
  );
}
