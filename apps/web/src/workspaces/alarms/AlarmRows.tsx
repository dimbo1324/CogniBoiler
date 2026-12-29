// Alarms as rows of two lines: what is wrong and how far, then since when and who has seen it.

import type { ReactNode } from "react";

import { isUnacknowledged } from "@/alarms/queries";
import { isCritical, severityGlyph, severityTone } from "@/alarms/severity";
import type { Alarm } from "@/api/types";
import { cn } from "@/ui/cn";
import { Icon } from "@/ui/Icon";
import { formatDateTime } from "@/units";
import { ALARM_STATE, alarmReading, alarmTitle } from "@/words/alarms";

// One set each: two classes for the same property would leave the choice to the stylesheet.
const LOOK = {
  seen: "border-line bg-raised",
  warning: "border-warn/60 bg-raised",
  critical: "border-crit bg-crit/12",
};

export function AlarmRow({
  alarm,
  chosen = false,
  past = false,
  onChoose,
  action,
}: {
  alarm: Alarm;
  chosen?: boolean;
  /** In the history, where nothing asks for attention by flashing. */
  past?: boolean;
  onChoose: () => void;
  action?: ReactNode;
}) {
  const waiting = isUnacknowledged(alarm);
  const critical = isCritical(alarm.severity);
  // The state of a standing alarm ends with "acknowledged" already; that of a past one does not.
  const seenBy = alarm.state === "ACTIVE_ACK" ? " by" : ", acknowledged by";
  return (
    <li
      data-testid={`alarm-${String(alarm.id)}`}
      className={cn(
        "flex flex-wrap items-start gap-x-2.5 gap-y-1.5 rounded-md border px-2.5 py-2",
        LOOK[!waiting ? "seen" : critical ? "critical" : "warning"],
        waiting && critical && !past && "flashing",
        chosen && "outline-2 outline-accent",
      )}
    >
      {/* Where the words have no room beside the button, the button goes under them. */}
      <div className="flex min-w-0 grow basis-56 items-start gap-2.5">
        <Icon
          glyph={severityGlyph(alarm.severity)}
          tone={severityTone(alarm.severity)}
          className="mt-0.5"
        />
        <div className="min-w-0 flex-1">
          <button
            type="button"
            onClick={onChoose}
            className="block max-w-full text-left font-semibold hover:underline"
          >
            {alarmTitle(alarm)}
          </button>
          <p className="text-ink-2">
            <span className="capitalize">{alarm.severity}</span> · {alarmReading(alarm)}
          </p>
          <p className="text-[0.75rem] text-ink-3">
            {formatDateTime(alarm.raised_at_ms)} · {ALARM_STATE[alarm.state]}
            {alarm.acknowledged_by && `${seenBy} ${alarm.acknowledged_by}`}
          </p>
        </div>
      </div>
      {action && <div className="ml-auto">{action}</div>}
    </li>
  );
}
