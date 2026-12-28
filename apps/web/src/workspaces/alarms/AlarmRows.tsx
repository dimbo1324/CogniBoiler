// Alarms as rows of two lines: what is wrong and how far, then since when and who has seen it.

import type { ReactNode } from "react";

import { isUnacknowledged } from "@/alarms/queries";
import { isCritical, severityGlyph, severityTone } from "@/alarms/severity";
import type { Alarm } from "@/api/types";
import { cn } from "@/ui/cn";
import { Icon } from "@/ui/Icon";
import { formatDateTime } from "@/units";
import { ALARM_STATE, alarmReading, alarmTitle } from "@/words/alarms";

export function AlarmRow({
  alarm,
  chosen = false,
  onChoose,
  action,
}: {
  alarm: Alarm;
  chosen?: boolean;
  onChoose: () => void;
  action?: ReactNode;
}) {
  const waiting = isUnacknowledged(alarm);
  const critical = isCritical(alarm.severity);
  return (
    <li
      data-testid={`alarm-${String(alarm.id)}`}
      className={cn(
        "flex items-start gap-2.5 rounded-md border border-line bg-raised px-2.5 py-2",
        waiting && (critical ? "border-crit bg-crit/12" : "border-warn/60"),
        waiting && critical && "flashing",
        chosen && "outline-2 outline-accent",
      )}
    >
      <Icon
        glyph={severityGlyph(alarm.severity)}
        tone={severityTone(alarm.severity)}
        className="mt-0.5"
      />
      <div className="min-w-0 flex-1">
        <button
          type="button"
          onClick={onChoose}
          className="block max-w-full truncate text-left font-semibold hover:underline"
        >
          {alarmTitle(alarm)}
        </button>
        <p className="text-ink-2">
          <span className="capitalize">{alarm.severity}</span> · {alarmReading(alarm)}
        </p>
        <p className="text-[0.75rem] text-ink-3">
          {formatDateTime(alarm.raised_at_ms)} · {ALARM_STATE[alarm.state]}
          {alarm.acknowledged_by && ` by ${alarm.acknowledged_by}`}
        </p>
      </div>
      {action}
    </li>
  );
}
