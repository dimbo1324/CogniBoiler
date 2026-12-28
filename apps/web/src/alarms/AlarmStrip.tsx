// Above every workspace, in every mode: what is not acknowledged yet. A critical alarm flashes
// and sounds. Silence stops the sound for the alarms standing now; the next one sounds again.

import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router";

import { usePreferences } from "@/store/preferences";
import { cn } from "@/ui/cn";
import { Icon } from "@/ui/Icon";
import { AlarmsIcon, CriticalIcon, SilenceIcon } from "@/ui/icons";
import { alarmReading, alarmTitle } from "@/words/alarms";
import { Horn } from "./horn";
import { annunciating, isUnacknowledged, useActiveAlarms } from "./queries";

function counted(count: number, noun: string): string {
  return `${String(count)} ${noun}${count > 1 ? "s" : ""}`;
}

const STRIP_BUTTON =
  "inline-flex min-h-6 items-center gap-1.5 rounded border border-current px-2 font-semibold hover:bg-black/15";

export function AlarmStrip() {
  const { data: alarms = [] } = useActiveAlarms();
  const volume = usePreferences((state) => state.hornVolume);
  const [horn] = useState(() => new Horn());
  const [silenced, setSilenced] = useState<ReadonlySet<number>>(new Set());

  const critical = useMemo(() => annunciating(alarms), [alarms]);
  const waiting = alarms.filter(isUnacknowledged);
  const audible = critical.some((alarm) => !silenced.has(alarm.id));

  useEffect(() => {
    horn.volume = volume;
  }, [horn, volume]);

  useEffect(() => {
    if (audible) {
      horn.start();
    } else {
      horn.stop();
    }
  }, [audible, horn]);

  useEffect(
    () => () => {
      horn.dispose();
    },
    [horn],
  );

  const first = critical[0] ?? waiting[0];
  if (first === undefined) {
    return null;
  }
  return (
    <div
      className={cn("alarm-strip", critical.length > 0 && "flashing")}
      role="alert"
      aria-live="assertive"
    >
      <Icon glyph={critical.length > 0 ? CriticalIcon : AlarmsIcon} />
      <span className="min-w-0 truncate">
        <strong>
          {critical.length > 0
            ? counted(critical.length, "unacknowledged critical alarm")
            : counted(waiting.length, "unacknowledged alarm")}
        </strong>
        {` — ${alarmTitle(first)}: ${alarmReading(first)}`}
      </span>
      <Link to="/alarms" className={cn(STRIP_BUTTON, "text-current no-underline")}>
        Open alarms
      </Link>
      {audible && (
        <button
          type="button"
          className={STRIP_BUTTON}
          onClick={() => {
            setSilenced(new Set(critical.map((alarm) => alarm.id)));
          }}
        >
          <Icon glyph={SilenceIcon} className="size-3.5" />
          Silence
        </button>
      )}
    </div>
  );
}
