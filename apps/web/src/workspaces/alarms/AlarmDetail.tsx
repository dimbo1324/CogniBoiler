// One alarm with everything known about it, in a drawer over the workspace.

import { useQuery } from "@tanstack/react-query";

import { fetchAlarm } from "@/api/endpoints";
import { queryKeys } from "@/api/queryKeys";
import { TitledLayer } from "@/ui/Dialog";
import { Facts } from "@/ui/Facts";
import { EmptyNote, ErrorOf } from "@/ui/Note";
import { formatDateTime, formatQuantity } from "@/units";
import { ALARM_STATE, alarmReading, alarmTitle } from "@/words/alarms";
import { sentence } from "@/words/instruments";

const ACTIONS: Record<string, string> = {
  emergency_stop: "The interlock trips the unit",
  warn: "None: a warning for the operator",
};

export function AlarmDetail({ alarmId, onClose }: { alarmId: number; onClose: () => void }) {
  const detail = useQuery({
    queryKey: queryKeys.alarms.detail(alarmId),
    queryFn: ({ signal }) => fetchAlarm(alarmId, signal),
  });
  const alarm = detail.data?.alarm;
  return (
    <TitledLayer
      kind="drawer"
      title={alarm ? alarmTitle(alarm) : "Alarm"}
      subtitle={alarm && `${sentence(alarm.severity)}: ${alarmReading(alarm)}`}
      className="w-[min(30rem,96vw)]"
      onClose={onClose}
    >
      {detail.isError && <ErrorOf error={detail.error} />}
      {detail.isPending && <EmptyNote>Loading…</EmptyNote>}
      {alarm && (
        <div className="flex flex-col gap-5">
          <Facts
            facts={[
              { name: "State", value: sentence(ALARM_STATE[alarm.state]) },
              { name: "Raised", value: formatDateTime(alarm.raised_at_ms) },
              { name: "Times raised", value: alarm.occurrence_count },
              { name: "What the PLC does", value: ACTIONS[alarm.action] ?? alarm.action },
              { name: "Comment", value: alarm.ack_comment || "—" },
              { name: "Condition", value: <code>{alarm.key}</code> },
            ]}
          />
          <section aria-label="Course of the alarm">
            <h3 className="mb-2 font-semibold">Course</h3>
            <ol className="rows">
              {detail.data?.transitions.map((transition) => (
                <li key={transition.id} className="border-l-2 border-strong pl-3">
                  <p>{sentence(ALARM_STATE[transition.to_state])}</p>
                  <p className="text-[0.75rem] text-ink-3">
                    {formatDateTime(transition.at_ms)} · {transition.actor} ·{" "}
                    {formatQuantity(transition.value, alarm.unit)}
                  </p>
                </li>
              ))}
            </ol>
          </section>
        </div>
      )}
    </TitledLayer>
  );
}
