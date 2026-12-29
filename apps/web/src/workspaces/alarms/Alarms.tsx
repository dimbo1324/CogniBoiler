// The alarms that stand now beside those of the past, with a curtain between them.

import { useQuery } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";

import {
  isUnacknowledged,
  sortAlarms,
  useAcknowledge,
  useAcknowledgeAll,
  useActiveAlarms,
} from "@/alarms/queries";
import { SEVERITIES } from "@/alarms/severity";
import { type AlarmHistoryFilter, fetchAlarmHistory } from "@/api/endpoints";
import { describeError } from "@/api/http";
import { queryKeys } from "@/api/queryKeys";
import type { AcknowledgeResponse } from "@/api/types";
import { WorkspaceHead } from "@/deck/WorkspaceHead";
import { useCan } from "@/session/SessionProvider";
import { SplitPane } from "@/split/SplitPane";
import { notify } from "@/store/notices";
import { Badge } from "@/ui/Badge";
import { Button } from "@/ui/Button";
import { Field, Select, TextInput } from "@/ui/Field";
import { Frame } from "@/ui/Frame";
import { AlarmsIcon, DoneIcon, HistoryIcon, SearchIcon } from "@/ui/icons";
import { EmptyNote, ErrorOf } from "@/ui/Note";
import { Pager } from "@/ui/Pager";
import { localInputToMs } from "@/units";
import { parameterName } from "@/words/instruments";
import { AlarmDetail } from "./AlarmDetail";
import { AlarmRow } from "./AlarmRows";

const HISTORY_PAGE = 25;
const LEAST_PANE_PX = 380;
// What the PLC watches; its instruments raise alarms of their own and are found by "any".
const WATCHED = [
  "pressure_pa",
  "pressure_rate_pa_s",
  "water_level_m",
  "water_temp_k",
  "flue_gas_temp_k",
  "steam_temp_k",
] as const;

interface Choosing {
  chosen: number | null;
  onChoose: (alarmId: number) => void;
}

function tell(answer: AcknowledgeResponse | undefined, error: unknown): void {
  if (error || answer?.accepted === false) {
    notify({
      tone: "crit",
      title: "Not acknowledged",
      text: error ? describeError(error) : answer?.reason,
    });
  }
}

function Standing({ chosen, onChoose }: Choosing) {
  const active = useActiveAlarms();
  const acknowledge = useAcknowledge();
  const acknowledgeAll = useAcknowledgeAll();
  const mayAcknowledge = useCan("acknowledge_alarms");
  const alarms = sortAlarms(active.data ?? []);
  const waiting = alarms.filter(isUnacknowledged).length;
  return (
    <Frame
      title="Active alarms"
      glyph={AlarmsIcon}
      badge={<Badge>{alarms.length}</Badge>}
      actions={
        mayAcknowledge && (
          <Button
            small
            glyph={DoneIcon}
            disabled={waiting === 0 || acknowledgeAll.isPending}
            onClick={() => {
              acknowledgeAll.mutate("", { onSettled: tell });
            }}
          >
            Acknowledge all ({waiting})
          </Button>
        )
      }
    >
      {active.isError && <ErrorOf error={active.error} />}
      {alarms.length === 0 && !active.isPending && !active.isError && (
        <EmptyNote>No alarm stands. Every watched value is within its limits.</EmptyNote>
      )}
      <ul className="rows">
        {alarms.map((alarm) => (
          <AlarmRow
            key={alarm.id}
            alarm={alarm}
            chosen={alarm.id === chosen}
            onChoose={() => {
              onChoose(alarm.id);
            }}
            action={
              mayAcknowledge &&
              isUnacknowledged(alarm) && (
                <Button
                  small
                  glyph={DoneIcon}
                  disabled={acknowledge.isPending}
                  onClick={() => {
                    acknowledge.mutate({ alarmId: alarm.id }, { onSettled: tell });
                  }}
                >
                  Acknowledge
                </Button>
              )
            }
          />
        ))}
      </ul>
    </Frame>
  );
}

function Past({ chosen, onChoose }: Choosing) {
  const [draft, setDraft] = useState({ severity: "", parameter: "", from: "", to: "" });
  const [filter, setFilter] = useState<AlarmHistoryFilter>({ limit: HISTORY_PAGE, offset: 0 });
  const page = useQuery({
    queryKey: queryKeys.alarms.history(filter),
    queryFn: ({ signal }) => fetchAlarmHistory(filter, signal),
  });
  const apply = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setFilter({
      severity: draft.severity as AlarmHistoryFilter["severity"],
      parameter: draft.parameter,
      fromMs: localInputToMs(draft.from),
      toMs: localInputToMs(draft.to),
      limit: HISTORY_PAGE,
      offset: 0,
    });
  };
  const set = (change: Partial<typeof draft>) => {
    setDraft({ ...draft, ...change });
  };
  const alarms = page.data?.items ?? [];
  const filtered = Boolean(filter.severity || filter.parameter || filter.fromMs || filter.toMs);
  return (
    <Frame title="Alarm history" glyph={HistoryIcon}>
      <form
        onSubmit={apply}
        aria-label="Alarm history filters"
        className="mb-3 grid grid-cols-[repeat(auto-fit,minmax(9.5rem,1fr))] items-end gap-2.5"
      >
        <Field label="Severity">
          <Select
            value={draft.severity}
            onChange={(event) => {
              set({ severity: event.target.value });
            }}
          >
            <option value="">any</option>
            {SEVERITIES.map((severity) => (
              <option key={severity} value={severity}>
                {severity}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Value">
          <Select
            value={draft.parameter}
            onChange={(event) => {
              set({ parameter: event.target.value });
            }}
          >
            <option value="">any</option>
            {WATCHED.map((parameter) => (
              <option key={parameter} value={parameter}>
                {parameterName(parameter)}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Raised from">
          <TextInput
            type="datetime-local"
            step={1}
            value={draft.from}
            onChange={(event) => {
              set({ from: event.target.value });
            }}
          />
        </Field>
        <Field label="Raised to">
          <TextInput
            type="datetime-local"
            step={1}
            value={draft.to}
            onChange={(event) => {
              set({ to: event.target.value });
            }}
          />
        </Field>
        <Button type="submit" glyph={SearchIcon}>
          Apply
        </Button>
      </form>
      {page.isError && <ErrorOf error={page.error} />}
      {page.data && alarms.length === 0 && (
        <EmptyNote>
          {filtered ? "No alarm answers these filters." : "No alarm has been raised yet."}
        </EmptyNote>
      )}
      <ul className="rows">
        {alarms.map((alarm) => (
          <AlarmRow
            key={alarm.id}
            past
            alarm={alarm}
            chosen={alarm.id === chosen}
            onChoose={() => {
              onChoose(alarm.id);
            }}
          />
        ))}
      </ul>
      <Pager
        offset={filter.offset}
        limit={filter.limit}
        total={page.data?.total ?? 0}
        onChange={(offset) => {
          setFilter({ ...filter, offset });
        }}
      />
    </Frame>
  );
}

export function Alarms() {
  const [chosen, setChosen] = useState<number | null>(null);
  return (
    <>
      <WorkspaceHead />
      <SplitPane
        id="alarms"
        least={LEAST_PANE_PX}
        first={{
          name: "Active alarms",
          content: <Standing chosen={chosen} onChoose={setChosen} />,
        }}
        second={{ name: "Alarm history", content: <Past chosen={chosen} onChoose={setChosen} /> }}
      />
      {chosen !== null && (
        <AlarmDetail
          alarmId={chosen}
          onClose={() => {
            setChosen(null);
          }}
        />
      )}
    </>
  );
}
