// The unit at a glance: the process, how the PLC stands, what is in alarm, what the early
// diagnosis thinks, and how the last quarter of an hour went.

import { Link } from "react-router";

import { isUnacknowledged, sortAlarms, useActiveAlarms } from "@/alarms/queries";
import { isCritical, severityGlyph, severityTone } from "@/alarms/severity";
import type { PlantState, PlcStatus } from "@/api/types";
import { Board } from "@/board/Board";
import { Spark } from "@/charts/Spark";
import { useLive } from "@/live/LiveProvider";
import { trendParameter } from "@/trends/parameters";
import { useTimeline } from "@/trends/useTimeline";
import { Badge } from "@/ui/Badge";
import { cn } from "@/ui/cn";
import { Facts } from "@/ui/Facts";
import { Icon } from "@/ui/Icon";
import {
  AlarmsIcon,
  DiagnosisIcon,
  EmergencyStopIcon,
  EventsIcon,
  OverviewIcon,
  PlcIcon,
  TrendsIcon,
  UnitIcon,
} from "@/ui/icons";
import { EmptyNote, ErrorNote } from "@/ui/Note";
import {
  formatDuration,
  formatQuantity,
  formatReading,
  fractionToPercent,
  wattsToMegawatts,
} from "@/units";
import { alarmReading, alarmTitle, resetBlockers, tripReason } from "@/words/alarms";
import { instrumentName, scenarioName } from "@/words/instruments";
import { PlcEvents } from "../control/PlcEvents";
import { PlcModeBadge } from "../control/PlcModeBadge";
import { DiagnosisBadge, DiagnosisState } from "../diagnosis/DiagnosisState";
import { faultName } from "../engineer/faults";
import { Mimic } from "./Mimic";

const SPARKS = ["electrical_power", "drum_pressure", "drum_level", "steam_temperature"] as const;

function PlcFacts({ plc }: { plc: PlcStatus | null }) {
  if (plc === null) {
    return <EmptyNote>Waiting for the PLC…</EmptyNote>;
  }
  const reason = tripReason(plc);
  const setpoints = plc.active_setpoints;
  return (
    <div className="flex flex-col gap-2.5">
      {reason !== null && (
        <ErrorNote glyph={EmergencyStopIcon} standing>
          {reason}.{" "}
          {plc.reset_permitted
            ? "The cause has cleared; an engineer may reset."
            : `A reset waits for: ${resetBlockers(plc).join("; ")}.`}
        </ErrorNote>
      )}
      <Facts
        facts={[
          {
            name: "Load demand",
            value: `${formatReading(wattsToMegawatts(plc.load_demand_w), 1)} MW`,
            testId: "plc-load-demand",
          },
          {
            name: "Ramped setpoint",
            value: `${formatReading(wattsToMegawatts(plc.load_setpoint_w), 1)} MW`,
          },
          { name: "Drum pressure", value: formatQuantity(setpoints.pressure_pa, "Pa") },
          { name: "Drum level", value: formatQuantity(setpoints.water_level_m, "m") },
          { name: "Main steam", value: formatQuantity(setpoints.steam_temp_k, "K") },
        ]}
      />
    </div>
  );
}

function AlarmList() {
  const { data = [], isError } = useActiveAlarms();
  if (isError) {
    return <ErrorNote>The alarms are missing: the alarm service did not answer.</ErrorNote>;
  }
  if (data.length === 0) {
    return <EmptyNote>No alarm stands.</EmptyNote>;
  }
  return (
    <ul className="rows">
      {sortAlarms(data).map((alarm) => {
        const waiting = isUnacknowledged(alarm);
        return (
          <li
            key={alarm.id}
            className={cn(
              "flex items-start gap-2 rounded-md px-1.5 py-1",
              waiting && isCritical(alarm.severity) && "flashing bg-crit/15",
            )}
          >
            <Icon
              glyph={severityGlyph(alarm.severity)}
              tone={severityTone(alarm.severity)}
              className="mt-0.5"
            />
            <span>
              <span className="font-semibold">{alarmTitle(alarm)}</span>, {alarmReading(alarm)}
              {waiting && <span className="text-ink-2">. Not acknowledged</span>}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

function AlarmCount() {
  const { data = [] } = useActiveAlarms();
  const critical = data.some((alarm) => isCritical(alarm.severity));
  return (
    <Badge tone={data.length === 0 ? "neutral" : critical ? "crit" : "warn"}>{data.length}</Badge>
  );
}

function UnitFacts({ plant }: { plant: PlantState }) {
  const { simulation, faults, performance, sensors, health } = plant;
  const doubtful = sensors.filter((sensor) => sensor.quality !== "good");
  const pace =
    simulation.run_state === "paused"
      ? "paused"
      : `${formatReading(simulation.speed_factor, 0)}× real time`;
  return (
    <Facts
      facts={[
        { name: "Scenario", value: scenarioName(simulation.scenario), testId: "scenario" },
        {
          name: "Plant time",
          value: `${formatDuration(simulation.simulation_time_s)}, ${pace}`,
        },
        {
          name: "Net efficiency",
          value: `${formatReading(fractionToPercent(performance.net_efficiency), 2)} %`,
        },
        { name: "Equipment health", value: `${formatReading(health.overall_health_pct, 1)} %` },
        {
          name: "Faults",
          value: faults.map((fault) => faultName(fault.kind)).join(", ") || "none",
          testId: "active-faults",
        },
        ...(doubtful.length > 0
          ? [
              {
                name: "Instruments",
                value: doubtful
                  .map((sensor) => `${instrumentName(sensor.sensor_id)} ${sensor.quality}`)
                  .join(", "),
              },
            ]
          : []),
      ]}
    />
  );
}

function RecentSpark({ id }: { id: (typeof SPARKS)[number] }) {
  // The four are in the table of parameters; a missing one is a mistake of this file.
  const parameter = trendParameter(id) as NonNullable<ReturnType<typeof trendParameter>>;
  const { data } = useTimeline(parameter, "15m");
  const { label, unit, digits, leastSpan } = parameter;
  return <Spark name={label} unit={unit} digits={digits} leastSpan={leastSpan} data={data} />;
}

export function Overview() {
  const { plant, plc, events } = useLive();
  return (
    <Board
      id="overview"
      specs={[
        {
          id: "process",
          title: "Process",
          glyph: OverviewIcon,
          at: [0, 0, 8, 6],
          least: [5, 4],
          tall: true,
          bodyClassName: "p-2! overflow-hidden!",
          content: plant ? (
            <Mimic plant={plant} plc={plc} />
          ) : (
            <EmptyNote status>Waiting for the first state of the plant…</EmptyNote>
          ),
        },
        {
          id: "plc",
          title: "PLC",
          glyph: PlcIcon,
          badge: <PlcModeBadge plc={plc} />,
          at: [8, 0, 4, 2],
          least: [3, 2],
          content: <PlcFacts plc={plc} />,
        },
        {
          id: "alarms",
          title: "Alarms",
          label: "Active alarms",
          glyph: AlarmsIcon,
          badge: <AlarmCount />,
          tools: (
            <Link to="/alarms" className="px-1.5 text-[0.75rem]">
              all
            </Link>
          ),
          at: [8, 2, 4, 2],
          least: [3, 2],
          content: <AlarmList />,
        },
        {
          id: "diagnosis",
          title: "Early diagnosis",
          glyph: DiagnosisIcon,
          badge: <DiagnosisBadge />,
          tools: (
            <Link to="/diagnosis" className="px-1.5 text-[0.75rem]">
              why
            </Link>
          ),
          at: [8, 4, 4, 2],
          least: [3, 2],
          content: <DiagnosisState brief />,
        },
        {
          id: "recent",
          title: "The last 15 minutes",
          glyph: TrendsIcon,
          at: [0, 6, 8, 2],
          least: [4, 2],
          content: (
            <div className="grid h-full grid-cols-[repeat(auto-fit,minmax(8rem,1fr))] gap-4">
              {SPARKS.map((id) => (
                <RecentSpark key={id} id={id} />
              ))}
            </div>
          ),
        },
        {
          id: "unit",
          title: "Unit",
          glyph: UnitIcon,
          at: [8, 6, 4, 2],
          least: [3, 2],
          content: plant ? <UnitFacts plant={plant} /> : <EmptyNote>Waiting…</EmptyNote>,
        },
        {
          id: "events",
          title: "PLC events",
          glyph: EventsIcon,
          at: [8, 6, 4, 2],
          least: [3, 2],
          shelved: true,
          content: <PlcEvents events={events} />,
        },
      ]}
    />
  );
}
