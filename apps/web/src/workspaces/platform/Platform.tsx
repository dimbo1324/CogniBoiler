// The platform behind the plant: which services answer, how fresh the data is, and where else
// to look.

import { useQuery } from "@tanstack/react-query";

import { fetchPlatform } from "@/api/endpoints";
import { queryKeys } from "@/api/queryKeys";
import type { Platform as PlatformState } from "@/api/types";
import { Board } from "@/board/Board";
import { useLive } from "@/live/LiveProvider";
import { Badge, type BadgeTone } from "@/ui/Badge";
import { Facts } from "@/ui/Facts";
import { InfoIcon, LiveIcon, PlatformIcon } from "@/ui/icons";
import { EmptyNote, ErrorOf } from "@/ui/Note";
import { formatDateTime, formatReading } from "@/units";

const REFRESH_MS = 5_000;

const READINESS: Record<
  PlatformState["readiness"]["status"],
  { word: string; tone: BadgeTone; text: string }
> = {
  ready: { word: "ready", tone: "ok", text: "Ready: the database and every service answer." },
  degraded: {
    word: "degraded",
    tone: "warn",
    text: "Degraded: the gateway serves, but a service is down.",
  },
  not_ready: {
    word: "not ready",
    tone: "crit",
    text: "Not ready: the database is down, so nobody can sign in.",
  },
};

// What each component is for, in a few words.
const ROLE: Record<string, string> = {
  database: "Users, sessions, the audit log and the alarms",
  "physics-engine": "The plant itself",
  "plc-controller": "Control, interlocks and the trip latch",
  "alert-manager": "The life of every alarm",
  historian: "Recorded values and figures",
};

function Services({ state }: { state: PlatformState | undefined }) {
  if (state === undefined) {
    return <EmptyNote>Asking the gateway…</EmptyNote>;
  }
  const { readiness } = state;
  return (
    <>
      <p className="mb-2" data-testid="platform-status">
        {READINESS[readiness.status].text}
      </p>
      <table className="data">
        <thead>
          <tr>
            <th scope="col">Component</th>
            <th scope="col">State</th>
            <th scope="col" className="number">
              Answers in
            </th>
          </tr>
        </thead>
        <tbody>
          {readiness.components.map(({ name, state: up, required, latency_ms }) => (
            <tr
              key={name}
              data-testid={`component-${name}`}
              data-tone={up === "up" ? undefined : required ? "crit" : "warn"}
            >
              <td>
                {name}
                <div className="text-ink-3">{ROLE[name]}</div>
              </td>
              <td>{up}</td>
              <td className="number">
                {latency_ms === null ? "—" : `${formatReading(latency_ms, 1)} ms`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-[0.75rem] text-ink-3">
        Checked {formatDateTime(readiness.checked_at_ms)}.
      </p>
    </>
  );
}

export function Platform() {
  const { connection, plantReceivedAtMs, insight } = useLive();
  const platform = useQuery({
    queryKey: queryKeys.platform,
    queryFn: ({ signal }) => fetchPlatform(signal),
    refetchInterval: REFRESH_MS,
  });
  const state = platform.data;
  const age = state?.telemetry_age_s ?? null;
  const readiness = state && READINESS[state.readiness.status];
  return (
    <Board
      id="platform"
      specs={[
        {
          id: "services",
          title: "Services",
          glyph: PlatformIcon,
          badge: readiness && <Badge tone={readiness.tone}>{readiness.word}</Badge>,
          at: [0, 0, 7, 8],
          least: [4, 4],
          tall: true,
          content: (
            <>
              {platform.isError && <ErrorOf error={platform.error} />}
              <Services state={state} />
            </>
          ),
        },
        {
          id: "live",
          title: "Live data",
          glyph: LiveIcon,
          at: [7, 0, 5, 4],
          least: [3, 2],
          content: (
            <Facts
              facts={[
                { name: "This console", value: connection },
                {
                  name: "Latest state at the gateway",
                  value: age === null ? "—" : `${formatReading(age, 1)} s ago`,
                },
                { name: "Latest state on this page", value: formatDateTime(plantReceivedAtMs) },
                { name: "Consoles connected", value: state?.websocket_clients ?? "—" },
                {
                  name: "Early diagnosis",
                  value: insight?.available ? "running" : "not running, and not needed",
                },
              ]}
            />
          ),
        },
        {
          id: "elsewhere",
          title: "Where else to look",
          glyph: InfoIcon,
          at: [7, 4, 5, 4],
          least: [3, 2],
          content: (
            <dl className="flex flex-col gap-2.5">
              <div>
                <dt>
                  <a href="/docs" target="_blank" rel="noreferrer">
                    The gateway's API
                  </a>
                </dt>
                <dd className="text-ink-2">Every route with its schema, and a way to try it.</dd>
              </div>
              <div>
                <dt>Grafana and Prometheus</dt>
                <dd className="text-ink-2">
                  Dashboards of the process, the efficiency, the alarms and the platform, on ports
                  3000 and 9090 of the computer that runs the stack.
                </dd>
              </div>
              <div>
                <dt>OPC UA</dt>
                <dd className="text-ink-2">
                  The same plant for an industrial client: port 4840, path /cogniboiler.
                </dd>
              </div>
            </dl>
          ),
        },
      ]}
    />
  );
}
