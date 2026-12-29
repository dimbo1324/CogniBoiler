// The gateway as the console finds it in a recording: every question of the REST contract gets
// the answer of that moment, and every command a refusal that says why. It answers through the
// console's own HTTP module, so what is on screen went the same way as with a real gateway.

import { createStore, type StoreApi } from "zustand/vanilla";

import type { Alarm, HistoryMeasurement, Role, TokenResponse } from "../api/types";
import { ROLES } from "../session/roles";
import { alarmsThen, alarmThen, findingsThen, historyThen, kpiThen } from "./past";
import type { Opened } from "./recording";
import type { Tape } from "./tape";

/** What the visitor is called on the console. */
const VISITOR = "visitor";
/** Longer than anybody watches; the console renews a session shortly before its end. */
const SESSION_MS = 12 * 3_600_000;
const DEFAULT_PAGE = 100;

export const READ_ONLY =
  "This is a recording: no command reaches a plant. Start the platform to run the unit yourself.";

/** Who is looking: a role, or nobody after signing out. There are no accounts to sign in to. */
export type Visitor = StoreApi<{ role: Role | null }>;

/** Everybody comes in as an administrator, who finds every workspace. */
export function newVisitor(): Visitor {
  return createStore(() => ({ role: "admin" as Role | null }));
}

interface Reply {
  status: number;
  body: unknown;
}

const ok = (body: unknown): Reply => ({ status: 200, body });

function problem(status: number, code: string, detail: string): Reply {
  return { status, body: { type: "about:blank", title: "Recorded demo", status, code, detail } };
}

function tokens(role: Role, nowMs: number): TokenResponse {
  return {
    access_token: "recorded",
    refresh_token: "",
    token_type: "bearer",
    expires_in: SESSION_MS / 1000,
    access_expires_at_ms: nowMs + SESSION_MS,
    session_expires_at_ms: nowMs + SESSION_MS,
    username: VISITOR,
    role,
  };
}

/** The parameters of a question, read the way the gateway reads them. */
class Asked {
  private readonly params: URLSearchParams;

  constructor(url: URL) {
    this.params = url.searchParams;
  }

  text(name: string): string {
    return this.params.get(name) ?? "";
  }

  number(name: string, otherwise: number): number {
    const text = this.params.get(name);
    return text === null ? otherwise : Number(text);
  }

  page<T>(all: readonly T[]) {
    const limit = this.number("limit", DEFAULT_PAGE);
    const offset = this.number("offset", 0);
    return { items: all.slice(offset, offset + limit), total: all.length, limit, offset };
  }

  /** Whether a time lies between two bounds, either of which may be missing. */
  spans(atMs: number, from: string, to: string): boolean {
    return atMs >= this.number(from, 0) && atMs <= this.number(to, Number.POSITIVE_INFINITY);
  }
}

function auditThen(recording: Opened, nowMs: number, asked: Asked) {
  const username = asked.text("username");
  const method = asked.text("method");
  const endpoint = asked.text("endpoint");
  return recording.audit
    .filter((entry) => entry.timestamp_ms <= nowMs)
    .filter((entry) => !username || entry.username === username)
    .filter((entry) => !method || entry.method === method)
    .filter((entry) => entry.endpoint.startsWith(endpoint))
    .filter((entry) => entry.response_status >= asked.number("min_status", 0))
    .filter((entry) => asked.spans(entry.timestamp_ms, "from_ms", "to_ms"))
    .sort((a, b) => b.timestamp_ms - a.timestamp_ms || b.id - a.id);
}

/** Open: not both cleared and acknowledged. */
function isOpen(alarm: Alarm): boolean {
  return alarm.state !== "CLEARED";
}

type Route = (recording: Opened, nowMs: number, asked: Asked) => unknown;

const ROUTES: Record<string, Route> = {
  "/api/v1/alarms": (recording, nowMs) => alarmsThen(recording, nowMs).filter(isOpen),
  "/api/v1/alarms/history": (recording, nowMs, asked) =>
    asked.page(
      alarmsThen(recording, nowMs).filter(
        (alarm) =>
          (!asked.text("severity") || alarm.severity === asked.text("severity")) &&
          (!asked.text("parameter") || alarm.parameter === asked.text("parameter")) &&
          asked.spans(alarm.raised_at_ms, "from_ms", "to_ms"),
      ),
    ),
  "/api/v1/history": (recording, nowMs, asked) =>
    historyThen(
      recording,
      asked.text("measurement") as HistoryMeasurement,
      asked.text("fields").split(","),
      asked.number("start_ms", 0),
      Math.min(asked.number("end_ms", nowMs), nowMs),
      asked.number("limit", DEFAULT_PAGE),
    ),
  "/api/v1/kpi": (recording, nowMs, asked) =>
    kpiThen(recording, asked.number("start_ms", 0), Math.min(asked.number("end_ms", nowMs), nowMs)),
  "/api/v1/insights/findings": (recording, nowMs, asked) =>
    findingsThen(recording, nowMs)
      .filter((finding) => asked.spans(finding.since_ms, "start_ms", "end_ms"))
      .slice(0, asked.number("limit", DEFAULT_PAGE)),
  "/api/v1/simulation/scenarios": (recording) => recording.scenarios,
  "/api/v1/simulation/runs": (recording, nowMs, asked) =>
    asked.page(
      recording.runs
        .filter((run) => run.at_ms <= nowMs)
        .sort((a, b) => b.at_ms - a.at_ms || b.id - a.id),
    ),
  "/api/v1/audit": (recording, nowMs, asked) => asked.page(auditThen(recording, nowMs, asked)),
  "/api/v1/users": (recording, _, asked) => asked.page(recording.users),
  "/api/v1/platform": ({ platform }, nowMs) => ({
    ...platform,
    readiness: { ...platform.readiness, checked_at_ms: nowMs },
  }),
};

const ALARM = /^\/api\/v1\/alarms\/(\d+)$/u;

function session(path: string, body: unknown, visitor: Visitor, nowMs: number): Reply {
  if (path === "/auth/logout") {
    visitor.setState({ role: null });
    return ok({ message: "Signed out." });
  }
  if (path === "/auth/login") {
    // The name of a role is an account of a recording, and any password opens it.
    const { username } = body as { username: string };
    const role = ROLES.find((item) => item === username);
    if (role === undefined) {
      return problem(401, "auth.invalid_credentials", "There is no such role.");
    }
    visitor.setState({ role });
  }
  const { role } = visitor.getState();
  return role === null
    ? problem(401, "auth.refresh_missing", "Nobody is signed in.")
    : ok(tokens(role, nowMs));
}

export function answer(
  tape: Tape,
  visitor: Visitor,
  method: string,
  url: URL,
  body: unknown,
): Reply {
  const nowMs = tape.now();
  const path = url.pathname;
  if (path.startsWith("/auth/")) {
    return session(path, body, visitor, nowMs);
  }
  if (method !== "GET") {
    return problem(409, "recording.read_only", READ_ONLY);
  }
  const id = ALARM.exec(path)?.[1];
  if (id !== undefined) {
    const alarm = tape.recording.alarms.find((detail) => detail.alarm.id === Number(id));
    const then = alarm && alarmThen(alarm, nowMs);
    return then ? ok(then) : problem(404, "alarms.not_found", "The alarm does not exist.");
  }
  const route = ROUTES[path];
  return route
    ? ok(route(tape.recording, nowMs, new Asked(url)))
    : problem(404, "recording.not_recorded", "The recording has no answer to this.");
}
