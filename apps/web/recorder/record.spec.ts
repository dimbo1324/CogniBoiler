// Records the incidents of the demo that needs no installation. Each story is played on a running
// stack through the gateway, by an operator and an engineer; what the live channels sent and what
// the REST routes know afterwards becomes one file in src/recorded/recordings/.
// `python dev_tools_scripts_runner.py recorded-demo record` runs this.

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { test } from "@playwright/test";

import { Api, nominal } from "../e2e/gateway";
import type {
  AlarmDetail,
  AlarmPage,
  AuditPage,
  Finding,
  Platform,
  ScenarioList,
  ScenarioRunPage,
  UserPage,
} from "../src/api/types";
import type { Cover } from "../src/recorded/library";
import { pack } from "../src/recorded/packed";
import { RECORDING_VERSION, type Recording } from "../src/recorded/recording";
import { Listener } from "./listener";
import { PAST_MS, Scene, SPEED, STORIES, type Story } from "./stories";

const OUT = resolve(process.env.RECORDINGS_DIR ?? "src/recorded/recordings");
/** The gateway's largest pages; no incident comes near them. */
const ALARM_PAGE = 1000;
const AUDIT_PAGE = 500;
const RUN_PAGE = 100;
const USER_PAGE = 50;

const commit = execFileSync("git", ["rev-parse", "--short", "HEAD"], { encoding: "utf-8" }).trim();

/**
 * What the REST routes know about the incident. Who signed in and how the unit was made ready
 * belongs to it too, since `preparedMs`.
 */
async function aftermath(admin: Api, preparedMs: number, startMs: number, endMs: number) {
  const range = `start_ms=${String(startMs)}&end_ms=${String(endMs)}`;
  const raised = await admin.get<AlarmPage>(
    `/api/v1/alarms/history?from_ms=${String(startMs)}&limit=${String(ALARM_PAGE)}`,
  );
  const alarms: AlarmDetail[] = [];
  for (const { id } of raised.items) {
    alarms.push(await admin.get<AlarmDetail>(`/api/v1/alarms/${String(id)}`));
  }
  const audit = await admin.get<AuditPage>(
    `/api/v1/audit?from_ms=${String(preparedMs)}&limit=${String(AUDIT_PAGE)}`,
  );
  const runs = await admin.get<ScenarioRunPage>(
    `/api/v1/simulation/runs?limit=${String(RUN_PAGE)}`,
  );
  const users = await admin.get<UserPage>(`/api/v1/users?limit=${String(USER_PAGE)}`);
  return {
    alarms,
    findings: await admin.get<Finding[]>(`/api/v1/insights/findings?${range}`),
    runs: runs.items.filter((run) => run.at_ms >= preparedMs),
    audit: audit.items,
    users: users.items,
    scenarios: await admin.get<ScenarioList>("/api/v1/simulation/scenarios"),
    platform: await admin.get<Platform>("/api/v1/platform"),
  };
}

/** One entry of a list to a line: a file git can show, and hardly larger. */
function written(recording: Recording): string {
  const lines = Object.entries(recording).map(([key, value]) => {
    const text = Array.isArray(value)
      ? `[\n${value.map((item) => JSON.stringify(item)).join(",\n")}\n]`
      : JSON.stringify(value).replaceAll("],[", "],\n[");
    return `${JSON.stringify(key)}: ${text}`;
  });
  return `{\n${lines.join(",\n")}\n}\n`;
}

/** The covers are read with the page, so they lie in a file of their own. */
function keepCover(cover: Cover): void {
  const path = join(OUT, "index.json");
  const known = existsSync(path) ? (JSON.parse(readFileSync(path, "utf-8")) as Cover[]) : [];
  const covers = STORIES.map(({ id }) =>
    id === cover.id ? cover : known.find((item) => item.id === id),
  ).filter((item) => item !== undefined);
  writeFileSync(path, `${JSON.stringify(covers, null, 2)}\n`);
}

async function record(story: Story, baseURL: string): Promise<void> {
  const preparedMs = Date.now();
  const operator = await Api.as(baseURL, "operator");
  const engineer = await Api.as(baseURL, "engineer");
  const admin = await Api.as(baseURL, "admin");
  await nominal(engineer, SPEED);
  await operator.post("/api/v1/alarms/ack-all");
  const listener = await Listener.open(baseURL, admin.token);
  try {
    const scene = new Scene(listener, operator, engineer);
    // The settling after a new start of the plant is no part of the story.
    await scene.until("a healthy unit", () => scene.healthy);
    const startMs = listener.nowMs;
    await scene.look(PAST_MS);
    const opensAtMs = listener.nowMs;
    await story.play(scene);
    const endMs = listener.nowMs;
    const recording: Recording = {
      version: RECORDING_VERSION,
      id: story.id,
      title: story.title,
      summary: story.summary,
      commit,
      startMs,
      opensAtMs,
      endMs,
      moments: scene.moments,
      events: listener.since(startMs, "plc", "event"),
      alarmChanges: listener.since(startMs, "alarms", "change"),
      ...(await aftermath(admin, preparedMs, startMs, endMs)),
      plant: pack(listener.since(startMs, "telemetry", "state")),
      plc: pack(listener.since(startMs, "plc", "status")),
      insight: pack(listener.since(startMs, "insights", "state")),
    };
    mkdirSync(OUT, { recursive: true });
    const text = written(recording);
    writeFileSync(join(OUT, `${story.id}.json`), text);
    keepCover({
      id: story.id,
      title: story.title,
      summary: story.summary,
      durationMs: endMs - opensAtMs,
    });
    console.log(
      `${story.id}: ${String(Math.round((endMs - opensAtMs) / 1000))} s, ` +
        `${String(Math.round(text.length / 1024))} KiB, ${String(scene.moments.length)} moments`,
    );
  } finally {
    listener.close();
    await nominal(engineer, 1);
    await Promise.all([operator.close(), engineer.close(), admin.close()]);
  }
}

for (const story of STORIES) {
  test(story.id, async ({ baseURL }) => {
    await record(story, baseURL as string);
  });
}
