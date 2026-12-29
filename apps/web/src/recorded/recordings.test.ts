// The recordings that lie in the repository, held against the contract of today: a field the
// gateway has gained since would be missing from them, and the console would show a hole.

import { readdirSync, readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { WORKSPACES } from "@/workspaces/workspaces";
import { alarmThen, kpiThen } from "./past";
import { type Opened, open, type Recording } from "./recording";

const FOLDER = resolve("src/recorded/recordings");
const CONTRACT = resolve("../../shared/openapi/api-gateway.json");
/** The limit of the commit hook for a new file. */
const LARGEST_KIB = 500;
const BYTES_PER_KIB = 1024;

interface Schema {
  $ref?: string;
  type?: string;
  anyOf?: Schema[];
  items?: Schema;
  required?: string[];
  properties?: Record<string, Schema>;
}

const { components } = JSON.parse(readFileSync(CONTRACT, "utf-8")) as {
  components: { schemas: Record<string, Schema> };
};

function resolved(schema: Schema): Schema {
  const name = schema.$ref?.split("/").at(-1);
  return name === undefined ? schema : resolved(components.schemas[name] as Schema);
}

/** The paths where a value lacks what its schema requires. */
function missing(schema: Schema, value: unknown, path: string): string[] {
  const { anyOf, items, required = [], properties = {} } = resolved(schema);
  if (anyOf !== undefined) {
    const [nullable] = anyOf.filter((option) => option.type !== "null");
    return value === null || nullable === undefined ? [] : missing(nullable, value, path);
  }
  if (Array.isArray(value)) {
    return items === undefined
      ? []
      : value.flatMap((item, index) => missing(items, item, `${path}[${String(index)}]`));
  }
  if (typeof value !== "object" || value === null) {
    return value === undefined ? [path] : [];
  }
  const present = value as Record<string, unknown>;
  return Object.entries(properties)
    .filter(([key]) => key in present || required.includes(key))
    .flatMap(([key, item]) => missing(item, present[key], `${path}.${key}`));
}

function holes(name: string, values: readonly unknown[]): string[] {
  return [...new Set(values.flatMap((value) => missing({ $ref: name }, value, name)))];
}

const files = readdirSync(FOLDER).filter((name) => name !== "index.json");
const covers = JSON.parse(readFileSync(resolve(FOLDER, "index.json"), "utf-8")) as { id: string }[];

function read(file: string): Opened {
  return open(JSON.parse(readFileSync(resolve(FOLDER, file), "utf-8")) as Recording);
}

describe("the recordings of the demo", () => {
  it("are the ones the first page offers", () => {
    expect(covers.map(({ id }) => `${id}.json`).sort()).toEqual([...files].sort());
    expect(files.length).toBeGreaterThan(0);
  });

  it("have a check that notices a missing field", () => {
    const [state] = read(files[0] as string).plant;
    const { boiler, ...rest } = state?.data ?? {};
    expect(boiler).toBeDefined();
    expect(holes("PlantStateResponse", [rest])).toEqual(["PlantStateResponse.boiler"]);
  });

  describe.each(files)("%s", (file) => {
    const recording = read(file);
    const data = <T>(frames: readonly { data: T }[]) => frames.map((frame) => frame.data);

    it("is small enough for the repository", () => {
      const kib = statSync(resolve(FOLDER, file)).size / BYTES_PER_KIB;
      expect(kib).toBeLessThan(LARGEST_KIB);
    });

    it("has everything the contract asks for today", () => {
      expect(holes("PlantStateResponse", data(recording.plant))).toEqual([]);
      expect(holes("PLCStatusResponse", data(recording.plc))).toEqual([]);
      expect(holes("InsightResponse", data(recording.insight))).toEqual([]);
      expect(holes("AlarmDetailResponse", recording.alarms)).toEqual([]);
      expect(holes("FindingResponse", recording.findings)).toEqual([]);
      expect(holes("ScenarioRunResponse", recording.runs)).toEqual([]);
      expect(holes("AuditResponse", recording.audit)).toEqual([]);
      expect(holes("UserResponse", recording.users)).toEqual([]);
      expect(holes("ScenarioListResponse", [recording.scenarios])).toEqual([]);
      expect(holes("PlatformResponse", [recording.platform])).toEqual([]);
    });

    it("tells its story in order, and only where the console has a place for it", () => {
      const { moments, opensAtMs, endMs } = recording;
      const times = moments.map((moment) => moment.atMs);
      expect(times).toEqual([...times].sort((a, b) => a - b));
      expect(times[0]).toBeGreaterThanOrEqual(opensAtMs);
      expect(times.at(-1)).toBeLessThan(endMs);
      const paths = WORKSPACES.map((workspace) => workspace.path);
      expect(moments.filter((moment) => !paths.includes(moment.look))).toEqual([]);
    });

    it("has a past for the charts to begin with, and no hole", () => {
      const { plant, startMs, opensAtMs } = recording;
      expect(opensAtMs - startMs).toBeGreaterThan(60_000);
      const gaps = plant.slice(1).map((frame, i) => frame.atMs - (plant[i]?.atMs ?? 0));
      expect(Math.max(...gaps)).toBeLessThan(2_000);
      expect(kpiThen(recording, startMs, opensAtMs).net_efficiency).toBeGreaterThan(0.3);
    });

    it("tells every alarm so that its last state is the one the gateway knows", () => {
      for (const detail of recording.alarms) {
        const after = alarmThen(detail, Number.MAX_SAFE_INTEGER);
        expect(after?.alarm).toMatchObject({
          state: detail.alarm.state,
          acknowledged: detail.alarm.acknowledged,
          cleared: detail.alarm.cleared,
        });
      }
    });

    it("holds nobody's address and no secret", () => {
      const text = readFileSync(resolve(FOLDER, file), "utf-8");
      expect(text).not.toMatch(/password_hash|eyJ[\w-]+\.|refresh_token|@[\w-]+\.\w{2,}/u);
    });
  });
});
