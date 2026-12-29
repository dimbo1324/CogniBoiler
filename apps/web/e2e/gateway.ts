// The gateway as a script sees it: one demo user, REST calls that must succeed, and the unit put
// back to where every demo starts. The README capture and the recorder drive the plant with it.

import { type APIRequestContext, expect, request } from "@playwright/test";

import type { PlcStatus } from "../src/api/types";
import { type DemoRole, demoPassword } from "./support";

export const WATTS_PER_MEGAWATT = 1e6;
export const NOMINAL_MW = 250;
const NOMINAL_SCENARIO = "steady_state";
/** The drum of a unit that tripped has to fill again before the PLC takes a reset. */
const RESET_PATIENCE_MS = 180_000;

export class Api {
  readonly token: string;
  private readonly context: APIRequestContext;

  private constructor(context: APIRequestContext, token: string) {
    this.context = context;
    this.token = token;
  }

  static async as(baseURL: string | undefined, role: DemoRole): Promise<Api> {
    const context = await request.newContext({ baseURL, ignoreHTTPSErrors: true });
    const login = await context.post("/auth/login", {
      data: { username: role, password: demoPassword(role) },
    });
    expect(login.ok(), `${role} signs in to the gateway`).toBe(true);
    const { access_token: token } = (await login.json()) as { access_token: string };
    return new Api(context, token);
  }

  private get headers() {
    return { Authorization: `Bearer ${this.token}` };
  }

  /** A POST the gateway must accept: a PLC refusal is a 200 with `accepted: false`. */
  async post(path: string, data: unknown = {}): Promise<void> {
    const reply = await this.context.post(path, { data, headers: this.headers });
    expect(reply.ok(), `POST ${path}`).toBe(true);
    const body = (await reply.json()) as { accepted?: boolean; reason?: string };
    expect(body.accepted ?? true, `POST ${path}: ${body.reason ?? ""}`).toBe(true);
  }

  async remove(path: string): Promise<void> {
    const reply = await this.context.delete(path, { headers: this.headers });
    expect(reply.ok(), `DELETE ${path}`).toBe(true);
  }

  async get<T>(path: string): Promise<T> {
    const reply = await this.context.get(path, { headers: this.headers });
    expect(reply.ok(), `GET ${path}`).toBe(true);
    return (await reply.json()) as T;
  }

  async close(): Promise<void> {
    await this.context.dispose();
  }
}

/** The unit at nominal load, no fault and no latched trip — what the demo starts from. */
export async function nominal(engineer: Api, speed: number): Promise<void> {
  await engineer.remove("/api/v1/simulation/faults");
  const plc = () => engineer.get<PlcStatus>("/api/v1/plc/status");
  // A reloaded scenario does not open a latched trip, so the unit is reset first, as soon
  // as the PLC allows it.
  await expect
    .poll(
      async () => {
        const { emergency_stop_active: tripped, reset_permitted: permitted } = await plc();
        return !tripped || permitted;
      },
      { timeout: RESET_PATIENCE_MS },
    )
    .toBe(true);
  if ((await plc()).emergency_stop_active) {
    await engineer.post("/api/v1/commands/reset");
  }
  await engineer.post("/api/v1/simulation/scenario", { name: NOMINAL_SCENARIO });
  await engineer.post("/api/v1/commands/load", { load_w: NOMINAL_MW * WATTS_PER_MEGAWATT });
  await engineer.post("/api/v1/simulation/resume");
  await engineer.post("/api/v1/simulation/speed", { speed_factor: speed });
}
