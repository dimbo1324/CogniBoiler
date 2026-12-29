// Listens to the live channels of the gateway the way the console does, and keeps every frame.

import { expect } from "@playwright/test";

import { RealtimeClient } from "../src/api/realtime";
import type { Channel, DataFrame } from "../src/api/types";
import type { Timed } from "../src/recorded/packed";

const CHANNELS: readonly Channel[] = ["telemetry", "plc", "alarms", "insights"];
/** What the console asks for; the recording is to look like it. */
const RATE_HZ = 2;
const READY_MS = 30_000;

type FrameOf<C extends Channel, K extends string> = Extract<DataFrame, { channel: C; kind: K }>;

export class Listener {
  private readonly frames: DataFrame[] = [];
  private readonly client: RealtimeClient;

  private constructor(baseURL: string, token: string) {
    this.client = new RealtimeClient({
      url: `${baseURL.replace(/^http/u, "ws")}/ws`,
      channels: CHANNELS,
      maxRateHz: RATE_HZ,
      token: () => token,
      handlers: {
        frame: (frame) => {
          this.frames.push(frame);
        },
        state: () => undefined,
        // One token outlives a recording; a refused one means that something is wrong.
        unauthorized: () => Promise.resolve("ended"),
        resync: () => {
          throw new Error("the connection broke, and the recording has a hole");
        },
      },
    });
  }

  static async open(baseURL: string, token: string): Promise<Listener> {
    const listener = new Listener(baseURL, token);
    listener.client.start();
    await expect
      .poll(() => listener.newest("telemetry", "state") && listener.newest("plc", "status"), {
        timeout: READY_MS,
      })
      .toBeTruthy();
    return listener;
  }

  close(): void {
    this.client.stop();
  }

  /** The gateway's clock, as of its last frame. */
  get nowMs(): number {
    return this.frames.at(-1)?.ts_ms ?? 0;
  }

  newest<C extends Channel, K extends string>(channel: C, kind: K): FrameOf<C, K>["data"] | null {
    const found = this.frames.findLast((frame) => frame.channel === channel && frame.kind === kind);
    return (found?.data as FrameOf<C, K>["data"] | undefined) ?? null;
  }

  /** Every frame of one kind from a moment on. */
  since<C extends Channel, K extends string>(
    startMs: number,
    channel: C,
    kind: K,
  ): Timed<FrameOf<C, K>["data"]>[] {
    return this.frames
      .filter((frame) => frame.channel === channel && frame.kind === kind)
      .filter((frame) => frame.ts_ms >= startMs)
      .map((frame) => ({ atMs: frame.ts_ms, data: frame.data as FrameOf<C, K>["data"] }));
  }
}
