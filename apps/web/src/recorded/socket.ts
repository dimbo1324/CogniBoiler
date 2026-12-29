// The gateway's WebSocket, played from a recording: the same handshake, then every frame when
// its moment comes. A visitor who comes in the middle gets the latest state of each channel and
// the PLC's events until then, so nothing on the console starts empty.

import type { SocketLike } from "../api/realtime";
import type { Channel, DataFrame } from "../api/types";
import type { Tape } from "./tape";

const CONNECTING = 0;
const OPEN = 1;
const CLOSED = 3;
/** How often it looks whether a frame is due; recorded frames are half a second apart. */
const LOOK_EVERY_MS = 50;
const NORMAL_CLOSURE = 1000;

/** State frames replace each other; an event is a thing of its own. */
function isState(frame: DataFrame): boolean {
  return frame.kind === "state" || frame.kind === "status";
}

/** What a client that subscribes now has to be told about the time before. */
export function catchUp(frames: readonly DataFrame[], nowMs: number): DataFrame[] {
  const past = frames.filter((frame) => frame.ts_ms <= nowMs);
  const newest = new Map(
    past.filter(isState).map((frame) => [`${frame.channel}:${frame.kind}`, frame] as const),
  );
  return [...past.filter((frame) => frame.kind === "event"), ...newest.values()];
}

export class RecordedSocket implements SocketLike {
  readyState = CONNECTING;
  onopen: SocketLike["onopen"] = null;
  onmessage: SocketLike["onmessage"] = null;
  onclose: SocketLike["onclose"] = null;
  onerror: SocketLike["onerror"] = null;
  private readonly tape: Tape;
  private timer: ReturnType<typeof setInterval> | null = null;

  constructor(tape: Tape) {
    this.tape = tape;
    // Like a real one it opens later, when its owner has had time to listen.
    queueMicrotask(() => {
      if (this.readyState === CONNECTING) {
        this.readyState = OPEN;
        this.onopen?.(new Event("open"));
      }
    });
  }

  send(text: string): void {
    const message = JSON.parse(text) as { type: string; channels?: Channel[] };
    if (message.type === "auth") {
      this.tell({ type: "welcome" });
    } else if (message.type === "subscribe") {
      this.tell({ type: "subscribed", channels: message.channels });
      this.play(new Set(message.channels));
    }
  }

  close(code = NORMAL_CLOSURE): void {
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
    this.readyState = CLOSED;
    this.onclose?.(new CloseEvent("close", { code }));
  }

  private play(channels: ReadonlySet<Channel>): void {
    const frames = this.tape.recording.frames.filter((frame) => channels.has(frame.channel));
    const nowMs = this.tape.now();
    for (const frame of catchUp(frames, nowMs)) {
      this.tell(frame);
    }
    let coming = frames.filter((frame) => frame.ts_ms > nowMs);
    this.timer = setInterval(() => {
      const now = this.tape.now();
      const due = coming.filter((frame) => frame.ts_ms <= now);
      coming = coming.slice(due.length);
      for (const frame of due) {
        this.tell(frame);
      }
    }, LOOK_EVERY_MS);
  }

  private tell(message: unknown): void {
    this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(message) }));
  }
}
