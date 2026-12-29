// The clock of a recording. It runs, stands, and jumps; whoever asks what time it is gets the
// moment of the recording and not of the visitor's watch.

import type { Opened } from "./recording";

export const SPEEDS = [0.5, 1, 2] as const;
export type Speed = (typeof SPEEDS)[number];

export interface TapeState {
  playing: boolean;
  speed: Speed;
  /** Grows with every jump. What was built on the time before the jump is built anew. */
  run: number;
}

export class Tape {
  readonly recording: Opened;
  private readonly wall: () => number;
  private readonly listeners = new Set<() => void>();
  private current: TapeState = { playing: false, speed: 1, run: 0 };
  /** Where the present stretch began, on both clocks. */
  private since: { wallMs: number; atMs: number };

  constructor(recording: Opened, wall: () => number = () => performance.now()) {
    this.recording = recording;
    this.wall = wall;
    this.since = { wallMs: wall(), atMs: recording.opensAtMs };
  }

  /** The time in the recording [UTC epoch ms]. */
  now(): number {
    const { playing, speed } = this.current;
    const goneMs = playing ? (this.wall() - this.since.wallMs) * speed : 0;
    return Math.min(Math.round(this.since.atMs + goneMs), this.recording.endMs);
  }

  get over(): boolean {
    return this.now() >= this.recording.endMs;
  }

  play(): void {
    this.change({ playing: true });
  }

  pause(): void {
    this.change({ playing: false });
  }

  setSpeed(speed: Speed): void {
    this.change({ speed });
  }

  jump(toMs: number): void {
    const { opensAtMs, endMs } = this.recording;
    this.since = { wallMs: this.wall(), atMs: Math.min(Math.max(toMs, opensAtMs), endMs) };
    this.current = { ...this.current, run: this.current.run + 1 };
    this.emit();
  }

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  readonly snapshot = (): TapeState => this.current;

  private change(change: Partial<TapeState>): void {
    this.since = { wallMs: this.wall(), atMs: this.now() };
    this.current = { ...this.current, ...change };
    this.emit();
  }

  private emit(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }
}
