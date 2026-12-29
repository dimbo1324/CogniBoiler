// The bar over the recorded console: what plays, where in it we are, what is happening and why
// it matters. It stays in sight, so nobody takes a recording for a live plant.

import { type CSSProperties, useEffect, useState, useSyncExternalStore } from "react";

import { Badge } from "@/ui/Badge";
import { Button } from "@/ui/Button";
import {
  ChooseIcon,
  FollowIcon,
  PauseIcon,
  RecordedIcon,
  ResetIcon,
  RunIcon,
  SourceIcon,
} from "@/ui/icons";
import { Segments } from "@/ui/Segments";
import { SOURCE_URL } from "./Incidents";
import { minutes } from "./minutes";
import type { Moment } from "./recording";
import { SPEEDS, type Speed, type Tape } from "./tape";

/** Four times a second is smooth for a bar of a few minutes. */
const LOOK_EVERY_MS = 250;
const SPEED_OPTIONS = SPEEDS.map((speed) => ({
  value: String(speed),
  label: `${String(speed)}×`,
}));

/** The time in the recording, as it goes. */
export function useTapeTime(tape: Tape): number {
  const [now, setNow] = useState(() => tape.now());
  useEffect(() => {
    const look = () => {
      setNow(tape.now());
    };
    look();
    const timer = setInterval(look, LOOK_EVERY_MS);
    const stop = tape.subscribe(look);
    return () => {
      clearInterval(timer);
      stop();
    };
  }, [tape]);
  return now;
}

export function momentAt(moments: readonly Moment[], nowMs: number): Moment | undefined {
  return moments.findLast((moment) => moment.atMs <= nowMs) ?? moments[0];
}

function Track({ tape, now, onJump }: { tape: Tape; now: number; onJump: (ms: number) => void }) {
  const { opensAtMs, endMs, moments } = tape.recording;
  // While the thumb is held it shows where it would jump, and jumps when it is let go.
  const [held, setHeld] = useState<number | null>(null);
  const at = held ?? now;
  const letGo = () => {
    if (held !== null) {
      onJump(held);
      setHeld(null);
    }
  };
  return (
    <div className="player-track">
      <input
        type="range"
        aria-label="Position in the recording"
        aria-valuetext={`${minutes(at - opensAtMs)} of ${minutes(endMs - opensAtMs)}`}
        min={opensAtMs}
        max={endMs}
        step={1000}
        value={at}
        onChange={(event) => {
          setHeld(Number(event.target.value));
        }}
        onPointerUp={letGo}
        onKeyUp={letGo}
        onBlur={letGo}
      />
      {moments.map(({ atMs, title }) => (
        <button
          key={atMs}
          type="button"
          className="player-mark"
          style={{ "--at": (atMs - opensAtMs) / (endMs - opensAtMs) } as CSSProperties}
          data-past={atMs <= at || undefined}
          title={`${minutes(atMs - opensAtMs)} ${title}`}
          aria-label={`Go to ${minutes(atMs - opensAtMs)}: ${title}`}
          onClick={() => {
            onJump(atMs);
          }}
        />
      ))}
    </div>
  );
}

export function PlayerBar({
  tape,
  now,
  moment,
  following,
  signedOut,
  onFollow,
  onJump,
  onChoose,
}: {
  tape: Tape;
  now: number;
  moment: Moment | undefined;
  following: boolean;
  signedOut: boolean;
  onFollow: (follow: boolean) => void;
  onJump: (ms: number) => void;
  onChoose: () => void;
}) {
  const { playing, speed } = useSyncExternalStore(tape.subscribe, tape.snapshot);
  const { title, opensAtMs, endMs } = tape.recording;
  const over = now >= endMs;
  return (
    <section className="player" aria-label="Recording">
      <div className="player-row">
        <Badge tone="accent" glyph={RecordedIcon}>
          Recording
        </Badge>
        <Button
          small
          glyph={ChooseIcon}
          title="Choose another incident"
          aria-label={`${title}: choose another incident`}
          onClick={onChoose}
        >
          <span className="player-title">{title}</span>
        </Button>
        <Button
          weight="primary"
          small
          glyph={over ? ResetIcon : playing ? PauseIcon : RunIcon}
          name={over ? "Play it again" : playing ? "Pause" : "Play"}
          onClick={() => {
            if (over) {
              onJump(opensAtMs);
              tape.play();
            } else if (playing) {
              tape.pause();
            } else {
              tape.play();
            }
          }}
        />
        <Track tape={tape} now={now} onJump={onJump} />
        <span className="font-mono text-[0.75rem] whitespace-nowrap text-ink-2">
          {minutes(now - opensAtMs)} / {minutes(endMs - opensAtMs)}
        </span>
        <Segments
          name="Playing speed"
          className="player-speed"
          options={SPEED_OPTIONS}
          value={String(speed)}
          onChoose={(value) => {
            tape.setSpeed(Number(value) as Speed);
          }}
        />
        <Button
          small
          weight="quiet"
          glyph={FollowIcon}
          className="aria-pressed:text-accent"
          aria-pressed={following}
          aria-label="Follow the story"
          title="Go by itself to the workspace where the story is"
          onClick={() => {
            onFollow(!following);
          }}
        >
          <span className="player-word">Follow the story</span>
        </Button>
        <a
          href={SOURCE_URL}
          className="player-source"
          aria-label="Source code"
          title="The source code on GitHub"
        >
          <SourceIcon className="size-4" aria-hidden="true" />
          <span className="player-word">Source code</span>
        </a>
      </div>
      <p className="player-line" role="status">
        {signedOut ? (
          <>
            <strong>Signed out.</strong> A recording has no accounts: type viewer, operator,
            engineer or admin and any password to see what that role finds.
          </>
        ) : (
          <>
            <strong>{moment?.title}</strong> {moment?.text}
          </>
        )}
      </p>
    </section>
  );
}
