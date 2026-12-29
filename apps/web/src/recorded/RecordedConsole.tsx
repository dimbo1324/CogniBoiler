// The page of the recorded demo: the player's bar, and under it the console of the platform,
// which lives in the recording that is on. A jump starts the signed-in console afresh, because
// everything on it was built from the time before the jump; the address stays.

import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import type { RouterProviderProps } from "react-router";
import { useStore } from "zustand";

import { App } from "@/app/App";
import type { Visitor } from "./gateway";
import { Incidents } from "./Incidents";
import { COVERS, fetchRecording } from "./library";
import { momentAt, PlayerBar, useTapeTime } from "./PlayerBar";
import { Tape } from "./tape";
import { useFollowing } from "./useFollowing";

type Router = RouterProviderProps["router"];

interface Page {
  router: Router;
  visitor: Visitor;
  /** From now on the page lives in this recording. */
  onTape: (tape: Tape) => void;
  /** The incident named in the address, to be played without asking. */
  asked: string | null;
}

function Stage({
  tape,
  router,
  visitor,
  onChoose,
}: {
  tape: Tape;
  router: Router;
  visitor: Visitor;
  onChoose: () => void;
}) {
  const queryClient = useQueryClient();
  const { run } = useSyncExternalStore(tape.subscribe, tape.snapshot);
  const now = useTapeTime(tape);
  const moment = momentAt(tape.recording.moments, now);
  const role = useStore(visitor, (state) => state.role);
  const [following, setFollowing] = useFollowing(router, moment, role);
  // The bar ticks four times a second; the console under it has a pace of its own.
  const platform = useMemo(() => <App router={router} run={String(run)} />, [router, run]);

  // Like a film: it waits while nobody looks.
  useEffect(() => {
    let resume = false;
    const onVisibility = () => {
      if (document.hidden) {
        resume = tape.snapshot().playing;
        tape.pause();
      } else if (resume) {
        tape.play();
      }
    };
    // The page may have been opened in a tab nobody has looked at yet.
    onVisibility();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [tape]);

  return (
    <>
      <PlayerBar
        tape={tape}
        now={now}
        moment={moment}
        following={following}
        signedOut={role === null}
        onFollow={setFollowing}
        onJump={(ms) => {
          queryClient.clear();
          tape.jump(ms);
        }}
        onChoose={onChoose}
      />
      <div className="recorded-stage">{platform}</div>
    </>
  );
}

export function RecordedConsole({ router, visitor, onTape, asked }: Page) {
  const queryClient = useQueryClient();
  // Every tape put on has a number: the same incident chosen again is another showing.
  const [showing, setShowing] = useState<{ tape: Tape; number: number } | null>(null);
  const [choosing, setChoosing] = useState(asked === null);
  const [failed, setFailed] = useState<string | null>(null);

  // Recordings take a moment to arrive; only the one asked for last is put on.
  const asking = useRef(0);
  const show = async (id: string, playing: boolean) => {
    asking.current += 1;
    const mine = asking.current;
    try {
      const recording = await fetchRecording(id);
      if (mine !== asking.current) {
        return;
      }
      const tape = new Tape(recording);
      queryClient.clear();
      onTape(tape);
      setShowing({ tape, number: mine });
      setFailed(null);
      if (playing) {
        setChoosing(false);
        tape.play();
      }
    } catch (error) {
      if (mine === asking.current) {
        console.error("recorded demo:", error);
        setFailed("The recording did not load. Reload the page to try again.");
        setChoosing(true);
      }
    }
  };

  // The first one stands ready behind the question; the one the address names plays at once.
  // biome-ignore lint/correctness/useExhaustiveDependencies: once, when the page opens
  useEffect(() => {
    void show(asked ?? (COVERS[0]?.id as string), asked !== null);
  }, []);

  return (
    <div className="recorded">
      {showing === null ? (
        <p role="status" className="m-auto text-ink-2">
          {failed ?? "Loading the recording…"}
        </p>
      ) : (
        <Stage
          key={showing.number}
          tape={showing.tape}
          router={router}
          visitor={visitor}
          onChoose={() => {
            showing.tape.pause();
            setChoosing(true);
          }}
        />
      )}
      {choosing && (
        <Incidents
          failed={failed}
          onPlay={(id) => {
            void show(id, true);
          }}
          onClose={() => {
            setChoosing(false);
            showing?.tape.play();
          }}
        />
      )}
    </div>
  );
}
