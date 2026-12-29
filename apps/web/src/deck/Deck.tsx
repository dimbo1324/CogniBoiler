// The console's shell. Every workspace is a slide on one deck; the window shows one of them and
// never scrolls. Going from one to another is a step sideways: arrow keys, the wings at the
// sides, a swipe, the dock, the map or an address. A workspace that has been visited keeps its
// state while it is out of sight, and React lets it rest: no timers, no requests, no drawing.

import { Activity, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router";

import { useDeck } from "@/store/deck";
import { usePreferences } from "@/store/preferences";
import { Icon } from "@/ui/Icon";
import { BackIcon, OnwardIcon } from "@/ui/icons";
import { DeckMap } from "./DeckMap";
import { Dock } from "./Dock";
import { arrived, type Ride, rideTo, standingAt, wrap } from "./ring";
import { useBars } from "./useBars";
import { useDeckKeys } from "./useDeckKeys";
import { useSideways } from "./useSideways";
import { StandingContext, type Workspace } from "./workspace";

/** Longer than any slide: the end of an animation may never be reported (a hidden tab). */
const SLIDE_OVER_MS = 700;

/** The asked step travels with the address, so a click across the seam keeps its direction. */
interface StepState {
  step?: number;
}

function rideName(ride: Ride, index: number): string | undefined {
  if (ride.from === null) {
    return undefined;
  }
  if (index === ride.at) {
    return ride.way > 0 ? "in-right" : "in-left";
  }
  return ride.way > 0 ? "out-left" : "out-right";
}

export function Deck({
  workspaces,
  topBar,
  strip,
  refusal,
}: {
  workspaces: readonly Workspace[];
  topBar: ReactNode;
  /** Stands above everything and never folds: the alarms. */
  strip: ReactNode;
  /** Shown instead of a workspace this user may not open. */
  refusal: ReactNode;
}) {
  const location = useLocation();
  const navigate = useNavigate();
  const count = workspaces.length;
  const index = workspaces.findIndex((workspace) => workspace.path === location.pathname);
  const current = Math.max(index, 0);
  const asked = (location.state as StepState | null)?.step;

  const [ride, setRide] = useState<Ride>(() => standingAt(current));
  const [visited, setVisited] = useState<ReadonlySet<number>>(() => new Set([current]));
  if (ride.at !== current) {
    setRide(rideTo(ride, current, count, asked));
    setVisited(new Set([...visited, current]));
  }

  const maximised = useDeck((state) => state.maximised);
  const setMaximised = useDeck((state) => state.setMaximised);
  const overlay = useDeck((state) => state.overlay);
  const closeOverlay = useDeck((state) => state.close);
  const pinned = usePreferences((state) => state.barsPinned);
  const bars = useBars(pinned, maximised);

  // Where the last step leads. The address follows a moment later, and a quick second step must
  // count from here.
  const aim = useRef(current);
  useEffect(() => {
    aim.current = current;
  }, [current]);

  const go = useCallback(
    (to: number, step?: number) => {
      const path = workspaces[to]?.path;
      if (path !== undefined) {
        aim.current = to;
        void navigate(path, { state: { step } satisfies StepState });
      }
    },
    [navigate, workspaces],
  );
  const step = useCallback(
    (by: 1 | -1) => {
      go(wrap(aim.current + by, count), by);
    },
    [count, go],
  );
  const stage = useRef<HTMLDivElement>(null);
  useDeckKeys(count, go, step);
  useSideways(stage, step);

  useEffect(() => {
    if (ride.from === null) {
      return;
    }
    const timer = setTimeout(() => {
      setRide(arrived);
    }, SLIDE_OVER_MS);
    return () => {
      clearTimeout(timer);
    };
  }, [ride]);

  const standings = useMemo(
    () => workspaces.map((workspace, i) => ({ workspace, number: i + 1 })),
    [workspaces],
  );
  const beside = (by: 1 | -1) => workspaces[wrap(current + by, count)]?.name ?? "";

  return (
    <div className="deck" data-maximised={maximised} data-dock={bars.dock ? "open" : "closed"}>
      <div className="fold" data-open={bars.top} inert={!bars.top}>
        <div>{topBar}</div>
      </div>
      {strip}
      <div ref={stage} className="stage">
        <Wing side="back" name={beside(-1)} onClick={() => step(-1)} hidden={maximised} />
        <main className="slides">
          {index < 0 && <div className="slide p-6">{refusal}</div>}
          {standings.map((standing, i) => {
            const { path, title, Content } = standing.workspace;
            const isHere = i === ride.at && index >= 0;
            const isLeaving = i === ride.from;
            if (!visited.has(i) || (index < 0 && i === 0 && visited.size === 1)) {
              return null;
            }
            return (
              <Activity key={path} mode={isHere || isLeaving ? "visible" : "hidden"}>
                <section
                  className="slide"
                  aria-label={title}
                  aria-hidden={!isHere}
                  inert={!isHere}
                  data-ride={rideName(ride, i)}
                  onAnimationEnd={(event) => {
                    if (event.target === event.currentTarget && isHere) {
                      setRide(arrived);
                    }
                  }}
                >
                  <StandingContext value={standing}>
                    <Content />
                  </StandingContext>
                </section>
              </Activity>
            );
          })}
        </main>
        <Wing side="onward" name={beside(1)} onClick={() => step(1)} hidden={maximised} />
      </div>
      <div className="fold" data-open={bars.dock} inert={!bars.dock}>
        <div>
          <Dock
            standings={standings}
            current={index}
            turn={ride.turn}
            maximised={maximised}
            onGo={go}
            onMaximise={() => {
              setMaximised(!maximised);
            }}
          />
        </div>
      </div>
      {!bars.dock && (
        <button
          type="button"
          onClick={bars.reveal}
          aria-label="Show the bars"
          className="absolute inset-x-0 bottom-0 z-20 mx-auto h-3 w-24 after:mx-auto after:block after:h-1 after:w-12 after:rounded-full after:bg-strong hover:after:bg-accent"
        />
      )}
      {overlay === "map" && (
        <DeckMap standings={standings} current={index} onGo={go} onClose={closeOverlay} />
      )}
      <p className="sr-only" role="status">
        {index >= 0 &&
          `${workspaces[index]?.title ?? ""}, workspace ${String(index + 1)} of ${String(count)}`}
      </p>
    </div>
  );
}

function Wing({
  side,
  name,
  hidden,
  onClick,
}: {
  side: "back" | "onward";
  name: string;
  hidden: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      className="wing"
      hidden={hidden}
      aria-label={side === "back" ? `Back to ${name}` : `On to ${name}`}
      onClick={onClick}
    >
      <Icon glyph={side === "back" ? BackIcon : OnwardIcon} className="size-5" />
      <span aria-hidden="true">{name}</span>
    </button>
  );
}
