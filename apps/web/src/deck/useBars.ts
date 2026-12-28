// The bars above and below the workspace. Pinned they stay. Unpinned they fold away while the
// operator works, and come back at the edge of the window. With the workspace maximised there
// is no top bar at all, and the dock comes up from the lower edge.

import { useEffect, useRef, useState } from "react";

/** This close to an edge the pointer asks for the bar behind it [px]. */
const EDGE_PX = 20;
/** Work away from the edges for this long folds unpinned bars. */
const FOLD_AFTER_MS = 2_500;
/** A dock over a maximised workspace leaves sooner: it covers the work. */
const LEAVE_AFTER_MS = 900;
/** The height of an open bar, near enough: the pointer over it is not "away from the edge". */
const BAR_PX = 64;

export interface Bars {
  top: boolean;
  dock: boolean;
  /** Bring them back now, for a keyboard or a finger that has no edge to go to. */
  reveal: () => void;
}

export function useBars(pinned: boolean, maximised: boolean): Bars {
  const free = maximised || !pinned;
  const [folded, setFolded] = useState(maximised);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  // A change of the mode starts from what the mode is for.
  const mode = `${String(pinned)}:${String(maximised)}`;
  const [lastMode, setLastMode] = useState(mode);
  if (lastMode !== mode) {
    setLastMode(mode);
    setFolded(maximised);
  }

  useEffect(() => {
    if (!free) {
      return;
    }
    const stop = () => {
      if (timer.current !== null) {
        clearTimeout(timer.current);
        timer.current = null;
      }
    };
    const onMove = (event: PointerEvent) => {
      const reach = folded ? EDGE_PX : BAR_PX;
      const below = event.clientY >= window.innerHeight - reach;
      const above = !maximised && event.clientY <= reach;
      if (below || above) {
        stop();
        setFolded(false);
      } else if (!folded) {
        timer.current ??= setTimeout(
          () => {
            timer.current = null;
            setFolded(true);
          },
          maximised ? LEAVE_AFTER_MS : FOLD_AFTER_MS,
        );
      }
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => {
      window.removeEventListener("pointermove", onMove);
      stop();
    };
  }, [folded, free, maximised]);

  return {
    top: !maximised && !(free && folded),
    dock: !(free && folded),
    reveal: () => {
      setFolded(false);
    },
  };
}
