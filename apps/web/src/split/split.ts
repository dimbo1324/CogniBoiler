// The curtain between two panes: how far it may be drawn, where it holds on to the middle, and
// when a pane that has become too narrow to use folds away into a rail.

export type Side = "first" | "second";

export interface Stage {
  /** Width of both panes together [px]. */
  width: number;
  /** The narrowest each pane may be [px]. */
  least: number;
}

export interface Drawn {
  /** Share of the first pane, 0..1. */
  share: number;
  folded: Side | null;
}

export const MIDDLE = 0.5;
/** This close to the middle the curtain holds on to it. */
const HOLD = 0.018;
/** Drawn this far past the narrowest width, a pane folds away [px]. */
const FOLD_PX = 40;

export function roomForBoth({ width, least }: Stage): boolean {
  return width >= least * 2;
}

/** Where a curtain drawn to `share` comes to rest. */
export function draw(share: number, stage: Stage): Drawn {
  if (!roomForBoth(stage)) {
    return { share: MIDDLE, folded: share < MIDDLE ? "first" : "second" };
  }
  const low = stage.least / stage.width;
  const fold = FOLD_PX / stage.width;
  if (share < low - fold) {
    return { share: low, folded: "first" };
  }
  if (share > 1 - low + fold) {
    return { share: 1 - low, folded: "second" };
  }
  const within = Math.min(Math.max(share, low), 1 - low);
  return { share: Math.abs(within - MIDDLE) <= HOLD ? MIDDLE : within, folded: null };
}

/**
 * Bring a folded pane back: both where there is room, else this one instead of the other. The
 * wish is kept as a share on this pane's side of the middle.
 */
export function unfold(kept: Drawn, folded: Side, stage: Stage): Drawn {
  if (roomForBoth(stage)) {
    return draw(kept.share, stage);
  }
  return { share: folded === "first" ? MIDDLE + HOLD : MIDDLE - HOLD, folded: null };
}

/**
 * What is shown of a remembered curtain on this stage: a window that has become too narrow for
 * two panes folds the less wanted one, and a wider one brings both back.
 */
export function onStage(kept: Drawn, stage: Stage): Drawn {
  if (kept.folded !== null || stage.width <= 0) {
    return kept;
  }
  return roomForBoth(stage)
    ? draw(kept.share, stage)
    : { share: kept.share, folded: kept.share < MIDDLE ? "first" : "second" };
}
