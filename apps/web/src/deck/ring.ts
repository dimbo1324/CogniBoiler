// The deck's geometry: workspaces stand side by side on a ring, so the way from the last one
// leads on to the first. Pure numbers; Deck.tsx draws them.

export interface Ride {
  /** The workspace on screen. */
  at: number;
  /** The one sliding away, until its animation ends. */
  from: number | null;
  /** 1 when the deck moves on to the right, -1 when it goes back. */
  way: 1 | -1;
  /** Steps travelled since the start, never wrapped: the dial turns on instead of back. */
  turn: number;
}

export function wrap(index: number, count: number): number {
  return count <= 0 ? 0 : ((index % count) + count) % count;
}

/** Signed steps from one workspace to another by the shorter way round; a tie goes on. */
export function shortestWay(from: number, to: number, count: number): number {
  const onward = wrap(to - from, count);
  return onward > count / 2 ? onward - count : onward;
}

export function standingAt(index: number): Ride {
  return { at: index, from: null, way: 1, turn: index };
}

/**
 * Ride to another workspace. `asked` is the step the operator took (an arrow key, a wing): it
 * keeps its direction even across the seam between the last workspace and the first. Without
 * it the shorter way decides.
 */
export function rideTo(ride: Ride, to: number, count: number, asked?: number): Ride {
  if (to === ride.at) {
    return ride;
  }
  const steps =
    asked !== undefined && asked !== 0 && wrap(ride.at + asked, count) === to
      ? asked
      : shortestWay(ride.at, to, count);
  return { at: to, from: ride.at, way: steps < 0 ? -1 : 1, turn: ride.turn + steps };
}

/** The slide that left is out of sight. */
export function arrived(ride: Ride): Ride {
  return ride.from === null ? ride : { ...ride, from: null };
}
