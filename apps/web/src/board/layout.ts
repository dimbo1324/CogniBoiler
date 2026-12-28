// Where tiles lie on a board, and what happens when one is moved, resized, put on the shelf or
// taken off it. Pure functions over a list of tiles: every one returns a new list in which no
// two tiles overlap, or says that the change has no room.

export const COLUMNS = 12;
export const ROWS = 8;

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** A tile's place as it is remembered. A shelved tile keeps the place it came from. */
export interface Spot extends Rect {
  shelved: boolean;
}

export interface Placed extends Spot {
  id: string;
  minW: number;
  minH: number;
}

export type Tiles = readonly Placed[];
/** Which sides move: "se" is the lower right corner. */
export type Edge = "n" | "s" | "e" | "w" | "ne" | "nw" | "se" | "sw";

type Axis = "x" | "y";
const LENGTH = { x: "w", y: "h" } as const;
const SHORTEST = { x: "minW", y: "minH" } as const;
const LIMIT = { x: COLUMNS, y: ROWS } as const;

export function overlap(a: Rect, b: Rect): boolean {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

export function onBoard({ x, y, w, h }: Rect): boolean {
  return x >= 0 && y >= 0 && w >= 1 && h >= 1 && x + w <= COLUMNS && y + h <= ROWS;
}

export function isFree(tiles: Tiles, rect: Rect, except?: string): boolean {
  return (
    onBoard(rect) &&
    tiles.every((tile) => tile.shelved || tile.id === except || !overlap(tile, rect))
  );
}

/** The first free place of this size, read like a page. */
export function freePlace(tiles: Tiles, w: number, h: number, except?: string): Rect | null {
  for (let y = 0; y + h <= ROWS; y += 1) {
    for (let x = 0; x + w <= COLUMNS; x += 1) {
      const rect = { x, y, w, h };
      if (isFree(tiles, rect, except)) {
        return rect;
      }
    }
  }
  return null;
}

function change(tiles: Tiles, id: string, spot: Partial<Spot>): Placed[] {
  return tiles.map((tile) => (tile.id === id ? { ...tile, ...spot } : tile));
}

function rectOf({ x, y, w, h }: Rect): Rect {
  return { x, y, w, h };
}

// ─── Moving ─────────────────────────────────────────────────────────────────

export type Landing =
  { outcome: "moved" | "swapped"; tiles: Tiles; rect: Rect } | { outcome: "blocked"; rect: Rect };

/**
 * Where a tile dropped `dx`, `dy` cells away lands. A free place takes it. Otherwise it changes
 * places with the tile under `cell`, sizes included, if each fits where the other was: a full
 * board can be rearranged without clearing it first.
 */
export function land(
  tiles: Tiles,
  id: string,
  dx: number,
  dy: number,
  cell: { x: number; y: number },
): Landing {
  const tile = tiles.find((item) => item.id === id && !item.shelved);
  if (tile === undefined) {
    return { outcome: "blocked", rect: { x: 0, y: 0, w: 1, h: 1 } };
  }
  const rect = {
    x: Math.min(Math.max(tile.x + dx, 0), COLUMNS - tile.w),
    y: Math.min(Math.max(tile.y + dy, 0), ROWS - tile.h),
    w: tile.w,
    h: tile.h,
  };
  if (isFree(tiles, rect, id)) {
    return { outcome: "moved", tiles: change(tiles, id, rect), rect };
  }
  const under = tiles.find(
    (item) => !item.shelved && item.id !== id && overlap(item, { ...cell, w: 1, h: 1 }),
  );
  if (under === undefined || !fits(tile, under) || !fits(under, tile)) {
    return { outcome: "blocked", rect };
  }
  const swapped = change(change(tiles, id, rectOf(under)), under.id, rectOf(tile));
  return { outcome: "swapped", tiles: swapped, rect: rectOf(under) };
}

function fits(tile: Placed, place: Rect): boolean {
  return tile.minW <= place.w && tile.minH <= place.h;
}

// ─── Resizing ───────────────────────────────────────────────────────────────

/**
 * Pull one side or corner of a tile by whole cells. Tiles in the way give up what they can
 * down to their smallest size, then move on and push the next ones. `null` when the board has
 * no room for it.
 */
export function pull(
  tiles: Tiles,
  id: string,
  edge: Edge,
  dx: number,
  dy: number,
): Placed[] | null {
  const next = new Map(tiles.filter((tile) => !tile.shelved).map((t) => [t.id, { ...t }]));
  const tile = next.get(id);
  if (tile === undefined) {
    return null;
  }
  if (edge.includes("e") || edge.includes("w")) {
    const sign = edge.includes("e") ? 1 : -1;
    stretch(tile, "x", sign, dx);
    if (!makeRoom(next, tile, "x", sign, new Set([id]))) {
      return null;
    }
  }
  if (edge.includes("n") || edge.includes("s")) {
    const sign = edge.includes("s") ? 1 : -1;
    stretch(tile, "y", sign, dy);
    if (!makeRoom(next, tile, "y", sign, new Set([id]))) {
      return null;
    }
  }
  const result = tiles.map((item) => next.get(item.id) ?? item);
  return sound(result) ? result : null;
}

/** Move the far side (sign 1) or the near side (sign -1) of a tile, within the board. */
function stretch(tile: Placed, axis: Axis, sign: 1 | -1, cells: number): void {
  const length = LENGTH[axis];
  const spare = tile[length] - tile[SHORTEST[axis]];
  if (sign > 0) {
    const room = LIMIT[axis] - tile[axis] - tile[length];
    tile[length] += Math.min(Math.max(cells, -spare), room);
  } else {
    const shift = Math.min(Math.max(cells, -tile[axis]), spare);
    tile[axis] += shift;
    tile[length] -= shift;
  }
}

function makeRoom(
  tiles: Map<string, Placed>,
  pusher: Placed,
  axis: Axis,
  sign: 1 | -1,
  settled: Set<string>,
): boolean {
  const length = LENGTH[axis];
  for (const other of tiles.values()) {
    if (other.id === pusher.id || !overlap(pusher, other)) {
      continue;
    }
    if (settled.has(other.id)) {
      return false;
    }
    const depth =
      sign > 0
        ? pusher[axis] + pusher[length] - other[axis]
        : other[axis] + other[length] - pusher[axis];
    const given = Math.min(depth, other[length] - other[SHORTEST[axis]]);
    other[length] -= given;
    other[axis] += sign > 0 ? depth : given - depth;
    if (!onBoard(other)) {
      return false;
    }
    settled.add(other.id);
    if (!makeRoom(tiles, other, axis, sign, settled)) {
      return false;
    }
  }
  return true;
}

/** No tile off the board, none on another. */
export function sound(tiles: Tiles): boolean {
  return tiles.every((tile) => tile.shelved || isFree(tiles, tile, tile.id));
}

// ─── The shelf ──────────────────────────────────────────────────────────────

export function shelve(tiles: Tiles, id: string): Placed[] {
  return change(tiles, id, { shelved: true });
}

/**
 * Take a tile off the shelf: back where it was if that is free, else wherever it fits, else
 * beside the largest tile that can spare half of its place. `null` when nothing can.
 */
export function unshelve(tiles: Tiles, id: string): Placed[] | null {
  const tile = tiles.find((item) => item.id === id);
  if (tile === undefined) {
    return null;
  }
  const place =
    (isFree(tiles, tile, id) ? rectOf(tile) : null) ??
    freePlace(tiles, tile.w, tile.h, id) ??
    freePlace(tiles, tile.minW, tile.minH, id);
  if (place !== null) {
    return change(tiles, id, { ...place, shelved: false });
  }
  const hosts = tiles
    .filter((item) => !item.shelved)
    .sort((a, b) => b.w * b.h - a.w * a.h || a.y - b.y || a.x - b.x);
  for (const host of hosts) {
    const shared = share(host, tile);
    if (shared !== null) {
      const [kept, given] = shared;
      return change(change(tiles, host.id, kept), id, { ...given, shelved: false });
    }
  }
  return null;
}

/** A tile this much wider than high, in cells, is split side by side; others top and bottom. */
const WIDE = 1.5;

/** Split a tile's place in two, if each part is large enough for its tile. */
function share(host: Placed, guest: Placed): [Rect, Rect] | null {
  const axes: Axis[] = host.w >= host.h * WIDE ? ["x", "y"] : ["y", "x"];
  for (const axis of axes) {
    const across = axis === "x" ? "y" : "x";
    const length = LENGTH[axis];
    const whole = host[length];
    const needed = guest[SHORTEST[axis]];
    if (whole < host[SHORTEST[axis]] + needed || host[LENGTH[across]] < guest[SHORTEST[across]]) {
      continue;
    }
    const given = Math.max(needed, Math.min(Math.floor(whole / 2), whole - host[SHORTEST[axis]]));
    const kept = whole - given;
    return [
      { ...rectOf(host), [length]: kept },
      { ...rectOf(host), [axis]: host[axis] + kept, [length]: given },
    ];
  }
  return null;
}

// ─── Tidying ────────────────────────────────────────────────────────────────

/** One cell to the right, down, to the left, up. */
const GROWTH = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
] as const;

/** Let every tile grow into the free space beside it, cell by cell and in turn. */
export function tidy(tiles: Tiles): Tiles {
  let current = tiles;
  let growing = true;
  while (growing) {
    growing = false;
    for (const { id } of tiles.filter((tile) => !tile.shelved)) {
      for (const [dx, dy] of GROWTH) {
        const tile = current.find((item) => item.id === id) as Placed;
        const grown = {
          x: tile.x + Math.min(dx, 0),
          y: tile.y + Math.min(dy, 0),
          w: tile.w + Math.abs(dx),
          h: tile.h + Math.abs(dy),
        };
        if (isFree(current, grown, id)) {
          current = change(current, id, grown);
          growing = true;
        }
      }
    }
  }
  return current;
}

// ─── What is remembered ─────────────────────────────────────────────────────

export type Arrangement = Readonly<Record<string, Spot>>;

/** Whether two arrangements of one board show the same. */
export function alike(a: Tiles, b: Tiles): boolean {
  return a.every((tile) => {
    const other = b.find((item) => item.id === tile.id);
    if (other === undefined || other.shelved !== tile.shelved) {
      return false;
    }
    const { x, y, w, h } = other;
    return tile.shelved || (tile.x === x && tile.y === y && tile.w === w && tile.h === h);
  });
}

export function remember(tiles: Tiles): Arrangement {
  return Object.fromEntries(
    tiles.map(({ id, shelved, ...tile }) => [id, { ...rectOf(tile), shelved }]),
  );
}

/**
 * The board as it was left. What was remembered may be older than the console: a tile it does
 * not know, or one that no longer fits, sends the whole board back to its first arrangement.
 */
export function arrange(defaults: Tiles, saved: Arrangement | undefined): Tiles {
  if (saved === undefined || defaults.some((tile) => saved[tile.id] === undefined)) {
    return defaults;
  }
  const tiles = defaults.map((tile) => ({ ...tile, ...(saved[tile.id] as Spot) }));
  const small = tiles.some((tile) => !tile.shelved && !fits(tile, tile));
  return small || !sound(tiles) ? defaults : tiles;
}
