import { describe, expect, it } from "vitest";

import {
  alike,
  arrange,
  COLUMNS,
  type Edge,
  freePlace,
  isFree,
  land,
  onBoard,
  type Placed,
  pull,
  ROWS,
  remember,
  shelve,
  sound,
  type Tiles,
  tidy,
  unshelve,
} from "./layout";

function tile(id: string, x: number, y: number, w: number, h: number, more = {}): Placed {
  return { id, x, y, w, h, minW: 2, minH: 2, shelved: false, ...more };
}

/** The whole board taken: a wide tile over two halves, and one more on the shelf. */
function fullBoard(): Tiles {
  return [
    tile("top", 0, 0, 12, 4),
    tile("left", 0, 4, 6, 4),
    tile("right", 6, 4, 6, 4),
    tile("spare", 0, 0, 4, 2, { shelved: true }),
  ];
}

function placeOf(tiles: Tiles | null, id: string): number[] | undefined {
  const found = tiles?.find((item) => item.id === id);
  return found && [found.x, found.y, found.w, found.h];
}

describe("a tile that is moved", () => {
  it("takes a free place and stays on the board", () => {
    const tiles = [tile("a", 0, 0, 4, 2), tile("b", 6, 0, 4, 2)];
    const landing = land(tiles, "a", 2, 40, { x: 3, y: 7 });
    expect(landing.outcome).toBe("moved");
    expect(landing.rect).toEqual({ x: 2, y: ROWS - 2, w: 4, h: 2 });
  });

  it("changes places with the tile under the pointer, sizes included", () => {
    const landing = land(fullBoard(), "left", 5, 0, { x: 8, y: 6 });
    expect(landing.outcome).toBe("swapped");
    const tiles = landing.outcome === "blocked" ? null : landing.tiles;
    expect(placeOf(tiles, "left")).toEqual([6, 4, 6, 4]);
    expect(placeOf(tiles, "right")).toEqual([0, 4, 6, 4]);
  });

  it("is blocked when one of the two would not fit", () => {
    const tiles = [tile("wide", 0, 0, 12, 4, { minW: 8 }), tile("small", 0, 4, 6, 4)];
    expect(land(tiles, "small", 0, -4, { x: 1, y: 1 }).outcome).toBe("blocked");
    expect(land(tiles, "unknown", 0, 0, { x: 0, y: 0 }).outcome).toBe("blocked");
  });
});

describe("a tile that is resized", () => {
  it("takes from its neighbour until that is at its smallest, then pushes it on", () => {
    const tiles = [tile("a", 0, 0, 4, 2), tile("b", 4, 0, 4, 2)];
    expect(placeOf(pull(tiles, "a", "e", 2, 0), "b")).toEqual([6, 0, 2, 2]);
    expect(placeOf(pull(tiles, "a", "e", 5, 0), "b")).toEqual([9, 0, 2, 2]);
  });

  it("pushes towards the near side too, and through more than one tile", () => {
    const tiles = [tile("a", 2, 0, 2, 2), tile("b", 4, 0, 2, 2), tile("c", 6, 0, 4, 2)];
    const pulled = pull(tiles, "c", "w", -2, 0);
    expect(placeOf(pulled, "a")).toEqual([0, 0, 2, 2]);
    expect(placeOf(pulled, "b")).toEqual([2, 0, 2, 2]);
    expect(placeOf(pulled, "c")).toEqual([4, 0, 6, 2]);
  });

  it("is refused when there is no room left to push into", () => {
    expect(pull(fullBoard(), "left", "e", 5, 0)).toBeNull();
    expect(pull(fullBoard(), "spare", "e", 1, 0)).toBeNull();
  });

  it("never gets smaller than its smallest size", () => {
    expect(placeOf(pull(fullBoard(), "top", "s", 0, -9), "top")).toEqual([0, 0, 12, 2]);
    expect(placeOf(pull(fullBoard(), "right", "w", 9, 0), "right")).toEqual([10, 4, 2, 4]);
  });

  it("moves both sides of a corner", () => {
    const tiles = [tile("a", 0, 0, 2, 2)];
    expect(placeOf(pull(tiles, "a", "se", 3, 1), "a")).toEqual([0, 0, 5, 3]);
  });
});

describe("the shelf", () => {
  it("gives a tile its old place back when that is still free", () => {
    const shelved = shelve(fullBoard(), "right");
    expect(isFree(shelved, { x: 6, y: 4, w: 6, h: 4 })).toBe(true);
    expect(placeOf(unshelve(shelved, "right"), "right")).toEqual([6, 4, 6, 4]);
  });

  it("finds another place when the old one is taken", () => {
    const tiles = [tile("a", 0, 0, 6, 8), tile("b", 0, 0, 4, 3, { shelved: true })];
    expect(placeOf(unshelve(tiles, "b"), "b")).toEqual([6, 0, 4, 3]);
  });

  it("shares the place of the largest tile on a full board", () => {
    const tiles = unshelve(fullBoard(), "spare");
    expect(placeOf(tiles, "top")).toEqual([0, 0, 6, 4]);
    expect(placeOf(tiles, "spare")).toEqual([6, 0, 6, 4]);
    expect(sound(tiles as Tiles)).toBe(true);
  });

  it("says so when nobody can spare a place", () => {
    const tight = [
      tile("a", 0, 0, 12, 8, { minW: 12, minH: 8 }),
      tile("b", 0, 0, 2, 2, { shelved: true }),
    ];
    expect(unshelve(tight, "b")).toBeNull();
    expect(unshelve(tight, "unknown")).toBeNull();
  });
});

describe("a tidied board", () => {
  it("has no free cell left beside its tiles", () => {
    const tiles = tidy(shelve(fullBoard(), "right"));
    expect(placeOf(tiles, "left")).toEqual([0, 4, 12, 4]);
    expect(freePlace(tiles, 1, 1)).toBeNull();
  });
});

describe("what is remembered", () => {
  it("comes back as it was", () => {
    const moved = shelve(fullBoard(), "left");
    expect(arrange(fullBoard(), remember(moved))).toEqual(moved);
  });

  it("is dropped as a whole when it no longer fits this console", () => {
    const defaults = fullBoard();
    const { top, ...others } = remember(defaults);
    expect(arrange(defaults, undefined)).toBe(defaults);
    expect(arrange(defaults, others)).toBe(defaults);
    expect(
      arrange(defaults, { ...others, top: { ...(top as NonNullable<typeof top>), h: 6 } }),
    ).toBe(defaults);
    expect(arrange(defaults, { ...others, top: { x: 0, y: 0, w: 1, h: 1, shelved: false } })).toBe(
      defaults,
    );
  });
});

// A small generator with a seed, so a failing board can be played again.
function numbers(seed: number): (below: number) => number {
  let state = seed;
  return (below) => {
    state = (state * 48_271) % 2_147_483_647;
    return state % below;
  };
}

describe("any sequence of changes", () => {
  it("leaves a board without overlaps and no tile below its smallest size", () => {
    const edges: Edge[] = ["n", "s", "e", "w", "ne", "nw", "se", "sw"];
    for (let seed = 1; seed <= 60; seed += 1) {
      const next = numbers(seed);
      let tiles: Tiles = fullBoard();
      for (let step = 0; step < 40; step += 1) {
        const id = (tiles[next(tiles.length)] as Placed).id;
        const [dx, dy] = [next(9) - 4, next(9) - 4];
        const landing = land(tiles, id, dx, dy, { x: next(COLUMNS), y: next(ROWS) });
        const changed = [
          () => (landing.outcome === "blocked" ? null : landing.tiles),
          () => pull(tiles, id, edges[next(edges.length)] as Edge, dx, dy),
          () => shelve(tiles, id),
          () => unshelve(tiles, id),
          () => tidy(tiles),
        ][next(5)]?.();
        tiles = changed ?? tiles;
        expect(sound(tiles), `seed ${String(seed)}, step ${String(step)}`).toBe(true);
        for (const item of tiles) {
          expect(item.w >= item.minW && item.h >= item.minH && onBoard(item)).toBe(true);
        }
      }
    }
  });
});

describe("two arrangements", () => {
  it("are alike when they show the same, wherever a shelved tile came from", () => {
    const board = fullBoard();
    expect(alike(board, fullBoard())).toBe(true);
    const elsewhere = board.map((item) => (item.id === "spare" ? { ...item, x: 5 } : item));
    expect(alike(elsewhere, board)).toBe(true);
    const moved = board.map((item) => (item.id === "top" ? { ...item, h: 3 } : item));
    expect(alike(moved, board)).toBe(false);
    expect(alike(shelve(board, "left"), board)).toBe(false);
  });
});
