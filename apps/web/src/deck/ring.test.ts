import { describe, expect, it } from "vitest";

import { arrived, rideTo, shortestWay, standingAt, wrap } from "./ring";

const COUNT = 5;

describe("the ring of workspaces", () => {
  it("wraps in both directions", () => {
    expect([wrap(5, COUNT), wrap(-1, COUNT), wrap(12, COUNT), wrap(3, 0)]).toEqual([0, 4, 2, 0]);
  });

  it("takes the shorter way, and goes on when both are equal", () => {
    expect(shortestWay(0, 1, COUNT)).toBe(1);
    expect(shortestWay(0, 4, COUNT)).toBe(-1);
    expect(shortestWay(4, 0, COUNT)).toBe(1);
    expect(shortestWay(0, 2, 4)).toBe(2);
  });

  it("keeps the direction the operator asked for across the seam", () => {
    const last = standingAt(4);
    expect(rideTo(last, 0, COUNT, 1)).toMatchObject({ at: 0, from: 4, way: 1, turn: 5 });
    const first = standingAt(0);
    expect(rideTo(first, 1, 2, -1)).toMatchObject({ at: 1, way: -1, turn: -1 });
  });

  it("ignores an asked step that does not lead to the target", () => {
    expect(rideTo(standingAt(0), 4, COUNT, 1)).toMatchObject({ way: -1, turn: -1 });
  });

  it("stays put when nothing changes, and forgets the slide that left", () => {
    const here = standingAt(2);
    expect(rideTo(here, 2, COUNT)).toBe(here);
    expect(arrived(here)).toBe(here);
    expect(arrived(rideTo(here, 3, COUNT)).from).toBeNull();
  });
});
