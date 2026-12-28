import { describe, expect, it } from "vitest";

import { draw, MIDDLE, onStage, unfold } from "./split";

const WIDE = { width: 1200, least: 360 };
const NARROW = { width: 600, least: 360 };

describe("the curtain between two panes", () => {
  it("holds on to the middle when it is close to it", () => {
    expect(draw(0.51, WIDE)).toEqual({ share: MIDDLE, folded: null });
    expect(draw(0.55, WIDE)).toEqual({ share: 0.55, folded: null });
  });

  it("stops at the narrowest width of a pane, and folds it away beyond", () => {
    expect(draw(0.28, WIDE)).toEqual({ share: 0.3, folded: null });
    expect(draw(0.2, WIDE)).toEqual({ share: 0.3, folded: "first" });
    expect(draw(0.72, WIDE)).toEqual({ share: 0.7, folded: null });
    expect(draw(0.9, WIDE)).toEqual({ share: 0.7, folded: "second" });
  });

  it("leaves one pane where there is no room for two", () => {
    expect(draw(0.4, NARROW).folded).toBe("first");
    expect(draw(0.6, NARROW).folded).toBe("second");
  });

  it("brings a folded pane back, or changes the two over where only one fits", () => {
    const folded = { share: 0.6, folded: "first" } as const;
    expect(unfold(folded, "first", WIDE)).toEqual({ share: 0.6, folded: null });
    expect(onStage(unfold(folded, "first", NARROW), NARROW).folded).toBe("second");
    expect(onStage(unfold(folded, "second", NARROW), NARROW).folded).toBe("first");
  });

  it("remembers what the operator wanted while the window is too narrow", () => {
    const kept = { share: 0.6, folded: null };
    expect(onStage(kept, NARROW)).toEqual({ share: 0.6, folded: "second" });
    expect(onStage(kept, WIDE)).toEqual(kept);
    expect(onStage({ share: 0.6, folded: "first" }, WIDE).folded).toBe("first");
    expect(onStage(kept, { width: 0, least: 360 })).toBe(kept);
  });
});
