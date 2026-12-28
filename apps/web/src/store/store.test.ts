import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useDeck } from "./deck";
import { notify, useNotices } from "./notices";
import { FIRST_CHOICES, usePreferences } from "./preferences";

const KEY = "cogniboiler.console";

function stored(): Record<string, unknown> {
  const text = window.localStorage.getItem(KEY) ?? "{}";
  return (JSON.parse(text) as { state?: Record<string, unknown> }).state ?? {};
}

async function readBack(value: string): Promise<void> {
  window.localStorage.setItem(KEY, value);
  await usePreferences.persist.rehydrate();
}

beforeEach(() => {
  window.localStorage.clear();
  usePreferences.setState(FIRST_CHOICES);
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("preferences", () => {
  it("start dark, sliding, with the bars in place", () => {
    expect(usePreferences.getState()).toMatchObject({
      theme: "dark",
      motion: "full",
      density: "roomy",
      barsPinned: true,
    });
  });

  it("are kept in the browser and found again", async () => {
    usePreferences.getState().choose({ theme: "light", hornVolume: 0.9 });
    usePreferences.getState().keepCurtain("alarms", { share: 0.3, folded: null });
    expect(stored()).toMatchObject({ theme: "light", hornVolume: 0.9 });

    const kept = window.localStorage.getItem(KEY) ?? "";
    usePreferences.setState(FIRST_CHOICES);
    await readBack(kept);
    expect(usePreferences.getState()).toMatchObject({
      theme: "light",
      hornVolume: 0.9,
      curtains: { alarms: { share: 0.3, folded: null } },
    });
  });

  it("of another version are dropped, not guessed at", async () => {
    await readBack(JSON.stringify({ state: { theme: "purple" }, version: 0 }));
    expect(usePreferences.getState().theme).toBe("dark");
  });

  it("survive what is no JSON at all", async () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    await readBack("{broken");
    expect(usePreferences.getState().theme).toBe("dark");
  });

  it("still apply when the browser refuses storage", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    usePreferences.getState().choose({ theme: "light" });
    expect(usePreferences.getState().theme).toBe("light");
  });

  it("put every board and curtain back at once, and leave the look alone", () => {
    const { choose, keepBoard, keepCurtain, forgetLayouts } = usePreferences.getState();
    choose({ density: "compact" });
    keepBoard("trends", { drum_level: { x: 0, y: 0, w: 4, h: 4, shelved: false } });
    keepCurtain("alarms", { share: 0.3, folded: null });
    forgetLayouts();
    expect(usePreferences.getState()).toMatchObject({
      boards: {},
      curtains: {},
      density: "compact",
    });
  });

  it("forget one board and keep the others", () => {
    const { keepBoard, forgetBoard } = usePreferences.getState();
    const place = { x: 0, y: 0, w: 4, h: 4, shelved: false };
    keepBoard("trends", { drum_level: place });
    keepBoard("overview", { process: place });
    forgetBoard("trends");
    expect(Object.keys(usePreferences.getState().boards)).toEqual(["overview"]);
  });
});

describe("notices", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    useNotices.setState({ notices: [] });
  });

  const titles = () => useNotices.getState().notices.map((notice) => notice.title);

  it("of success go away by themselves, a refusal stays until it is dismissed", () => {
    notify({ tone: "ok", title: "done" });
    notify({ tone: "crit", title: "refused" });
    expect(titles()).toEqual(["done", "refused"]);
    vi.advanceTimersByTime(60_000);
    expect(titles()).toEqual(["refused"]);
    useNotices.getState().dismiss(useNotices.getState().notices[0]?.id ?? 0);
    expect(titles()).toEqual([]);
  });

  it("never cover the workspace: the oldest gives way", () => {
    for (const title of ["1", "2", "3", "4", "5"]) {
      notify({ tone: "crit", title });
    }
    expect(titles()).toEqual(["2", "3", "4", "5"]);
  });
});

describe("the deck", () => {
  it("starts afresh for the next user", () => {
    const { setMaximised, open, want, reset } = useDeck.getState();
    setMaximised(true);
    open("settings");
    want({ board: "trends", tile: "nox" });
    reset();
    expect(useDeck.getState()).toMatchObject({ maximised: false, overlay: null, wanted: null });
  });
});
