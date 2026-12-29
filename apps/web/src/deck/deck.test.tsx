import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useEffect, useState } from "react";
import { MemoryRouter, useLocation } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useDeck } from "@/store/deck";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { AlarmsIcon, OverviewIcon, TrendsIcon } from "@/ui/icons";
import { CommandList } from "./CommandList";
import { type Command, find, rank } from "./commands";
import { Deck } from "./Deck";
import { scrollsSideways } from "./useSideways";
import { WorkspaceHead } from "./WorkspaceHead";
import { useStanding, type Workspace } from "./workspace";

const working = vi.hoisted(() => ({ names: new Set<string>() }));

/** Counts clicks, and says while it works: a hidden workspace must keep the one and stop the other. */
function Content() {
  const { workspace } = useStanding();
  const [count, setCount] = useState(0);
  useEffect(() => {
    working.names.add(workspace.name);
    return () => {
      working.names.delete(workspace.name);
    };
  }, [workspace.name]);
  return (
    <>
      <WorkspaceHead />
      <button
        type="button"
        onClick={() => {
          setCount(count + 1);
        }}
      >
        {workspace.name} count {count}
      </button>
      <input aria-label={`${workspace.name} field`} />
      <div data-owns-arrows="" tabIndex={-1} data-testid={`${workspace.name} chart`} />
    </>
  );
}

function workspace(path: string, name: string, glyph: Workspace["glyph"]): Workspace {
  return { path, name, title: `The ${name}`, purpose: `What ${name} is for`, glyph, Content };
}

const WORKSPACES = [
  workspace("/", "Overview", OverviewIcon),
  workspace("/trends", "Trends", TrendsIcon),
  workspace("/alarms", "Alarms", AlarmsIcon),
];

function Address() {
  return <span data-testid="address">{useLocation().pathname}</span>;
}

function renderDeck(path = "/") {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Deck
        workspaces={WORKSPACES}
        topBar={<header>top bar</header>}
        strip={<p>strip</p>}
        refusal={<p>not for you</p>}
      />
      <Address />
    </MemoryRouter>,
  );
}

const address = () => screen.getByTestId("address").textContent;
const dock = () => screen.getByRole("navigation", { name: "Workspaces" });
const here = () => within(dock()).getByRole("button", { current: "page" }).textContent;

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  useDeck.getState().reset();
  working.names.clear();
});

afterEach(cleanup);

describe("the deck", () => {
  it("shows the workspace of its address, numbered and named", () => {
    renderDeck("/trends");
    expect(here()).toBe("02Trends");
    const slide = screen.getByRole("region", { name: "The Trends" });
    expect(within(slide).getByRole("heading").textContent).toBe("The Trends");
    expect(slide.textContent).toContain("What Trends is for");
    expect(screen.getByText("The Trends, workspace 2 of 3")).toBeDefined();
  });

  it("goes round with the arrow keys, by number, and by the wings at its sides", async () => {
    renderDeck();
    await userEvent.keyboard("{ArrowRight}");
    expect(address()).toBe("/trends");
    await userEvent.keyboard("{ArrowLeft}{ArrowLeft}");
    expect(address()).toBe("/alarms");
    await userEvent.keyboard("1");
    expect(address()).toBe("/");
    await userEvent.keyboard("9");
    expect(address()).toBe("/");
    await userEvent.click(screen.getByRole("button", { name: "Back to Alarms" }));
    expect(address()).toBe("/alarms");
    await userEvent.click(screen.getByRole("button", { name: "On to Overview" }));
    expect(address()).toBe("/");
    await userEvent.click(within(dock()).getByRole("button", { name: "Trends" }));
    expect(address()).toBe("/trends");
  });

  it("counts a quick second step from where the first one leads", () => {
    renderDeck();
    act(() => {
      fireEvent.keyDown(window, { key: "ArrowRight" });
      fireEvent.keyDown(window, { key: "ArrowRight" });
    });
    expect(address()).toBe("/alarms");
  });

  it("leaves alone what is typed into a field and the arrows a control needs", async () => {
    renderDeck();
    await userEvent.type(screen.getByLabelText("Overview field"), "2m{ArrowRight}");
    expect(address()).toBe("/");
    expect(useDeck.getState().overlay).toBeNull();
    fireEvent.keyDown(screen.getByTestId("Overview chart"), { key: "ArrowRight" });
    expect(address()).toBe("/");
  });

  it("keeps the state of a workspace that is out of sight, and lets it rest", async () => {
    renderDeck();
    await userEvent.click(screen.getByRole("button", { name: "Overview count 0" }));
    expect([...working.names]).toEqual(["Overview"]);
    await userEvent.keyboard("2");
    // While the slide leaves both are on; afterwards only the one in sight works.
    await waitFor(
      () => {
        expect([...working.names]).toEqual(["Trends"]);
      },
      { timeout: 2_000 },
    );
    expect(screen.queryByRole("button", { name: "Overview count 1" })).toBeNull();
    await userEvent.keyboard("1");
    expect(screen.getByRole("button", { name: "Overview count 1" })).toBeDefined();
  });

  it("does not build a workspace nobody has opened", () => {
    renderDeck();
    expect(screen.queryByLabelText("Trends field")).toBeNull();
  });

  it("says why an address shows nothing", async () => {
    renderDeck("/access");
    expect(screen.getByText("not for you")).toBeDefined();
    expect(within(dock()).queryByRole("button", { current: "page" })).toBeNull();
    await userEvent.keyboard("1");
    expect(screen.queryByText("not for you")).toBeNull();
    expect(here()).toBe("01Overview");
  });

  it("gives a workspace the whole window with F and takes it back with Escape", async () => {
    renderDeck();
    const outOfReach = (text: string) => screen.getByText(text).closest("[inert]") !== null;
    expect(outOfReach("top bar")).toBe(false);
    await userEvent.keyboard("f");
    expect(outOfReach("top bar")).toBe(true);
    // The alarms stay whatever the window shows.
    expect(outOfReach("strip")).toBe(false);
    await userEvent.keyboard("{Escape}");
    expect(outOfReach("top bar")).toBe(false);
  });

  it("folds unpinned bars away while the operator works, and brings them back at the edge", () => {
    vi.useFakeTimers();
    try {
      usePreferences.getState().choose({ barsPinned: false });
      renderDeck();
      const bar = () => screen.getByText("top bar").closest(".fold") as HTMLElement;
      expect(bar().dataset.open).toBe("true");
      fireEvent.pointerMove(window, { clientY: 300 });
      act(() => {
        vi.advanceTimersByTime(5_000);
      });
      expect(bar().dataset.open).toBe("false");
      fireEvent.pointerMove(window, { clientY: 2 });
      expect(bar().dataset.open).toBe("true");
    } finally {
      vi.useRealTimers();
    }
  });

  it("opens the map with M; a number there goes to a workspace", async () => {
    renderDeck();
    await userEvent.keyboard("m");
    const map = screen.getByRole("dialog", { name: "Workspaces" });
    expect(within(map).getAllByRole("listitem")).toHaveLength(3);
    expect(map.textContent).toContain("What Alarms is for");
    await userEvent.keyboard("3");
    expect(address()).toBe("/alarms");
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("turns on a sideways wheel and a swipe, once for each", () => {
    renderDeck();
    const stage = screen.getByRole("main");
    fireEvent.wheel(stage, { deltaX: 5, deltaY: 0 });
    fireEvent.wheel(stage, { deltaX: 40, deltaY: 60 });
    expect(address()).toBe("/");
    fireEvent.wheel(stage, { deltaX: 80, deltaY: 0 });
    fireEvent.wheel(stage, { deltaX: 80, deltaY: 0 });
    expect(address()).toBe("/trends");
    fireEvent.touchStart(stage, { touches: [{ clientX: 100, clientY: 100 }] });
    fireEvent.touchEnd(stage, { changedTouches: [{ clientX: 220, clientY: 110 }] });
    expect(address()).toBe("/");
  });
});

describe("a sideways gesture", () => {
  it("belongs to what can still scroll that way", () => {
    document.body.innerHTML = '<div id="strip" style="overflow-x: auto"><p id="tile">x</p></div>';
    const strip = document.getElementById("strip") as HTMLElement;
    Object.defineProperty(strip, "scrollWidth", { value: 900 });
    Object.defineProperty(strip, "clientWidth", { value: 400 });
    const tile = document.getElementById("tile");
    expect(scrollsSideways(tile, 1)).toBe(true);
    expect(scrollsSideways(tile, -1)).toBe(false);
    strip.scrollLeft = 500;
    expect(scrollsSideways(tile, 1)).toBe(false);
    expect(scrollsSideways(tile, -1)).toBe(true);
    document.body.innerHTML = "";
  });
});

describe("the command list", () => {
  function command(
    name: string,
    group = "Workspace",
    words?: string,
  ): Command & { run: () => void } {
    return { id: name, group, name, words, glyph: OverviewIcon, run: vi.fn() };
  }
  const trends = command("Trends", "Workspace", "values over time");
  const pressure = command("Drum pressure", "Trend", "bar chart");
  const level = command("Drum level", "Trend", "m chart");
  const all = [trends, pressure, level];

  it("needs every typed word, and puts names that begin with it first", () => {
    expect(rank(level, "drum steam")).toBeNull();
    expect(find(all, "level").map((item) => item.name)).toEqual(["Drum level"]);
    expect(find(all, "tren").map((item) => item.name)).toEqual([
      "Trends",
      "Drum pressure",
      "Drum level",
    ]);
    expect(find(all, "")).toHaveLength(3);
  });

  it("is steered from the field and closes before it runs", async () => {
    const onClose = vi.fn();
    render(<CommandList commands={all} onClose={onClose} />);
    const field = screen.getByRole("combobox");
    expect(document.activeElement).toBe(field);
    await userEvent.type(field, "drum");
    const options = screen.getAllByRole("option");
    expect(options.map((option) => option.getAttribute("aria-selected"))).toEqual([
      "true",
      "false",
    ]);
    await userEvent.keyboard("{ArrowDown}");
    expect(field.getAttribute("aria-activedescendant")).toBe(options[1]?.id);
    await userEvent.keyboard("{ArrowDown}{ArrowUp}{Enter}");
    expect(level.run).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("says when nothing answers, and Enter then does nothing", async () => {
    const onClose = vi.fn();
    render(<CommandList commands={all} onClose={onClose} />);
    await userEvent.type(screen.getByRole("combobox"), "zzz{Enter}{ArrowDown}");
    expect(screen.getByText("Nothing found.")).toBeDefined();
    expect(onClose).not.toHaveBeenCalled();
  });
});
