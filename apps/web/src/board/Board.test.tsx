import { act, cleanup, fireEvent, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useDeck } from "@/store/deck";
import { useNotices } from "@/store/notices";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { button, region, renderWorkspace } from "@/test/page";
import { Board, type TileSpec } from "./Board";

// A board of two tiles side by side over a wide one, and a third on the shelf.
const SPECS: readonly TileSpec[] = [
  { id: "power", title: "Output", at: [0, 0, 6, 4], least: [3, 2], content: "output" },
  { id: "level", title: "Drum level", at: [6, 0, 6, 4], least: [3, 2], content: "level" },
  { id: "kpis", title: "KPIs", at: [0, 4, 12, 2], least: [4, 2], content: "kpis" },
  { id: "nox", title: "NOx", at: [0, 6, 4, 2], least: [3, 2], shelved: true, content: "nox" },
];
// A cell of 100 × 100 px, so the arithmetic of a drag can be read.
const BOX = { left: 0, top: 0, width: 1200, height: 800 } as DOMRect;

function place(title: string): string {
  const { style } = region(title);
  return ["--x", "--y", "--w", "--h"].map((name) => style.getPropertyValue(name)).join(" ");
}

const grip = (title: string) => button(region(title), `Arrange ${title}`);
const said = () => screen.getByRole("status").textContent;

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  useDeck.getState().reset();
  useNotices.setState({ notices: [] });
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(BOX);
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("Board", () => {
  it("shows its tiles in their places and the rest on the shelf", () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    expect(place("Output")).toBe("0 0 6 4");
    expect(place("KPIs")).toBe("0 4 12 2");
    expect(screen.queryByRole("region", { name: "NOx" })).toBeNull();
    expect(button(screen.getByRole("list", { name: "Shelf" }), "NOx")).toBeDefined();
  });

  it("moves and resizes a tile with the keys of its grip, and says where it is", async () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    grip("KPIs").focus();
    await userEvent.keyboard("{ArrowDown}");
    expect(place("KPIs")).toBe("0 5 12 2");
    expect(said()).toBe("KPIs: column 1, row 6.");
    await userEvent.keyboard("{Shift>}{ArrowLeft}{/Shift}");
    expect(place("KPIs")).toBe("0 5 11 2");
    expect(said()).toBe("KPIs: 11 by 2.");
  });

  it("lets two tiles change places on a full board", async () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    grip("Output").focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(place("Output")).toBe("6 0 6 4");
    expect(place("Drum level")).toBe("0 0 6 4");
  });

  it("says when there is no room, and leaves everything where it is", async () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    grip("Output").focus();
    await userEvent.keyboard("{ArrowUp}");
    expect(place("Output")).toBe("0 0 6 4");
    expect(said()).toBe("Output cannot move there.");
    expect(usePreferences.getState().boards.test).toBeUndefined();
  });

  it("is dragged by its title bar and dropped into cells", () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    const bar = region("KPIs").querySelector("header") as HTMLElement;
    fireEvent.pointerDown(bar, { button: 0, clientX: 600, clientY: 420 });
    fireEvent.pointerMove(bar, { clientX: 610, clientY: 605 });
    expect(region("KPIs").style.transform).toBe("translate(10px, 185px)");
    expect(place("KPIs")).toBe("0 4 12 2");
    fireEvent.pointerUp(bar);
    expect(region("KPIs").style.transform).toBe("");
    expect(place("KPIs")).toBe("0 6 12 2");
  });

  it("puts nothing down when the drag is broken off", () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    const bar = region("KPIs").querySelector("header") as HTMLElement;
    fireEvent.pointerDown(bar, { button: 0, clientX: 600, clientY: 420 });
    fireEvent.pointerMove(bar, { clientX: 600, clientY: 620 });
    fireEvent.pointerCancel(bar);
    expect(place("KPIs")).toBe("0 4 12 2");
  });

  it("pushes the neighbour when an edge is pulled", () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    const edge = region("Output").querySelector(".pull.e") as HTMLElement;
    fireEvent.pointerDown(edge, { button: 0, clientX: 600, clientY: 200 });
    fireEvent.pointerMove(edge, { clientX: 800, clientY: 200 });
    fireEvent.pointerUp(edge);
    expect(place("Output")).toBe("0 0 8 4");
    expect(place("Drum level")).toBe("8 0 4 4");
  });

  it("goes to the shelf and comes back into free space", async () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    await userEvent.click(button(region("Drum level"), "Put Drum level on the shelf"));
    expect(screen.queryByRole("region", { name: "Drum level" })).toBeNull();
    const shelf = screen.getByRole("list", { name: "Shelf" });
    await userEvent.click(button(shelf, "Drum level"));
    expect(place("Drum level")).toBe("6 0 6 4");
  });

  it("has nothing to remember once every tile is back in its first place", async () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    grip("KPIs").focus();
    await userEvent.keyboard("{ArrowDown}");
    expect(usePreferences.getState().boards.test).toBeDefined();
    await userEvent.keyboard("{ArrowUp}");
    expect(usePreferences.getState().boards.test).toBeUndefined();
  });

  it("is found again as it was left, and can be put back as at first", async () => {
    const { unmount } = renderWorkspace(<Board id="test" specs={SPECS} />);
    grip("Output").focus();
    await userEvent.keyboard("{ArrowRight}");
    unmount();
    renderWorkspace(<Board id="test" specs={SPECS} />);
    expect(place("Output")).toBe("6 0 6 4");
    await userEvent.click(screen.getByRole("button", { name: "Arrange the board as at first" }));
    expect(place("Output")).toBe("0 0 6 4");
    expect(screen.queryByRole("button", { name: /as at first/u })).toBeNull();
  });

  it("opens one tile over the whole board; Escape brings the others back", async () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    await userEvent.click(button(region("Output"), "Open Output over the whole board"));
    expect(place("Output")).toBe("0 0 12 8");
    expect(region("Drum level").hasAttribute("inert")).toBe(true);
    await userEvent.keyboard("{Escape}");
    expect(place("Output")).toBe("0 0 6 4");
    expect(region("Drum level").hasAttribute("inert")).toBe(false);
  });

  it("brings a tile somebody asked for by name", () => {
    renderWorkspace(<Board id="test" specs={SPECS} />);
    act(() => {
      useDeck.getState().want({ board: "test", tile: "nox" });
    });
    expect(region("NOx").dataset.called).toBe("true");
    expect(useDeck.getState().wanted).toBeNull();
  });

  it("makes room on a full board, or says that there is none", async () => {
    const full: readonly TileSpec[] = [
      { id: "a", title: "A", at: [0, 0, 12, 8], least: [12, 8], content: "a" },
      { id: "b", title: "B", at: [0, 0, 4, 2], least: [3, 2], shelved: true, content: "b" },
    ];
    renderWorkspace(<Board id="full" specs={full} />);
    await userEvent.click(button(screen.getByRole("list", { name: "Shelf" }), "B"));
    expect(screen.queryByRole("region", { name: "B" })).toBeNull();
    expect(useNotices.getState().notices[0]?.title).toBe("No room on the board");
  });
});

describe("a long shelf", () => {
  const MANY: readonly TileSpec[] = [
    ...SPECS.slice(0, 1),
    ...["A", "B", "C", "D"].map(
      (title): TileSpec => ({
        id: title,
        title,
        at: [0, 0, 4, 2],
        least: [3, 2],
        shelved: true,
        content: title,
      }),
    ),
  ];

  it("opens as a sheet and closes on Escape or a click elsewhere", async () => {
    renderWorkspace(<Board id="many" specs={MANY} />);
    const open = screen.getByRole("button", { name: "4 more on the shelf" });
    expect(open.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByRole("list", { name: "Shelf" })).toBeNull();

    await userEvent.click(open);
    expect(within(screen.getByRole("list", { name: "Shelf" })).getAllByRole("button")).toHaveLength(
      4,
    );
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("list", { name: "Shelf" })).toBeNull();

    await userEvent.click(open);
    await userEvent.click(screen.getByText("output"));
    expect(screen.queryByRole("list", { name: "Shelf" })).toBeNull();
  });

  it("gives a tile to the board", async () => {
    renderWorkspace(<Board id="many" specs={MANY} />);
    await userEvent.click(screen.getByRole("button", { name: "4 more on the shelf" }));
    await userEvent.click(button(screen.getByRole("list", { name: "Shelf" }), "C"));
    expect(region("C")).toBeDefined();
  });
});
