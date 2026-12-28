import { act, cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { timeLabels } from "./clock";
import { Spark } from "./Spark";
import { valueRange } from "./span";
import { type Column, TimeChart, TimeTable } from "./TimeChart";

interface Options {
  axes: { stroke: string }[];
  hooks: { setCursor: ((self: { cursor: { idx: number | null } }) => void)[] };
}

const charts = vi.hoisted(() => ({
  made: [] as { options: unknown; data: unknown }[],
  destroyed: 0,
}));

vi.mock("uplot", () => ({
  default: class {
    constructor(options: unknown, data: unknown) {
      charts.made.push({ options, data });
    }
    setData(data: unknown) {
      const last = charts.made.at(-1);
      if (last !== undefined) {
        last.data = data;
      }
    }
    setSize() {
      return undefined;
    }
    destroy() {
      charts.destroyed += 1;
    }
  },
}));

const DATA: Column = {
  times: [1_789_700_000, 1_789_700_060, 1_789_700_120],
  values: [140, 141, null],
};

function chart(data: Column) {
  return (
    <TimeChart
      name="Drum pressure"
      unit="bar"
      digits={1}
      leastSpan={4}
      data={data}
      group="trends"
    />
  );
}

function lastOptions(): Options {
  return charts.made.at(-1)?.options as Options;
}

beforeEach(() => {
  charts.made.length = 0;
  charts.destroyed = 0;
});

afterEach(() => {
  cleanup();
  document.documentElement.removeAttribute("data-theme");
  document.documentElement.style.removeProperty("--text-3");
});

describe("TimeChart", () => {
  it("is drawn anew in the colours of a new theme", async () => {
    document.documentElement.setAttribute("data-theme", "dark");
    document.documentElement.style.setProperty("--text-3", "#eeeeee");
    render(chart(DATA));
    expect(lastOptions().axes[0]?.stroke).toBe("#eeeeee");

    await act(async () => {
      document.documentElement.style.setProperty("--text-3", "#111111");
      document.documentElement.setAttribute("data-theme", "light");
      await Promise.resolve();
    });
    expect(charts.destroyed).toBe(1);
    expect(charts.made).toHaveLength(2);
    expect(lastOptions().axes[0]?.stroke).toBe("#111111");
  });

  it("takes new points without being drawn anew", () => {
    const { rerender } = render(chart({ times: [], values: [] }));
    rerender(chart(DATA));
    expect(charts.made).toHaveLength(1);
    expect(charts.made[0]?.data).toEqual([DATA.times, DATA.values]);
  });

  it("reads out the latest value, or the one under the pointer", () => {
    render(chart(DATA));
    const readout = screen.getByRole("status", { name: "Drum pressure, bar" });
    // The newest point has no value: the last one that does is shown, with its own time.
    expect(readout.textContent).toContain("141.0 bar");
    act(() => {
      lastOptions().hooks.setCursor[0]?.({ cursor: { idx: 0 } });
    });
    expect(readout.textContent).toContain("140.0 bar");
    act(() => {
      lastOptions().hooks.setCursor[0]?.({ cursor: { idx: null } });
    });
    expect(readout.textContent).toContain("141.0 bar");
  });

  it("says that there is nothing to read", () => {
    render(chart({ times: [], values: [] }));
    expect(screen.getByRole("status").textContent).toBe("— bar");
  });
});

describe("TimeTable", () => {
  it("lists the same points, the newest first, without the gaps", () => {
    render(<TimeTable name="Drum pressure" unit="bar" digits={1} data={DATA} />);
    const table = screen.getByRole("table", { name: "Drum pressure" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows.map((row) => row.lastElementChild?.textContent)).toEqual(["141.0", "140.0"]);
  });

  it("thins a long range to a page", () => {
    const times = Array.from({ length: 1000 }, (_, index) => index);
    render(<TimeTable name="x" unit="m" digits={0} data={{ times, values: times }} />);
    expect(screen.getAllByRole("row").length).toBeLessThanOrEqual(201);
  });
});

describe("Spark", () => {
  it("shows the latest value over its line", () => {
    const { container } = render(
      <Spark name="Drum pressure" unit="bar" digits={1} leastSpan={4} data={DATA} />,
    );
    expect(container.textContent).toContain("141.0bar");
    expect(container.querySelector(".line")?.getAttribute("d")).toMatch(/^M0\.00 .+L100\.00 /u);
  });

  it("draws no line through nothing", () => {
    const { container } = render(
      <Spark name="x" unit="m" digits={1} leastSpan={1} data={{ times: [], values: [] }} />,
    );
    expect(container.textContent).toContain("—");
    expect(container.querySelector("path")).toBeNull();
  });
});

describe("the value axis", () => {
  it("keeps a steady value steady", () => {
    // A scatter of 0.2 bar on an axis of at least 4 bar.
    expect(valueRange(139.9, 140.1, 4)).toEqual([138, 142]);
  });

  it("grows with the values, with some air around them", () => {
    const [low, high] = valueRange(100, 200, 4);
    expect(low).toBeCloseTo(88);
    expect(high).toBeCloseTo(212);
  });

  it("does not go below nothing, or beyond what a value can be", () => {
    expect(valueRange(0, 0, 10)).toEqual([0, 10]);
    expect(valueRange(0, 100, 100, [0, 100])).toEqual([0, 100]);
    expect(valueRange(-5, 1, 2)[0]).toBeLessThan(-5);
  });

  it("is there before the first value", () => {
    expect(valueRange(null, null, 10)).toEqual([0, 10]);
  });
});

describe("the time axis", () => {
  it("has a label for every mark, with a date where a day begins to be told", () => {
    const marks = [1_789_700_000, 1_789_700_060];
    const labels = timeLabels(marks, 60);
    expect(labels).toHaveLength(2);
    expect(labels[0]).toMatch(/^\d{2}:\d{2}/u);
    expect(labels[0]).toContain("\n");
    expect(labels[1]).not.toContain("\n");
  });
});
