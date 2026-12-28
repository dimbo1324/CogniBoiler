import { afterEach, describe, expect, it, vi } from "vitest";

import { appliedTheme, applyTheme, nextTheme, systemTheme, watchSystemTheme } from "./theme";

afterEach(() => {
  document.documentElement.removeAttribute("data-theme");
  vi.unstubAllGlobals();
});

describe("theme", () => {
  it("cycles dark, light, system", () => {
    expect(nextTheme("dark")).toBe("light");
    expect(nextTheme("light")).toBe("system");
    expect(nextTheme("system")).toBe("dark");
  });

  it("puts the resolved theme on the page, never the way it was chosen", () => {
    expect(applyTheme("light")).toBe("light");
    expect(appliedTheme()).toBe("light");
    // The page of the tests asks for nothing, so the console stays dark: an unknown wish of the
    // system should give exactly that.
    expect(applyTheme("system")).toBe("dark");
    expect(appliedTheme()).toBe("dark");
  });

  it("follows the system until it is told to stop", () => {
    const listeners: (() => void)[] = [];
    let light = true;
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query === "(prefers-color-scheme: light)" && light,
      media: query,
      addEventListener: (_: string, listener: () => void) => listeners.push(listener),
      removeEventListener: (_: string, listener: () => void) => {
        listeners.splice(listeners.indexOf(listener), 1);
      },
    }));
    expect(systemTheme()).toBe("light");
    expect(applyTheme("system")).toBe("light");

    const stop = watchSystemTheme(() => {
      applyTheme("system");
    });
    light = false;
    for (const listener of listeners) {
      listener();
    }
    expect(appliedTheme()).toBe("dark");
    stop();
    expect(listeners).toHaveLength(0);
  });
});
