// The console is dark by default (owner decision 2026-09-20): a control room is dim, and a white
// screen behind a mimic is glare. The operator may pick light, or follow the system; the choice
// is kept with the other preferences.
//
// Only the RESOLVED theme reaches the page, as data-theme on <html>. The stylesheet then needs
// one palette per theme instead of one per theme and per way of choosing it.

export type ThemeChoice = "system" | "light" | "dark";
export type ResolvedTheme = "light" | "dark";

const LIGHT_QUERY = "(prefers-color-scheme: light)";
/** The order of the button. */
const CYCLE: readonly ThemeChoice[] = ["dark", "light", "system"];

/** What the system asks for. Anything but an explicit wish for light means dark. */
export function systemTheme(): ResolvedTheme {
  return window.matchMedia(LIGHT_QUERY).matches ? "light" : "dark";
}

export function applyTheme(choice: ThemeChoice): ResolvedTheme {
  const resolved = choice === "system" ? systemTheme() : choice;
  document.documentElement.setAttribute("data-theme", resolved);
  return resolved;
}

/** The theme on the page now, as the stylesheet sees it. */
export function appliedTheme(): string | null {
  return document.documentElement.getAttribute("data-theme");
}

/** Calls back whenever the theme on the page changes, however it was chosen. */
export function watchAppliedTheme(onChange: () => void): () => void {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });
  return () => {
    observer.disconnect();
  };
}

export function nextTheme(choice: ThemeChoice): ThemeChoice {
  return CYCLE[(CYCLE.indexOf(choice) + 1) % CYCLE.length] ?? "dark";
}

/** Follow the system. Returns the way to stop. */
export function watchSystemTheme(onChange: () => void): () => void {
  const media = window.matchMedia(LIGHT_QUERY);
  media.addEventListener("change", onChange);
  return () => {
    media.removeEventListener("change", onChange);
  };
}
