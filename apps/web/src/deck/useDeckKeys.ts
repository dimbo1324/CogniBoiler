// The deck from the keyboard. Keys typed into a field, and arrows that belong to the control in
// focus, are left alone; so is everything while a layer is open, which has keys of its own.

import { useEffect, useEffectEvent } from "react";

import { useDeck } from "@/store/deck";

export const SHORTCUTS: readonly (readonly [string, string])[] = [
  ["←  →", "The workspace beside this one"],
  ["1 … 9", "A workspace by its number"],
  ["M", "Map of the workspaces"],
  ["Ctrl K", "Find a workspace, a trend or a setting"],
  ["F", "This workspace over the whole window"],
  ["Esc", "Close what is open, back from the whole window"],
  ["Arrows on a grip", "Move a tile; with Shift, resize it"],
];

const TYPING = "input, textarea, select, [contenteditable='true']";
const OWNS_ARROWS = "[role='separator'], [role='listbox'], [type='range'], [data-owns-arrows]";

function inside(event: KeyboardEvent, selector: string): boolean {
  return event.target instanceof Element && event.target.closest(selector) !== null;
}

export function useDeckKeys(
  count: number,
  go: (index: number) => void,
  step: (by: 1 | -1) => void,
) {
  const onKey = useEffectEvent((event: KeyboardEvent) => {
    const { overlay, open, close, maximised, setMaximised } = useDeck.getState();
    const key = event.key.toLowerCase();
    if (key === "k" && (event.ctrlKey || event.metaKey) && !event.altKey) {
      event.preventDefault();
      if (overlay === "commands") {
        close();
      } else {
        open("commands");
      }
      return;
    }
    const taken =
      event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || overlay !== null;
    if (taken || document.querySelector("dialog[open]") !== null || inside(event, TYPING)) {
      return;
    }
    const digit = Number.parseInt(key, 10);
    if (key === "m") {
      open("map");
    } else if (key === "f") {
      setMaximised(!maximised);
    } else if (key === "escape" && maximised) {
      setMaximised(false);
    } else if (digit >= 1 && digit <= count) {
      go(digit - 1);
    } else if ((key === "arrowright" || key === "arrowleft") && !inside(event, OWNS_ARROWS)) {
      step(key === "arrowright" ? 1 : -1);
    } else {
      return;
    }
    event.preventDefault();
  });

  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, []);
}
