// What is open around the workspaces right now. It starts afresh with every page.

import { create } from "zustand";

/** The one layer that may lie over the deck. */
export type Overlay = "map" | "commands" | "settings";

/** A tile somebody asked for by name; its board takes it off the shelf and shows it. */
export interface WantedTile {
  board: string;
  tile: string;
}

interface DeckState {
  /** The bars are gone and the workspace has the whole window. */
  maximised: boolean;
  overlay: Overlay | null;
  wanted: WantedTile | null;
  setMaximised: (maximised: boolean) => void;
  open: (overlay: Overlay) => void;
  close: () => void;
  want: (wanted: WantedTile | null) => void;
  /** As on a fresh page. */
  reset: () => void;
}

const FRESH = { maximised: false, overlay: null, wanted: null };

export const useDeck = create<DeckState>()((set) => ({
  ...FRESH,
  setMaximised: (maximised) => {
    set({ maximised });
  },
  open: (overlay) => {
    set({ overlay });
  },
  close: () => {
    set({ overlay: null });
  },
  want: (wanted) => {
    set({ wanted });
  },
  reset: () => {
    set(FRESH);
  },
}));
