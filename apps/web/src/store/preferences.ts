// What an operator set up for themselves and finds again next time: the look, the tile boards,
// the curtains. It is kept in this browser; without storage it lasts until the page reloads.

import { create } from "zustand";
import { createJSONStorage, persist, type StateStorage } from "zustand/middleware";

import type { Arrangement } from "@/board/layout";
import type { Drawn } from "@/split/split";
import type { ThemeChoice } from "@/theme";

export type Density = "roomy" | "compact";
export type Motion = "full" | "calm";

export interface Choices {
  theme: ThemeChoice;
  density: Density;
  /** "calm" stops the sliding and flowing; the system's own wish for less motion does too. */
  motion: Motion;
  /** Unpinned bars fold away while the operator works on a workspace. */
  barsPinned: boolean;
  /** Loudness of the alarm horn, 0..1. */
  hornVolume: number;
  /** Tile boards by workspace. */
  boards: Readonly<Record<string, Arrangement>>;
  /** Curtains by workspace. */
  curtains: Readonly<Record<string, Drawn>>;
}

export interface Preferences extends Choices {
  choose: (choice: Partial<Omit<Choices, "boards" | "curtains">>) => void;
  keepBoard: (board: string, arrangement: Arrangement) => void;
  forgetBoard: (board: string) => void;
  keepCurtain: (curtain: string, drawn: Drawn) => void;
  /** Every board and curtain as on the first day. */
  forgetLayouts: () => void;
}

const STORAGE_KEY = "cogniboiler.console";
// Raise it when a choice changes its meaning: what older versions stored is then dropped.
const STORAGE_VERSION = 1;

export const FIRST_CHOICES: Choices = {
  theme: "dark",
  density: "roomy",
  motion: "full",
  barsPinned: true,
  hornVolume: 0.5,
  boards: {},
  curtains: {},
};

/** A private window or blocked site data refuses storage: the console works without it. */
const browserStorage: StateStorage = {
  getItem: (key) => {
    try {
      return window.localStorage.getItem(key);
    } catch {
      return null;
    }
  },
  setItem: (key, value) => {
    try {
      window.localStorage.setItem(key, value);
    } catch {
      // Nothing to keep it in; the choice still applies to this page.
    }
  },
  removeItem: (key) => {
    try {
      window.localStorage.removeItem(key);
    } catch {
      // The same.
    }
  },
};

/** Nobody has chosen anything in this browser yet. */
export function nothingChosen(): boolean {
  return browserStorage.getItem(STORAGE_KEY) === null;
}

export const usePreferences = create<Preferences>()(
  persist(
    (set) => ({
      ...FIRST_CHOICES,
      choose: (choice) => {
        set(choice);
      },
      keepBoard: (board, arrangement) => {
        set((state) => ({ boards: { ...state.boards, [board]: arrangement } }));
      },
      forgetBoard: (board) => {
        set((state) => {
          const { [board]: _, ...boards } = state.boards;
          return { boards };
        });
      },
      keepCurtain: (curtain, drawn) => {
        set((state) => ({ curtains: { ...state.curtains, [curtain]: drawn } }));
      },
      forgetLayouts: () => {
        set({ boards: {}, curtains: {} });
      },
    }),
    {
      name: STORAGE_KEY,
      version: STORAGE_VERSION,
      storage: createJSONStorage(() => browserStorage),
      migrate: () => FIRST_CHOICES,
    },
  ),
);
