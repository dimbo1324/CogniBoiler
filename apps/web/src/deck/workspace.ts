// What a workspace is to the deck, and how its parts find out which one they belong to.

import { type ComponentType, createContext, useContext } from "react";

import type { Permission } from "@/session/roles";
import type { IconGlyph } from "@/ui/Icon";

export interface Workspace {
  /** The address of the workspace: "/" or "/trends". */
  path: string;
  /** In the dock. */
  name: string;
  title: string;
  /** What it is for, in one line; the map and the heading show it. */
  purpose: string;
  glyph: IconGlyph;
  /** Without it the workspace is not on the deck at all. */
  permission?: Permission;
  Content: ComponentType;
}

export interface Standing {
  workspace: Workspace;
  /** Its number on the deck, from 1. */
  number: number;
}

export const StandingContext = createContext<Standing | null>(null);

/** The workspace this component is part of. */
export function useStanding(): Standing {
  const standing = useContext(StandingContext);
  if (standing === null) {
    throw new Error("useStanding must be used inside a workspace of the deck");
  }
  return standing;
}

export function twoDigits(number: number): string {
  return String(number).padStart(2, "0");
}
