// The way from a reading anywhere on the console to its trend.

import { useCallback } from "react";
import { useNavigate } from "react-router";

import { useDeck } from "@/store/deck";

/** Go to the trends with this one on the board. */
export function useShowTrend(): (parameterId: string) => void {
  const navigate = useNavigate();
  return useCallback(
    (parameterId: string) => {
      useDeck.getState().want({ board: "trends", tile: parameterId });
      void navigate("/trends");
    },
    [navigate],
  );
}
