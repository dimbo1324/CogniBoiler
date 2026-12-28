// A parameter over a range of time: what the historian recorded, continued by the live stream.
// The range moves with the clock; its right end is always now.

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";

import { fetchHistory } from "@/api/endpoints";
import { queryKeys } from "@/api/queryKeys";
import type { Column } from "@/charts/TimeChart";
import { useLive, useLiveStore } from "@/live/LiveProvider";
import type { TrendParameter } from "./parameters";
import { buildColumns } from "./series";

const MINUTE_MS = 60_000;

export type RangeId = "15m" | "1h" | "6h" | "24h";

export const RANGES: readonly { value: RangeId; label: string; spanMs: number }[] = [
  { value: "15m", label: "15 min", spanMs: 15 * MINUTE_MS },
  { value: "1h", label: "1 h", spanMs: 60 * MINUTE_MS },
  { value: "6h", label: "6 h", spanMs: 6 * 60 * MINUTE_MS },
  { value: "24h", label: "24 h", spanMs: 24 * 60 * MINUTE_MS },
];

export function spanOf(range: RangeId): number {
  return RANGES.find((item) => item.value === range)?.spanMs ?? 15 * MINUTE_MS;
}

/** Points per request: enough for a smooth line at the width of a laptop. */
const HISTORY_POINTS = 600;
/** The live buffer holds fifteen minutes; recorded history is renewed well before that. */
const RENEW_MS = 5 * MINUTE_MS;

export interface Timeline {
  data: Column;
  /** The historian did not answer; the live values are still there. */
  failed: boolean;
  /** Another range is on its way; what is shown is the last one. */
  stale: boolean;
}

export function useTimeline(parameter: TrendParameter, range: RangeId): Timeline {
  const live = useLive();
  const store = useLiveStore();
  const { measurement, field } = parameter.history;
  const spanMs = spanOf(range);
  const history = useQuery({
    queryKey: queryKeys.history(measurement, field, range),
    queryFn: ({ signal }) => {
      const endMs = Date.now();
      return fetchHistory(measurement, [field], endMs - spanMs, endMs, HISTORY_POINTS, signal);
    },
    placeholderData: keepPreviousData,
    refetchInterval: RENEW_MS,
    staleTime: RENEW_MS,
  });

  const endMs = live.plantReceivedAtMs;
  const recorded = history.data;
  const data = useMemo(() => {
    const startMs = (endMs ?? Date.now()) - spanMs;
    const columns = buildColumns(
      [parameter],
      recorded === undefined ? [] : [recorded],
      store.samples.since(startMs),
      startMs,
    );
    return { times: columns.times, values: columns.values[0] ?? [] };
  }, [endMs, parameter, recorded, spanMs, store]);

  return { data, failed: history.isError, stale: history.isPlaceholderData };
}
