// Efficiency, heat rate and emissions over a range. The gateway forms them as ratios of means,
// weighted by energy: the mean of a ratio would count an idle hour like a loaded one.

import { keepPreviousData, useQuery } from "@tanstack/react-query";

import { fetchKpi } from "@/api/endpoints";
import { queryKeys } from "@/api/queryKeys";
import { type RangeId, spanOf } from "@/trends/useTimeline";
import { cn } from "@/ui/cn";
import { Figure } from "@/ui/Facts";
import { PendingIcon } from "@/ui/icons";
import { EmptyNote, ErrorNote } from "@/ui/Note";
import {
  co2PerJouleToKilogramsPerMegawattHour,
  formatConverted,
  formatDateTime,
  formatReading,
  fractionToPercent,
  heatRateToKilojoulesPerKilowattHour,
  wattsToMegawatts,
} from "@/units";

const REFRESH_MS = 30_000;

export function KpiFigures({ range }: { range: RangeId }) {
  const spanMs = spanOf(range);
  const query = useQuery({
    queryKey: queryKeys.kpi(range),
    queryFn: ({ signal }) => {
      const endMs = Date.now();
      return fetchKpi(endMs - spanMs, endMs, signal);
    },
    placeholderData: keepPreviousData,
    refetchInterval: REFRESH_MS,
  });
  const kpi = query.data;
  if (query.isError) {
    return <ErrorNote>The figures are missing: the historian did not answer.</ErrorNote>;
  }
  if (kpi === undefined) {
    return <EmptyNote glyph={PendingIcon}>Adding up the range…</EmptyNote>;
  }
  const rate = (value: number | null) =>
    formatConverted(value, heatRateToKilojoulesPerKilowattHour, 0);
  const percent = (value: number | null) => formatConverted(value, fractionToPercent, 2);
  const figures: [string, string, string, string?][] = [
    ["Mean output", formatConverted(kpi.mean_electrical_power_w, wattsToMegawatts, 1), "MW"],
    ["Net efficiency", percent(kpi.net_efficiency), "%"],
    ["Boiler efficiency", percent(kpi.boiler_efficiency), "%"],
    ["Plant heat rate", rate(kpi.plant_heat_rate_j_per_j), "kJ/kWh"],
    ["Turbine heat rate", rate(kpi.turbine_heat_rate_j_per_j), "kJ/kWh"],
    [
      "CO2",
      formatConverted(kpi.co2_intensity_kg_per_j, co2PerJouleToKilogramsPerMegawattHour, 0),
      "kg/MWh",
    ],
    [
      "NOx",
      formatReading(kpi.mean_nox_ppmv, 1),
      "ppmv",
      `highest ${formatReading(kpi.peak_nox_ppmv, 1)}`,
    ],
    [
      "Equipment health",
      formatReading(kpi.mean_health_pct, 1),
      "%",
      `lowest ${formatReading(kpi.lowest_health_pct, 1)}`,
    ],
  ];
  return (
    <div className={cn(query.isPlaceholderData && "stale")}>
      <div
        className="grid grid-cols-[repeat(auto-fit,minmax(8.5rem,1fr))] gap-x-4 gap-y-2.5"
        data-testid="kpis"
      >
        {figures.map(([name, value, unit, note]) => (
          <Figure key={name} name={name} value={value} unit={unit} note={note} />
        ))}
      </div>
      <p className="mt-2 text-[0.75rem] text-ink-3">
        {kpi.samples} samples from {kpi.source === "raw" ? "the raw recording" : "one-minute means"}
        , {formatDateTime(kpi.start_ms)} to {formatDateTime(kpi.end_ms)}.
      </p>
    </div>
  );
}
