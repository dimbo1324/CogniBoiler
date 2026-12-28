// Every value of the unit over time, a tile each. The shelf holds the ones not on the board, so
// choosing what to look at and arranging it are one and the same.

import { useState } from "react";

import { Board, type TileSpec } from "@/board/Board";
import { TimeChart, TimeTable } from "@/charts/TimeChart";
import { DEFAULT_TREND_IDS, TREND_PARAMETERS, type TrendParameter } from "@/trends/parameters";
import { RANGES, type RangeId, useTimeline } from "@/trends/useTimeline";
import { Button } from "@/ui/Button";
import { cn } from "@/ui/cn";
import { EfficiencyIcon, TableIcon, TrendsIcon } from "@/ui/icons";
import { ErrorNote } from "@/ui/Note";
import { Segments } from "@/ui/Segments";
import { KpiFigures } from "./KpiFigures";

const CHART_GROUP = "trends";
const LEAST: readonly [number, number] = [3, 2];
// Four charts, two by two, over a row of figures.
const PLACES: readonly TileSpec["at"][] = [
  [0, 0, 6, 3],
  [6, 0, 6, 3],
  [0, 3, 6, 3],
  [6, 3, 6, 3],
];

function Trend({
  parameter,
  range,
  asTable,
}: {
  parameter: TrendParameter;
  range: RangeId;
  asTable: boolean;
}) {
  const { data, failed, stale } = useTimeline(parameter, range);
  const { label, unit, digits, leastSpan, id } = parameter;
  return (
    <div className={cn("flex h-full flex-col gap-1.5", stale && "stale")}>
      {failed && <ErrorNote>The historian did not answer; only live values are shown.</ErrorNote>}
      {asTable ? (
        <TimeTable name={label} unit={unit} digits={digits} data={data} />
      ) : (
        <div className="min-h-0 flex-1">
          <TimeChart
            name={label}
            unit={unit}
            digits={digits}
            leastSpan={leastSpan}
            data={data}
            group={CHART_GROUP}
            testId={`trend-${id}`}
          />
        </div>
      )}
    </div>
  );
}

export function Trends() {
  const [range, setRange] = useState<RangeId>("15m");
  const [tables, setTables] = useState<ReadonlySet<string>>(new Set());

  const toggle = (id: string) => {
    const next = new Set(tables);
    if (!next.delete(id)) {
      next.add(id);
    }
    setTables(next);
  };

  const charts = TREND_PARAMETERS.map((parameter): TileSpec => {
    const place = DEFAULT_TREND_IDS.indexOf(parameter.id);
    const asTable = tables.has(parameter.id);
    return {
      id: parameter.id,
      title: parameter.label,
      glyph: TrendsIcon,
      at: PLACES[place] ?? [0, 0, 4, 2],
      least: LEAST,
      shelved: place < 0,
      tools: (
        <Button
          small
          weight="quiet"
          glyph={TableIcon}
          className="tile-tool aria-pressed:text-accent"
          name={`${parameter.label} as a table`}
          aria-pressed={asTable}
          onClick={() => {
            toggle(parameter.id);
          }}
        />
      ),
      content: <Trend parameter={parameter} range={range} asTable={asTable} />,
    };
  });

  return (
    <Board
      id="trends"
      specs={[
        ...charts,
        {
          id: "kpis",
          title: "KPIs for the range",
          label: "KPIs",
          glyph: EfficiencyIcon,
          at: [0, 6, 12, 2],
          least: [4, 2],
          content: <KpiFigures range={range} />,
        },
      ]}
      tools={<Segments name="Time range" options={RANGES} value={range} onChoose={setRange} />}
    />
  );
}
