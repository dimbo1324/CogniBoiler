// The load of the unit: what is asked for, where the ramp is, and a new demand.

import { useState } from "react";

import { setLoadDemand } from "@/api/endpoints";
import type { PlcStatus } from "@/api/types";
import type { Ask } from "@/commands/useCommand";
import { Button } from "@/ui/Button";
import { Figure } from "@/ui/Facts";
import { PowerIcon } from "@/ui/icons";
import { formatReading, megawattsToWatts, wattsToMegawatts } from "@/units";
import { LIMITS, LOAD_RAMP_MW_PER_MIN, readInRange } from "./limits";
import { SliderField } from "./SliderField";

/** Loads the scenarios stand at: part load, nominal, rated. */
const USUAL_MW = [180, 250, 300] as const;

export function LoadTile({
  plc,
  powerW,
  ask,
}: {
  plc: PlcStatus;
  powerW: number | null;
  ask: Ask;
}) {
  const [text, setText] = useState(() => formatReading(wattsToMegawatts(plc.load_demand_w), 0));
  const target = readInRange(text, LIMITS.loadMw);
  const demand = formatReading(wattsToMegawatts(plc.load_demand_w), 1);
  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-3 gap-3">
        <Figure name="Demand" value={demand} unit="MW" />
        <Figure
          name="Ramped setpoint"
          value={formatReading(wattsToMegawatts(plc.load_setpoint_w), 1)}
          unit="MW"
        />
        <Figure
          name="Output"
          value={formatReading(powerW === null ? null : wattsToMegawatts(powerW), 1)}
          unit="MW"
        />
      </div>
      <SliderField
        label="New demand"
        unit="MW"
        value={text}
        range={LIMITS.loadMw}
        step={1}
        onChange={setText}
      />
      <div className="tile-foot">
        {USUAL_MW.map((load) => (
          <Button
            key={load}
            small
            onClick={() => {
              setText(String(load));
            }}
          >
            {load} MW
          </Button>
        ))}
        <Button
          weight="primary"
          glyph={PowerIcon}
          className="ml-auto"
          disabled={target === null}
          onClick={() => {
            if (target === null) {
              return;
            }
            const load = `${formatReading(target, 1)} MW`;
            ask({
              title: `Set the load to ${load}`,
              body: (
                <p>
                  The demand is {demand} MW now. The unit follows at {LOAD_RAMP_MW_PER_MIN} MW a
                  minute.
                </p>
              ),
              confirmLabel: `Set ${load}`,
              run: () => setLoadDemand(megawattsToWatts(target)),
            });
          }}
        >
          Set load…
        </Button>
      </div>
    </div>
  );
}
