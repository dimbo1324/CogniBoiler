// New targets for drum pressure, drum level and steam temperature.

import { useState } from "react";

import { updateSetpoints } from "@/api/endpoints";
import type { PlcStatus } from "@/api/types";
import type { Ask } from "@/commands/useCommand";
import { Button } from "@/ui/Button";
import { NumberField } from "@/ui/Field";
import { PressureIcon } from "@/ui/icons";
import {
  barToPascals,
  celsiusToKelvin,
  formatReading,
  kelvinToCelsius,
  pascalsToBar,
} from "@/units";
import { LIMITS, PRESSURE_RAMP_BAR_PER_MIN, readInRange } from "./limits";

export function SetpointsTile({ plc, ask }: { plc: PlcStatus; ask: Ask }) {
  const [typed, setTyped] = useState(() => ({
    pressure: formatReading(pascalsToBar(plc.setpoints.pressure_pa), 1),
    level: formatReading(plc.setpoints.water_level_m, 2),
    steam: formatReading(kelvinToCelsius(plc.setpoints.steam_temp_k), 1),
  }));
  const pressure = readInRange(typed.pressure, LIMITS.pressureBar);
  const level = readInRange(typed.level, LIMITS.levelM);
  const steam = readInRange(typed.steam, LIMITS.steamTempC);
  const now = plc.active_setpoints;
  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-[repeat(auto-fit,minmax(7.5rem,1fr))] gap-3">
        <NumberField
          label="Drum pressure"
          unit="bar"
          value={typed.pressure}
          valid={pressure !== null}
          range={LIMITS.pressureBar}
          step={0.5}
          hint={`now ${formatReading(pascalsToBar(now.pressure_pa), 1)}`}
          onChange={(value) => {
            setTyped({ ...typed, pressure: value });
          }}
        />
        <NumberField
          label="Drum level"
          unit="m"
          value={typed.level}
          valid={level !== null}
          range={LIMITS.levelM}
          step={0.05}
          hint={`now ${formatReading(now.water_level_m, 2)}`}
          onChange={(value) => {
            setTyped({ ...typed, level: value });
          }}
        />
        <NumberField
          label="Main steam temperature"
          unit="°C"
          value={typed.steam}
          valid={steam !== null}
          range={LIMITS.steamTempC}
          step={0.5}
          hint={`now ${formatReading(kelvinToCelsius(now.steam_temp_k), 1)}`}
          onChange={(value) => {
            setTyped({ ...typed, steam: value });
          }}
        />
      </div>
      <p className="text-ink-2">
        The pressure goes to a new setpoint at {PRESSURE_RAMP_BAR_PER_MIN} bar a minute.
      </p>
      <div className="tile-foot justify-end">
        <Button
          weight="primary"
          glyph={PressureIcon}
          disabled={pressure === null || level === null || steam === null}
          onClick={() => {
            if (pressure === null || level === null || steam === null) {
              return;
            }
            ask({
              title: "Change the setpoints",
              body: (
                <p>
                  Drum pressure {typed.pressure} bar, drum level {typed.level} m, main steam{" "}
                  {typed.steam} °C.
                </p>
              ),
              confirmLabel: "Apply setpoints",
              run: () =>
                updateSetpoints({
                  pressure_pa: barToPascals(pressure),
                  water_level_m: level,
                  steam_temp_k: celsiusToKelvin(steam),
                }),
            });
          }}
        >
          Apply…
        </Button>
      </div>
    </div>
  );
}
