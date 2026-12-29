// The four valves by hand.

import { useState } from "react";

import { sendValveCommand } from "@/api/endpoints";
import type { PlcStatus, ValveCommandRequest } from "@/api/types";
import type { Ask } from "@/commands/useCommand";
import { Button } from "@/ui/Button";
import { ControlIcon } from "@/ui/icons";
import { formatReading, fractionToPercent, parseDecimal, percentToFraction } from "@/units";
import { LIMITS, readInRange } from "./limits";
import { SliderField } from "./SliderField";

const VALVES = [
  ["fuel_valve", "Fuel"],
  ["feedwater_valve", "Feedwater"],
  ["steam_valve", "Turbine"],
  ["spray_valve", "Spray"],
] as const;

type Valve = (typeof VALVES)[number][0];
type Typed = Record<Valve, string>;

function commanded(plc: PlcStatus): Typed {
  const text = (valve: Valve) => formatReading(fractionToPercent(plc.latest_command[valve]), 1);
  return {
    fuel_valve: text("fuel_valve"),
    feedwater_valve: text("feedwater_valve"),
    steam_valve: text("steam_valve"),
    spray_valve: text("spray_valve"),
  };
}

/** The command, or null while one of the four is no position a valve can take. */
function readCommand(typed: Typed): ValveCommandRequest | null {
  const read = (valve: Valve) => readInRange(typed[valve], LIMITS.valvePct);
  const [fuel, feedwater, steam, spray] = VALVES.map(([valve]) => read(valve));
  if (fuel == null || feedwater == null || steam == null || spray == null) {
    return null;
  }
  return {
    fuel_valve: percentToFraction(fuel),
    feedwater_valve: percentToFraction(feedwater),
    steam_valve: percentToFraction(steam),
    spray_valve: percentToFraction(spray),
  };
}

export function ValvesTile({ plc, ask }: { plc: PlcStatus; ask: Ask }) {
  const [typed, setTyped] = useState(() => commanded(plc));
  const command = readCommand(typed);
  return (
    <div className="flex flex-col gap-3">
      <p className="text-ink-2">
        Sending positions takes the PLC to MANUAL. The interlocks still trip the unit.
      </p>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(7.5rem,1fr))] gap-3">
        {VALVES.map(([valve, label]) => (
          <SliderField
            key={valve}
            label={label}
            unit="%"
            value={typed[valve]}
            range={LIMITS.valvePct}
            step={0.5}
            onChange={(value) => {
              setTyped({ ...typed, [valve]: value });
            }}
          />
        ))}
      </div>
      <div className="tile-foot justify-end">
        <Button
          onClick={() => {
            setTyped(commanded(plc));
          }}
        >
          Take the present ones
        </Button>
        <Button
          weight="primary"
          glyph={ControlIcon}
          disabled={command === null || plc.emergency_stop_active}
          onClick={() => {
            if (command === null) {
              return;
            }
            ask({
              title: "Set the valves by hand",
              body: (
                <p>
                  {VALVES.map(
                    ([valve, label]) =>
                      `${label} ${formatReading(parseDecimal(typed[valve]), 1)} %`,
                  ).join(", ")}
                  . The PLC goes to MANUAL and holds them until AUTO is chosen.
                </p>
              ),
              confirmLabel: "Send and go to MANUAL",
              run: () => sendValveCommand(command),
            });
          }}
        >
          Send positions…
        </Button>
      </div>
    </div>
  );
}
