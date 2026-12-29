// AUTO or MANUAL, and what either means.

import { setControlMode } from "@/api/endpoints";
import type { PlcStatus } from "@/api/types";
import type { Ask } from "@/commands/useCommand";
import { Segments } from "@/ui/Segments";

type Mode = "auto" | "manual";

const MODES: Record<Mode, { name: string; now: string; change: string }> = {
  auto: {
    name: "AUTO",
    now: "The PLC runs the unit: load, pressure, drum level and steam temperature.",
    change: "The regulators take over from the present valve positions, without a bump.",
  },
  manual: {
    name: "MANUAL",
    now: "The valves stand where they were put. Only the interlocks still act.",
    change: "The PLC holds the present valve positions until an operator moves them.",
  },
};

export function ModeTile({ plc, ask }: { plc: PlcStatus; ask: Ask }) {
  const tripped = plc.emergency_stop_active;
  const mode = plc.mode === "estop" ? null : plc.mode;
  return (
    <div className="flex flex-col gap-3">
      <Segments<Mode>
        name="PLC mode"
        className="self-stretch"
        value={mode}
        options={(Object.keys(MODES) as Mode[]).map((value) => ({
          value,
          label: MODES[value].name,
          disabled: tripped,
        }))}
        onChoose={(next) => {
          if (next === mode) {
            return;
          }
          const { name, change } = MODES[next];
          ask({
            title: `Switch the PLC to ${name}`,
            body: <p>{change}</p>,
            confirmLabel: `Switch to ${name}`,
            run: () => setControlMode(next),
          });
        }}
      />
      <p className="text-ink-2">
        {mode === null
          ? "The unit is tripped. After the reset the PLC returns to AUTO."
          : MODES[mode].now}
      </p>
    </div>
  );
}
