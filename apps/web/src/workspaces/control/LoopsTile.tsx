// The PLC's loops as a table.

import type { PlcStatus } from "@/api/types";
import { EmptyNote } from "@/ui/Note";
import { displayQuantity, formatReading, fractionToPercent } from "@/units";
import { loopName } from "@/words/instruments";

type Loop = PlcStatus["loops"][number];

/** What a loop moves: a valve, or the target of the loop below it. */
const MOVES: Record<string, { what: string; flow?: boolean }> = {
  load: { what: "turbine valve" },
  pressure: { what: "fuel flow", flow: true },
  fuel_flow: { what: "fuel valve" },
  drum_level: { what: "feedwater flow", flow: true },
  feedwater_flow: { what: "feedwater valve" },
  steam_temp: { what: "spray valve" },
};

function moved({ name, output }: Loop): string {
  const { what, flow } = MOVES[name] ?? { what: "output" };
  if (flow) {
    const { value, unit } = displayQuantity(output, "kg/s");
    return `${what} ${value} ${unit}`;
  }
  return `${what} ${formatReading(fractionToPercent(output), 1)} %`;
}

/** The six loops of the PLC: where each should be, where it is, and what it does about it. */
export function LoopsTile({ plc }: { plc: PlcStatus }) {
  if (plc.loops.length === 0) {
    return <EmptyNote>The loops rest: the PLC is not in AUTO.</EmptyNote>;
  }
  return (
    <table className="data">
      <thead>
        <tr>
          <th scope="col">Loop</th>
          <th scope="col" className="number">
            Setpoint
          </th>
          <th scope="col" className="number">
            Measured
          </th>
          <th scope="col" className="number">
            Off by
          </th>
          <th scope="col">Moves</th>
        </tr>
      </thead>
      <tbody>
        {plc.loops.map((loop) => {
          const target = displayQuantity(loop.setpoint, loop.unit);
          const measured = displayQuantity(loop.measurement, loop.unit);
          const gap = Number(measured.value) - Number(target.value);
          const digits = target.value.split(".")[1]?.length ?? 0;
          return (
            <tr key={loop.name}>
              <td>{loopName(loop.name)}</td>
              <td className="number">
                {target.value} {target.unit}
              </td>
              <td className="number">
                {measured.value} {measured.unit}
              </td>
              <td className="number">
                {Number.isFinite(gap) ? `${gap > 0 ? "+" : ""}${gap.toFixed(digits)}` : "—"}
              </td>
              <td className="text-ink-2">{moved(loop)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
