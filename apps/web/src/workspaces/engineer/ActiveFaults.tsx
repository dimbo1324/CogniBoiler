// The faults the plant has now, and their repair.

import { clearAllFaults, clearFault } from "@/api/endpoints";
import type { Fault } from "@/api/types";
import type { Ask } from "@/commands/useCommand";
import { Button } from "@/ui/Button";
import { Meter } from "@/ui/Facts";
import { EmptyNote } from "@/ui/Note";
import { formatReading, fractionToPercent } from "@/units";
import { sentence, targetName } from "@/words/instruments";
import { faultName } from "./faults";

/** The faults the plant has now, and how far each has developed. */
export function ActiveFaults({ faults, ask }: { faults: readonly Fault[]; ask: Ask }) {
  if (faults.length === 0) {
    return <EmptyNote>The plant is sound.</EmptyNote>;
  }
  return (
    <>
      <ul className="rows">
        {faults.map((fault) => {
          const name = faultName(fault.kind);
          const developed = `${formatReading(fractionToPercent(fault.intensity), 0)} %`;
          return (
            <li
              key={fault.fault_id}
              data-testid={`fault-${fault.kind}`}
              className="rounded-md border border-line bg-raised px-2.5 py-2"
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="font-semibold">{name}</p>
                  <p className="text-ink-2">
                    {fault.target && `${sentence(targetName(fault.target))}, `}
                    severity {formatReading(fault.severity, 2)}, developed to {developed}
                  </p>
                </div>
                <Button
                  small
                  onClick={() => {
                    ask({
                      title: `Repair: ${name}`,
                      body: <p>The fault goes away and the regulators bring the unit back.</p>,
                      confirmLabel: "Clear fault",
                      run: () => clearFault(fault.fault_id),
                    });
                  }}
                >
                  Clear…
                </Button>
              </div>
              <div className="mt-1.5">
                <Meter name={`${name} developed`} value={fault.intensity} tone="warn" />
              </div>
            </li>
          );
        })}
      </ul>
      {faults.length > 1 && (
        <Button
          small
          className="mt-2"
          onClick={() => {
            ask({
              title: "Repair everything",
              body: <p>{faults.length} faults go away at once.</p>,
              confirmLabel: "Clear all faults",
              run: clearAllFaults,
            });
          }}
        >
          Clear all…
        </Button>
      )}
    </>
  );
}
