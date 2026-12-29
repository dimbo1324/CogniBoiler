// The emergency stop and its reset.

import { resetEmergencyStop, setControlMode } from "@/api/endpoints";
import type { PlcStatus } from "@/api/types";
import type { Ask } from "@/commands/useCommand";
import { useCan } from "@/session/SessionProvider";
import { Button } from "@/ui/Button";
import { Icon } from "@/ui/Icon";
import { DoneIcon, EmergencyStopIcon, ResetIcon, WarningIcon } from "@/ui/icons";
import { ErrorNote } from "@/ui/Note";
import { formatReading, wattsToMegawatts } from "@/units";
import { resetBlockers, tripReason } from "@/words/alarms";

/** Trip the unit by hand; while it is tripped, why, and what a reset still waits for. */
export function StopTile({ plc, ask }: { plc: PlcStatus; ask: Ask }) {
  const mayReset = useCan("reset_estop");
  const reason = tripReason(plc);

  if (reason === null) {
    return (
      <div className="flex h-full flex-col gap-3">
        <p className="text-ink-2">
          Shuts the fuel off at once. The trip stays latched until an engineer resets it.
        </p>
        <Button
          weight="danger"
          glyph={EmergencyStopIcon}
          className="min-h-11 text-[0.9375rem]"
          onClick={() => {
            ask({
              title: "Trip the unit",
              body: (
                <p>
                  The fuel is shut off at once and the PLC latches the emergency stop. Only an
                  engineer can reset it, and only once its cause is gone.
                </p>
              ),
              confirmLabel: "Trip now",
              danger: true,
              run: () => setControlMode("estop"),
            });
          }}
        >
          Emergency stop…
        </Button>
        <p className="mt-auto text-[0.75rem] text-ink-3">
          {plc.trip_count} trips and {plc.warning_count} warnings since the PLC started.
        </p>
      </div>
    );
  }

  const blockers = resetBlockers(plc);
  return (
    <div className="flex flex-col gap-3">
      <ErrorNote glyph={EmergencyStopIcon} standing>
        {reason}
      </ErrorNote>
      {plc.reset_permitted ? (
        <p className="flex items-start gap-2">
          <Icon glyph={DoneIcon} tone="ok" className="mt-0.5" />
          The cause has cleared; the unit may be reset.
        </p>
      ) : (
        <div>
          <p className="mb-1">A reset waits for:</p>
          <ul className="rows">
            {(blockers.length > 0 ? blockers : ["The next word of the PLC"]).map((blocker) => (
              <li key={blocker} className="flex items-start gap-2 text-ink-2">
                <Icon glyph={WarningIcon} tone="warn" className="mt-0.5" />
                {blocker}
              </li>
            ))}
          </ul>
        </div>
      )}
      {mayReset ? (
        <div className="tile-foot">
          <Button
            weight="danger"
            glyph={ResetIcon}
            className="flex-1"
            onClick={() => {
              ask({
                title: "Reset the emergency stop",
                body: (
                  <p>
                    The PLC checks the cause again and refuses while it stands. Then the unit
                    returns to AUTO and goes back to{" "}
                    {formatReading(wattsToMegawatts(plc.load_demand_w), 1)} MW.
                  </p>
                ),
                confirmLabel: "Reset E-Stop",
                danger: true,
                run: resetEmergencyStop,
              });
            }}
          >
            Reset E-Stop…
          </Button>
        </div>
      ) : (
        <p className="text-ink-2">An engineer resets the trip.</p>
      )}
    </div>
  );
}
