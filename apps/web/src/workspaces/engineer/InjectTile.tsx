// The form that breaks something in the plant.

import { useState } from "react";

import { injectFault } from "@/api/endpoints";
import { GATEWAY_LIMITS } from "@/api/limits";
import type { FaultKind, PlantState } from "@/api/types";
import type { Ask } from "@/commands/useCommand";
import { Button } from "@/ui/Button";
import { Field, NumberField, Select } from "@/ui/Field";
import { WarningIcon } from "@/ui/icons";
import { targetName } from "@/words/instruments";
import { readInRange } from "../control/limits";
import { FAULT_SPECS, faultSpec, VALVE_TARGETS } from "./faults";

/** A fault without a severity is sent with the contract's default. */
const NO_SEVERITY = 1;

/** Choose a fault, say how bad and how fast, and let the plant have it. */
export function InjectTile({ plant, ask }: { plant: PlantState | null; ask: Ask }) {
  const [kind, setKind] = useState<FaultKind>("feedwater_pump_failure");
  const [target, setTarget] = useState("");
  const [severity, setSeverity] = useState("1");
  const [ramp, setRamp] = useState("0");
  const spec = faultSpec(kind);
  const targets: Record<typeof spec.target, readonly string[]> = {
    none: [],
    valve: VALVE_TARGETS,
    sensor: plant?.sensors.map((sensor) => sensor.sensor_id) ?? [],
  };
  const level =
    spec.severity === null
      ? NO_SEVERITY
      : readInRange(severity, [spec.severity.min, spec.severity.max]);
  const rampS = readInRange(ramp, GATEWAY_LIMITS.faultRampS);
  const aimed = spec.target === "none" || targets[spec.target].includes(target);

  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-[repeat(auto-fit,minmax(9.5rem,1fr))] gap-3">
        <Field label="Fault">
          <Select
            value={kind}
            onChange={(event) => {
              const next = faultSpec(event.target.value as FaultKind);
              setKind(next.kind);
              setTarget("");
              setSeverity(String(next.severity?.first ?? NO_SEVERITY));
            }}
          >
            {FAULT_SPECS.map((item) => (
              <option key={item.kind} value={item.kind}>
                {item.name}
              </option>
            ))}
          </Select>
        </Field>
        {spec.target !== "none" && (
          <Field label={spec.target === "valve" ? "Valve" : "Instrument"}>
            <Select
              value={target}
              onChange={(event) => {
                setTarget(event.target.value);
              }}
            >
              <option value="">choose…</option>
              {targets[spec.target].map((item) => (
                <option key={item} value={item}>
                  {targetName(item)}
                </option>
              ))}
            </Select>
          </Field>
        )}
        {spec.severity !== null && (
          <NumberField
            label="Severity"
            value={severity}
            valid={level !== null}
            range={[spec.severity.min, spec.severity.max]}
            step={0.05}
            hint={spec.severity.meaning}
            onChange={setSeverity}
          />
        )}
        <NumberField
          label="Develops over"
          unit="s"
          value={ramp}
          valid={rampS !== null}
          range={GATEWAY_LIMITS.faultRampS}
          step={10}
          hint="plant time until it is whole"
          onChange={setRamp}
        />
      </div>
      <div className="tile-foot justify-end">
        <Button
          weight="danger"
          glyph={WarningIcon}
          disabled={!aimed || level === null || rampS === null}
          onClick={() => {
            if (!aimed || level === null || rampS === null) {
              return;
            }
            const what = `${spec.name}${target ? `: ${targetName(target)}` : ""}`;
            ask({
              title: `Inject: ${what}`,
              body: (
                <p>
                  {spec.severity && `Severity ${severity}. `}
                  {rampS > 0 ? `It develops over ${ramp} s of plant time. ` : "It comes at once. "}
                  The PLC, the alarms and the diagnosis react as they would on the real unit.
                </p>
              ),
              confirmLabel: "Inject fault",
              danger: true,
              run: () => injectFault({ kind, target, severity: level, ramp_s: rampS }),
            });
          }}
        >
          Inject…
        </Button>
      </div>
    </div>
  );
}
