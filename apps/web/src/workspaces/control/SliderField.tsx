// A number that can be typed or drawn.

import { NumberField, type Range } from "@/ui/Field";
import { parseDecimal } from "@/units";
import { readInRange } from "./limits";

/** A number to type and a slider to draw, one value. */
export function SliderField({
  label,
  unit,
  value,
  range,
  step,
  onChange,
}: {
  label: string;
  unit: string;
  value: string;
  range: Range;
  step: number;
  onChange: (value: string) => void;
}) {
  return (
    <div className="min-w-0">
      <NumberField
        label={label}
        unit={unit}
        value={value}
        valid={readInRange(value, range) !== null}
        range={range}
        step={step}
        onChange={onChange}
      />
      <input
        type="range"
        aria-label={`${label}, slider`}
        className="mt-1.5 block w-full accent-(--accent)"
        min={range[0]}
        max={range[1]}
        step={step}
        value={parseDecimal(value) ?? range[0]}
        onChange={(event) => {
          onChange(event.target.value);
        }}
      />
    </div>
  );
}
