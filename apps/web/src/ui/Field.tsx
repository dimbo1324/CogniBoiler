// Form controls with their names, limits and refusals in one place.

import {
  createContext,
  type InputHTMLAttributes,
  type ReactNode,
  type SelectHTMLAttributes,
  useContext,
  useId,
} from "react";

import { cn } from "./cn";

const CONTROL =
  "min-h-8 w-full min-w-0 rounded-md border border-line bg-sunken px-2 text-[0.8125rem] text-ink placeholder:text-ink-3 hover:border-strong aria-invalid:border-crit disabled:opacity-50";

/** Ties the control inside a field to its label and to the note under it. */
const FieldContext = createContext<{ id: string; "aria-describedby"?: string } | null>(null);

export function Field({
  label,
  hint,
  error,
  className,
  children,
}: {
  label: ReactNode;
  hint?: ReactNode;
  error?: ReactNode;
  className?: string;
  /** One control of this file. */
  children: ReactNode;
}) {
  const id = useId();
  const noteId = `${id}-note`;
  const note = error || hint;
  return (
    <div className={cn("flex min-w-0 flex-col gap-1 text-[0.75rem]", className)}>
      <label htmlFor={id} className="text-ink-2">
        {label}
      </label>
      <FieldContext value={{ id, "aria-describedby": note ? noteId : undefined }}>
        {children}
      </FieldContext>
      {note && (
        <span id={noteId} className={error ? "text-crit" : "text-ink-3"}>
          {note}
        </span>
      )}
    </div>
  );
}

export function TextInput({ className, ...rest }: InputHTMLAttributes<HTMLInputElement>) {
  return <input {...useContext(FieldContext)} className={cn(CONTROL, className)} {...rest} />;
}

export function Select({ className, children, ...rest }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select {...useContext(FieldContext)} className={cn(CONTROL, className)} {...rest}>
      {children}
    </select>
  );
}

export function Check({
  label,
  ...rest
}: { label: ReactNode } & Omit<InputHTMLAttributes<HTMLInputElement>, "type">) {
  return (
    <label className="inline-flex min-h-8 items-center gap-2">
      <input type="checkbox" className="size-4 accent-(--accent)" {...rest} />
      {label}
    </label>
  );
}

export type Range = readonly [number, number];

/** A number the operator types, with its unit and what the gateway would accept. */
export function NumberField({
  label,
  unit,
  value,
  valid,
  range,
  step,
  hint,
  onChange,
}: {
  label: string;
  unit?: string;
  value: string;
  valid: boolean;
  range: Range;
  step: number;
  hint?: ReactNode;
  onChange: (value: string) => void;
}) {
  const [low, high] = range;
  return (
    <Field
      label={unit ? `${label} [${unit}]` : label}
      hint={hint}
      error={valid ? undefined : `${String(low)}–${String(high)}${unit ? ` ${unit}` : ""}`}
    >
      <TextInput
        type="number"
        inputMode="decimal"
        className="font-mono"
        min={low}
        max={high}
        step={step}
        value={value}
        aria-invalid={!valid}
        onChange={(event) => {
          onChange(event.target.value);
        }}
      />
    </Field>
  );
}
