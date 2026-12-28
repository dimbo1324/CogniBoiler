// One choice out of a few, all of them in sight: a range of time, a mode, a theme.

import type { ReactNode } from "react";

import { cn } from "./cn";

export interface Segment<T extends string> {
  value: T;
  label: ReactNode;
  disabled?: boolean;
}

export function Segments<T extends string>({
  name,
  options,
  value,
  onChoose,
  className,
}: {
  name: string;
  options: readonly Segment<T>[];
  value: T | null;
  onChoose: (value: T) => void;
  className?: string;
}) {
  return (
    <fieldset
      aria-label={name}
      className={cn(
        "inline-flex shrink-0 items-center gap-0.5 rounded-md border border-line bg-sunken p-0.5",
        className,
      )}
    >
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          aria-pressed={option.value === value}
          disabled={option.disabled}
          onClick={() => {
            onChoose(option.value);
          }}
          className="min-h-6.5 flex-1 rounded-[0.3rem] px-2.5 whitespace-nowrap text-ink-2 hover:text-ink disabled:opacity-45 aria-pressed:bg-raised aria-pressed:font-semibold aria-pressed:text-ink aria-pressed:shadow-[inset_0_-2px_0_var(--accent)]"
        >
          {option.label}
        </button>
      ))}
    </fieldset>
  );
}
