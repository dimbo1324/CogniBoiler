// The console's buttons. Four weights: the one thing a tile is for, everything else, what
// belongs to the chrome, and what stops the unit.

import type { ButtonHTMLAttributes, ReactNode } from "react";

import { cn } from "./cn";
import { Icon, type IconGlyph, type Tone } from "./Icon";

export type ButtonWeight = "primary" | "plain" | "quiet" | "danger";

const WEIGHT: Record<ButtonWeight, string> = {
  primary: "border-transparent bg-accent text-on-accent font-semibold hover:brightness-110",
  plain: "border-line bg-raised text-ink hover:border-strong",
  quiet: "border-transparent text-ink-2 hover:bg-raised hover:text-ink",
  danger: "border-crit/60 bg-crit/12 text-crit font-semibold hover:bg-crit/22",
};

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  weight?: ButtonWeight;
  glyph?: IconGlyph;
  glyphTone?: Tone;
  spin?: boolean;
  /** A button without words needs a name; it is shown as its tooltip too. */
  name?: string;
  small?: boolean;
  children?: ReactNode;
}

export function Button({
  weight = "plain",
  glyph,
  glyphTone,
  spin,
  name,
  small = false,
  className,
  children,
  ...rest
}: ButtonProps) {
  return (
    <button
      type="button"
      aria-label={name}
      title={name}
      className={cn(
        "inline-flex shrink-0 items-center justify-center gap-1.5 rounded-md border whitespace-nowrap transition-colors disabled:pointer-events-none disabled:opacity-45",
        small ? "min-h-6 px-1.5 text-[0.75rem]" : "min-h-8 px-3",
        children === undefined && (small ? "w-6 px-0" : "w-8 px-0"),
        WEIGHT[weight],
        className,
      )}
      {...rest}
    >
      {glyph && (
        <Icon glyph={glyph} tone={glyphTone} spin={spin} className={small ? "size-3.5" : ""} />
      )}
      {children}
    </button>
  );
}
