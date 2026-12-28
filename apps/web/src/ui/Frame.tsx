// The box everything stands in: a title bar that stays, a body that scrolls, and a ring around
// both that fills as the body is read. The ring is drawn by a CSS scroll timeline alone (see
// styles/deck.css), so it needs no listener and shows nothing where everything fits. A browser
// without scroll timelines shows its own thin scrollbar instead.

import type { HTMLAttributes, ReactNode, Ref } from "react";

import { cn } from "./cn";
import { Icon, type IconGlyph } from "./Icon";

export function Ring() {
  return (
    <svg className="ring" aria-hidden="true" focusable="false">
      <rect pathLength={100} />
    </svg>
  );
}

export interface FrameProps extends Omit<HTMLAttributes<HTMLElement>, "title"> {
  title: string;
  /** The region's accessible name, where the title alone says too little. */
  label?: string;
  glyph?: IconGlyph;
  /** Beside the title: a count, a state. */
  badge?: ReactNode;
  /** At the right end of the title bar. */
  actions?: ReactNode;
  bodyClassName?: string;
  frameRef?: Ref<HTMLElement>;
  /** Props of the title bar, for a tile that is dragged by it. */
  bar?: HTMLAttributes<HTMLElement>;
  /** Drawn over the frame, outside the scrolling body. */
  overlay?: ReactNode;
}

export function Frame({
  title,
  label,
  glyph,
  badge,
  actions,
  className,
  bodyClassName,
  frameRef,
  bar,
  overlay,
  children,
  ...rest
}: FrameProps) {
  return (
    <section
      ref={frameRef}
      aria-label={label ?? title}
      className={cn("frame", className)}
      {...rest}
    >
      <header {...bar} className={cn("frame-bar", bar?.className)}>
        <h3 className="flex min-w-0 items-center gap-2 font-semibold">
          {glyph && <Icon glyph={glyph} tone="muted" className="size-3.5" />}
          <span className="truncate">{title}</span>
          {badge}
        </h3>
        {actions !== undefined && <div className="flex shrink-0 items-center gap-1">{actions}</div>}
      </header>
      <div className={cn("frame-body", bodyClassName)}>{children}</div>
      <Ring />
      {overlay}
    </section>
  );
}
