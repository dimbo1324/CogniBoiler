// Two panes side by side with a curtain between them. It is drawn by hand or with the arrow
// keys, holds on to the middle, and folds a pane into a rail when it is drawn over it. A double
// click on the curtain, or a click on the rail, brings both back.

import {
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
  type PointerEvent as ReactPointerEvent,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

import { usePreferences } from "@/store/preferences";
import { Icon } from "@/ui/Icon";
import { UnfoldFirstIcon, UnfoldSecondIcon } from "@/ui/icons";
import { type Drawn, draw, onStage, type Side, unfold } from "./split";

/** One press of an arrow key moves the curtain by this share, past the hold of the middle. */
const KEY_STEP = 0.02;

export function SplitPane({
  id,
  least,
  share = 0.5,
  first,
  second,
}: {
  id: string;
  /** The narrowest a pane may be [px]. */
  least: number;
  /** The first pane's share before anybody has drawn the curtain. */
  share?: number;
  first: { name: string; content: ReactNode };
  second: { name: string; content: ReactNode };
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [moving, setMoving] = useState<Drawn | null>(null);
  const initial: Drawn = { share, folded: null };
  const kept = usePreferences((state) => state.curtains[id]) ?? initial;
  const keepCurtain = usePreferences((state) => state.keepCurtain);

  useLayoutEffect(() => {
    const element = ref.current;
    if (element === null) {
      return;
    }
    const measure = () => {
      if (element.clientWidth > 0) {
        setWidth(element.clientWidth);
      }
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => {
      observer.disconnect();
    };
  }, []);

  const stage = { width, least };
  const shown = moving ?? onStage(kept, stage);

  const follow = (event: ReactPointerEvent) => {
    const box = ref.current?.getBoundingClientRect();
    if (box !== undefined) {
      setMoving(draw((event.clientX - box.left) / box.width, stage));
    }
  };
  const onKey = (event: KeyboardEvent) => {
    const step = { ArrowLeft: -KEY_STEP, ArrowRight: KEY_STEP }[event.key];
    if (step !== undefined) {
      event.preventDefault();
      keepCurtain(id, draw(shown.share + step, stage));
    } else if (event.key === "Enter" || event.key === "Home") {
      event.preventDefault();
      keepCurtain(id, initial);
    }
  };

  const rail = (side: Side, name: string) => (
    <button
      type="button"
      className="rail"
      aria-label={`Unfold ${name}`}
      onClick={() => {
        keepCurtain(id, unfold(kept, side, stage));
      }}
    >
      <Icon glyph={side === "first" ? UnfoldFirstIcon : UnfoldSecondIcon} />
      <span aria-hidden="true">{name}</span>
    </button>
  );
  const columns = {
    first: "2.5rem",
    second: "minmax(0, 1fr)",
    none: `calc((100% - 0.875rem) * ${String(shown.share)})`,
  }[shown.folded ?? "none"];

  return (
    <div
      ref={ref}
      className="split"
      data-moving={moving !== null || undefined}
      style={
        {
          "--first": columns,
          gridTemplateColumns:
            shown.folded === "second" ? "minmax(0, 1fr) 0.5rem 2.5rem" : undefined,
        } as CSSProperties
      }
    >
      {shown.folded === "first" ? rail("first", first.name) : first.content}
      {shown.folded === null ? (
        // biome-ignore lint/a11y/useSemanticElements: an <hr> cannot be focused and moved
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label={`Between ${first.name} and ${second.name}`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(shown.share * 100)}
          tabIndex={0}
          className="curtain"
          title="Draw it; a double click brings it back"
          onKeyDown={onKey}
          onDoubleClick={() => {
            keepCurtain(id, initial);
          }}
          onPointerDown={(event) => {
            if (event.button === 0) {
              event.preventDefault();
              event.currentTarget.setPointerCapture(event.pointerId);
              setMoving(shown);
            }
          }}
          onPointerMove={(event) => {
            if (moving !== null) {
              follow(event);
            }
          }}
          onPointerUp={() => {
            if (moving !== null) {
              keepCurtain(id, moving);
              setMoving(null);
            }
          }}
          onPointerCancel={() => {
            setMoving(null);
          }}
        />
      ) : (
        <span />
      )}
      {shown.folded === "second" ? rail("second", second.name) : second.content}
    </div>
  );
}
