// Whether a board is too narrow for its grid and shows its tiles as a strip instead.

import { type RefObject, useLayoutEffect, useState } from "react";

/** Twelve columns narrower than this leave no tile wide enough to read [px]. */
export const GRID_FROM_PX = 860;

export function useStrip(ref: RefObject<HTMLElement | null>): boolean {
  const [strip, setStrip] = useState(false);
  useLayoutEffect(() => {
    const element = ref.current;
    if (element === null) {
      return;
    }
    const measure = () => {
      // A hidden workspace measures zero; it keeps what it was.
      if (element.clientWidth > 0) {
        setStrip(element.clientWidth < GRID_FROM_PX);
      }
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => {
      observer.disconnect();
    };
  }, [ref]);
  return strip;
}
