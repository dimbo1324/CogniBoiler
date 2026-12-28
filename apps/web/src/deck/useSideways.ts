// Turning the deck by hand: a sideways wheel or trackpad, and a swipe. A strip or a table that
// can still scroll the same way keeps the gesture.

import { type RefObject, useEffect, useEffectEvent, useRef } from "react";

/** A smaller sideways movement is a slip of the finger [px]. */
const LEAST_WHEEL_PX = 24;
/** The movement must be this much more sideways than up or down. */
const SIDEWAYS = 1.5;
/** One gesture of a trackpad is a long tail of events; it turns the deck once. */
const REST_MS = 450;
const LEAST_SWIPE_PX = 70;
const LONGEST_SWIPE_MS = 600;

/** Whether something between the target and the deck still scrolls this way. */
export function scrollsSideways(target: EventTarget | null, direction: number): boolean {
  let node = target instanceof Element ? target : null;
  for (; node !== null; node = node.parentElement) {
    const spare = node.scrollWidth - node.clientWidth;
    if (spare <= 1) {
      continue;
    }
    const { overflowX } = getComputedStyle(node);
    const scrollable = overflowX === "auto" || overflowX === "scroll";
    if (scrollable && (direction > 0 ? node.scrollLeft < spare - 1 : node.scrollLeft > 1)) {
      return true;
    }
  }
  return false;
}

export function useSideways(
  ref: RefObject<HTMLElement | null>,
  onStep: (step: 1 | -1) => void,
): void {
  const restsUntil = useRef(0);
  const step = useEffectEvent((target: EventTarget | null, direction: number) => {
    if (!scrollsSideways(target, direction)) {
      onStep(direction > 0 ? 1 : -1);
    }
  });

  useEffect(() => {
    const element = ref.current;
    if (element === null) {
      return;
    }
    const onWheel = (event: WheelEvent) => {
      const across = Math.abs(event.deltaX);
      if (across < LEAST_WHEEL_PX || across <= Math.abs(event.deltaY) * SIDEWAYS) {
        return;
      }
      const now = performance.now();
      if (now >= restsUntil.current) {
        restsUntil.current = now + REST_MS;
        step(event.target, event.deltaX);
      }
    };
    let touch: { x: number; y: number; at: number } | null = null;
    const onTouchStart = (event: TouchEvent) => {
      const first = event.touches[0];
      touch =
        event.touches.length === 1 && first !== undefined
          ? { x: first.clientX, y: first.clientY, at: performance.now() }
          : null;
    };
    const onTouchEnd = (event: TouchEvent) => {
      const last = event.changedTouches[0];
      if (touch === null || last === undefined) {
        return;
      }
      const dx = touch.x - last.clientX;
      const dy = touch.y - last.clientY;
      const quick = performance.now() - touch.at <= LONGEST_SWIPE_MS;
      if (quick && Math.abs(dx) >= LEAST_SWIPE_PX && Math.abs(dx) > Math.abs(dy) * SIDEWAYS) {
        step(event.target, dx);
      }
      touch = null;
    };
    element.addEventListener("wheel", onWheel, { passive: true });
    element.addEventListener("touchstart", onTouchStart, { passive: true });
    element.addEventListener("touchend", onTouchEnd, { passive: true });
    return () => {
      element.removeEventListener("wheel", onWheel);
      element.removeEventListener("touchstart", onTouchStart);
      element.removeEventListener("touchend", onTouchEnd);
    };
  }, [ref]);
}
