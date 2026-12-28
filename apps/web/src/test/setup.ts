// The page the console's tests run in prefers no colour scheme and no reduced motion: every
// media query answers "no", whatever jsdom would say on its own. uPlot also reads one when its
// module loads.
window.matchMedia = (query: string): MediaQueryList =>
  ({
    matches: false,
    media: query,
    onchange: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    addListener: () => undefined,
    removeListener: () => undefined,
    dispatchEvent: () => false,
  }) as MediaQueryList;
