// What the console needs from a browser and jsdom does not have. Every stub does the least that
// the code relies on; how the real thing behaves is checked in a browser (e2e/).

// The page the tests run in prefers no colour scheme and no reduced motion: every media query
// answers "no". uPlot also reads one when its module loads.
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

// jsdom lays nothing out, so nothing ever changes its size.
window.ResizeObserver = class {
  observe = () => undefined;
  unobserve = () => undefined;
  disconnect = () => undefined;
};

Element.prototype.scrollIntoView = () => undefined;
Element.prototype.setPointerCapture = () => undefined;

// Modal dialogs open and close, and Escape asks the topmost one to cancel.
const modals: HTMLDialogElement[] = [];

HTMLDialogElement.prototype.showModal = function showModal(this: HTMLDialogElement): void {
  this.open = true;
  modals.push(this);
};

HTMLDialogElement.prototype.close = function close(this: HTMLDialogElement): void {
  this.open = false;
  modals.splice(modals.indexOf(this), 1);
};

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !event.defaultPrevented) {
    modals.at(-1)?.dispatchEvent(new Event("cancel", { cancelable: true }));
  }
});
