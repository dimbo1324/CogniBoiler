// Puts a recording where the console expects the network: `fetch` for the gateway's routes, the
// WebSocket, and the clock of the page. The console itself does not know; every module of it runs
// as it does in front of a real gateway.

import { answer, type Visitor } from "./gateway";
import { RecordedSocket } from "./socket";
import type { Tape } from "./tape";

/** The gateway's routes; any other address is a file of this page. */
const GATEWAY = /^\/(api|auth)\//u;

/**
 * `tape` tells which recording plays now; before the first one the page lives in the present.
 * Returns the way back, for the tests: a page that plays recordings never needs it.
 */
export function install(tape: () => Tape | null, visitor: Visitor): () => void {
  const browser = { fetch: window.fetch, WebSocket: window.WebSocket, now: Date.now };

  window.fetch = (input, init) => {
    const url = new URL(input instanceof Request ? input.url : input, window.location.href);
    const playing = tape();
    if (playing === null || !GATEWAY.test(url.pathname)) {
      return browser.fetch.call(window, input, init);
    }
    const body: unknown = typeof init?.body === "string" ? JSON.parse(init.body) : null;
    const reply = answer(playing, visitor, init?.method ?? "GET", url, body);
    return Promise.resolve(
      new Response(JSON.stringify(reply.body), {
        status: reply.status,
        headers: { "Content-Type": "application/json" },
      }),
    );
  };
  // The console calls it with `new` and an address; there is one place to connect to.
  window.WebSocket = function connect() {
    return new RecordedSocket(tape() as Tape);
  } as unknown as typeof WebSocket;
  // A chart that ends "now", an alarm raised "a minute ago": now is the moment of the recording.
  Date.now = () => tape()?.now() ?? browser.now();

  return () => {
    window.fetch = browser.fetch;
    window.WebSocket = browser.WebSocket;
    Date.now = browser.now;
  };
}
