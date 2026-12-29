// Puts the recorded demo on the page: a gateway that answers from a recording, then the console
// as it is in front of a real one.

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createHashRouter } from "react-router";

import "uplot/dist/uPlot.min.css";
import "@/styles/index.css";
import "./recorded.css";

import { ROUTES } from "@/app/App";
import { nothingChosen, usePreferences } from "@/store/preferences";
import { applyTheme } from "@/theme";
import { newVisitor } from "./gateway";
import { install } from "./install";
import { COVERS } from "./library";
import { RecordedConsole } from "./RecordedConsole";
import type { Tape } from "./tape";

/** The parameter of an address that opens one incident: "?incident=burner-fouling". */
const INCIDENT = "incident";

export function start(container: HTMLElement): void {
  // A web page that beeps without being asked is a nuisance; the settings turn the horn up.
  if (nothingChosen()) {
    usePreferences.getState().choose({ hornVolume: 0 });
  }
  applyTheme(usePreferences.getState().theme);

  const wanted = new URLSearchParams(window.location.search).get(INCIDENT);
  const visitor = newVisitor();
  let tape: Tape | null = null;
  install(() => tape, visitor);
  createRoot(container).render(
    <StrictMode>
      <QueryClientProvider
        client={
          new QueryClient({
            // A recording answers the same however often it is asked.
            defaultOptions: { queries: { retry: false, refetchOnWindowFocus: false } },
          })
        }
      >
        <RecordedConsole
          // The address after "#" is the console's: any web server can hand out the page.
          router={createHashRouter(ROUTES)}
          visitor={visitor}
          onTape={(next) => {
            tape = next;
          }}
          asked={COVERS.find(({ id }) => id === wanted)?.id ?? null}
        />
      </QueryClientProvider>
    </StrictMode>,
  );
}
