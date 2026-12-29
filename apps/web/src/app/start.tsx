// Puts the console on the page: the styles, the cache of the gateway's answers, the app.

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter } from "react-router";

import "uplot/dist/uPlot.min.css";
import "@/styles/index.css";

import { ApiError } from "@/api/http";
import { usePreferences } from "@/store/preferences";
import { applyTheme } from "@/theme";
import { App, ROUTES } from "./App";

const MOST_RETRIES = 2;

/** A refused request (4xx) will be refused again; an outage is worth another try. */
function worthRetrying(failures: number, error: unknown): boolean {
  const refused = error instanceof ApiError && error.status >= 400 && error.status < 500;
  return failures < MOST_RETRIES && !refused;
}

export function start(container: HTMLElement): void {
  // Before the first paint, so that a light console never flashes dark or the other way.
  applyTheme(usePreferences.getState().theme);
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: worthRetrying, refetchOnWindowFocus: false } },
  });
  createRoot(container).render(
    <StrictMode>
      <QueryClientProvider client={queryClient}>
        <App router={createBrowserRouter(ROUTES)} />
      </QueryClientProvider>
    </StrictMode>,
  );
}
