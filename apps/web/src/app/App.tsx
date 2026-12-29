// Who is there: nobody yet, somebody whose session is being restored, or a signed-in user with
// the console in front of them.

import { useEffect } from "react";
import { type RouteObject, RouterProvider, type RouterProviderProps } from "react-router";

import { forgetCommands } from "@/commands/log";
import { LiveProvider } from "@/live/LiveProvider";
import { SessionProvider, useSession } from "@/session/SessionProvider";
import { useDeck } from "@/store/deck";
import { usePreferences } from "@/store/preferences";
import { applyTheme, watchSystemTheme } from "@/theme";
import { Console } from "./Console";
import { SignIn } from "./SignIn";

/** One route takes every address; the deck finds the workspace that stands there. */
export const ROUTES: RouteObject[] = [{ path: "*", element: <Console /> }];

type Router = RouterProviderProps["router"];

function SignedIn({ router }: { router: Router }) {
  // What one user did and left open is not shown to the next.
  useEffect(
    () => () => {
      forgetCommands();
      useDeck.getState().reset();
    },
    [],
  );
  return (
    <LiveProvider>
      <RouterProvider router={router} />
    </LiveProvider>
  );
}

function SessionGate({ router, run }: { router: Router; run: string }) {
  const { state } = useSession();
  switch (state.status) {
    case "restoring":
      return (
        <p role="status" className="deck items-center justify-center text-ink-2">
          Restoring your session…
        </p>
      );
    case "signed_out":
      return <SignIn notice={state.notice} />;
    case "signed_in":
      // Another tab may have signed in as somebody else: then everything starts afresh.
      return <SignedIn key={`${run}:${state.user.username}:${state.user.role}`} router={router} />;
  }
}

/** Puts the operator's choices on the page, where the stylesheet finds them. */
function useLook(): void {
  const theme = usePreferences((state) => state.theme);
  const density = usePreferences((state) => state.density);
  const motion = usePreferences((state) => state.motion);
  useEffect(() => {
    applyTheme(theme);
    // While the choice is "as the system", a change of the system reaches the page.
    return theme === "system"
      ? watchSystemTheme(() => {
          applyTheme("system");
        })
      : undefined;
  }, [theme]);
  useEffect(() => {
    document.documentElement.dataset.density = density;
    document.documentElement.dataset.motion = motion;
  }, [density, motion]);
}

export function App({
  router,
  run = "",
}: {
  /** Made by whoever starts the console, so that it decides what an address looks like. */
  router: Router;
  /** Another one starts the signed-in console afresh, as a jump in a recording must. */
  run?: string;
}) {
  useLook();
  return (
    <SessionProvider>
      <SessionGate router={router} run={run} />
    </SessionProvider>
  );
}
