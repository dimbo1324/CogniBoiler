// Following the story: the console goes by itself to the workspace where the present moment
// shows best. It stops as soon as the visitor goes somewhere else, and starts again when asked.

import { useEffect, useRef, useState } from "react";
import type { RouterProviderProps } from "react-router";

import type { Role } from "@/api/types";
import { can } from "@/session/roles";
import { WORKSPACES } from "@/workspaces/workspaces";
import type { Moment } from "./recording";

/** A role that has no such workspace stays where it is. */
function mayOpen(role: Role | null, path: string): boolean {
  const workspace = WORKSPACES.find((item) => item.path === path);
  return workspace !== undefined && (!workspace.permission || can(role, workspace.permission));
}

export function useFollowing(
  router: RouterProviderProps["router"],
  moment: Moment | undefined,
  role: Role | null,
) {
  // An address that names a workspace is a wish of its own.
  const [following, setFollowing] = useState(() => router.state.location.pathname === "/");
  const look = moment !== undefined && mayOpen(role, moment.look) ? moment.look : null;
  /** Where the story has sent the console; anywhere else the visitor went alone. */
  const sentTo = useRef<string | null>(null);

  useEffect(() => {
    if (following && look !== null) {
      sentTo.current = look;
      void router.navigate(look);
    }
  }, [following, look, router]);

  useEffect(
    () =>
      router.subscribe(({ location, navigation }) => {
        const arrived = navigation.state === "idle";
        if (arrived && sentTo.current !== null && location.pathname !== sentTo.current) {
          sentTo.current = null;
          setFollowing(false);
        }
      }),
    [router],
  );

  return [following, setFollowing] as const;
}
