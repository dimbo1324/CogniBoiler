// The signed-in console: the workspaces this user may open, on one deck, with everything that
// lies over it.

import { useMemo } from "react";
import { useLocation, useNavigate } from "react-router";

import { AlarmStrip } from "@/alarms/AlarmStrip";
import { CommandList } from "@/deck/CommandList";
import type { Command } from "@/deck/commands";
import { Deck } from "@/deck/Deck";
import { Notices } from "@/deck/Notices";
import { Settings } from "@/deck/Settings";
import { THEME, TopBar } from "@/deck/TopBar";
import { can } from "@/session/roles";
import { useRole, useSession } from "@/session/SessionProvider";
import { useDeck } from "@/store/deck";
import { usePreferences } from "@/store/preferences";
import type { ThemeChoice } from "@/theme";
import { TREND_PARAMETERS } from "@/trends/parameters";
import { useShowTrend } from "@/trends/useShowTrend";
import {
  FirstBoardIcon,
  MapIcon,
  MaximiseIcon,
  PinIcon,
  SettingsIcon,
  SignOutIcon,
  TrendsIcon,
} from "@/ui/icons";
import { InfoNote } from "@/ui/Note";
import { WORKSPACES } from "@/workspaces/workspaces";

/** Everything Ctrl K finds: places and settings. Nothing here reaches the plant. */
function useCommands(): Command[] {
  const navigate = useNavigate();
  const showTrend = useShowTrend();
  const role = useRole();
  const { manager } = useSession();
  return useMemo(() => {
    const { choose, forgetLayouts } = usePreferences.getState();
    const { open, setMaximised } = useDeck.getState();
    return [
      ...WORKSPACES.filter(({ permission }) => !permission || can(role, permission)).map(
        ({ path, title, purpose, glyph }): Command => ({
          id: `go:${path}`,
          group: "Workspace",
          name: title,
          words: purpose,
          glyph,
          run: () => {
            void navigate(path);
          },
        }),
      ),
      ...TREND_PARAMETERS.map(
        ({ id, label, unit }): Command => ({
          id: `trend:${id}`,
          group: "Trend",
          name: label,
          words: `${unit} chart`,
          glyph: TrendsIcon,
          run: () => {
            showTrend(id);
          },
        }),
      ),
      ...(Object.keys(THEME) as ThemeChoice[]).map(
        (theme): Command => ({
          id: `theme:${theme}`,
          group: "Setting",
          name: `Theme: ${THEME[theme].label.toLowerCase()}`,
          words: "colour appearance",
          glyph: THEME[theme].glyph,
          run: () => {
            choose({ theme });
          },
        }),
      ),
      {
        id: "maximise",
        group: "Setting",
        name: "This workspace over the whole window",
        words: "maximise full screen",
        glyph: MaximiseIcon,
        run: () => {
          setMaximised(true);
        },
      },
      {
        id: "pin",
        group: "Setting",
        name: "Bars: keep them in place or let them fold away",
        words: "pin dock",
        glyph: PinIcon,
        run: () => {
          choose({ barsPinned: !usePreferences.getState().barsPinned });
        },
      },
      {
        id: "first",
        group: "Setting",
        name: "Arrange every workspace as at first",
        words: "reset layout tiles",
        glyph: FirstBoardIcon,
        run: forgetLayouts,
      },
      {
        id: "map",
        group: "Setting",
        name: "Map of the workspaces",
        glyph: MapIcon,
        run: () => {
          open("map");
        },
      },
      {
        id: "settings",
        group: "Setting",
        name: "Settings",
        words: "keys shortcuts horn density motion",
        glyph: SettingsIcon,
        run: () => {
          open("settings");
        },
      },
      {
        id: "sign-out",
        group: "Session",
        name: "Sign out",
        glyph: SignOutIcon,
        run: () => {
          void manager.signOut();
        },
      },
    ];
  }, [manager, navigate, role, showTrend]);
}

export function Console() {
  const role = useRole();
  const { pathname } = useLocation();
  const overlay = useDeck((state) => state.overlay);
  const close = useDeck((state) => state.close);
  const commands = useCommands();
  const open = useMemo(
    () => WORKSPACES.filter(({ permission }) => !permission || can(role, permission)),
    [role],
  );
  const exists = WORKSPACES.some(({ path }) => path === pathname);
  return (
    <>
      <Deck
        workspaces={open}
        topBar={<TopBar />}
        strip={<AlarmStrip />}
        refusal={
          <InfoNote>
            {exists
              ? `This workspace is not available to the ${role ?? "current"} role.`
              : "There is no workspace at this address."}
          </InfoNote>
        }
      />
      {overlay === "commands" && <CommandList commands={commands} onClose={close} />}
      {overlay === "settings" && <Settings onClose={close} />}
      <Notices />
    </>
  );
}
