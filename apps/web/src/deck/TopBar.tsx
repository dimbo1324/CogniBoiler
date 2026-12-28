// The bar above the workspaces: whether the data is live, how the PLC stands, the figures a
// shift glances at all day, and the way to everything that lies over the deck.

import type { ConnectionState } from "@/api/realtime";
import type { PlantState } from "@/api/types";
import { useLive } from "@/live/LiveProvider";
import { useSession, useUser } from "@/session/SessionProvider";
import { useDeck } from "@/store/deck";
import { usePreferences } from "@/store/preferences";
import { nextTheme, type ThemeChoice } from "@/theme";
import { Badge, type BadgeTone } from "@/ui/Badge";
import { Button } from "@/ui/Button";
import { Icon, type IconGlyph } from "@/ui/Icon";
import {
  BrandIcon,
  LiveIcon,
  MapIcon,
  OfflineIcon,
  PendingIcon,
  SearchIcon,
  SettingsIcon,
  SignOutIcon,
  ThemeDarkIcon,
  ThemeLightIcon,
  ThemeSystemIcon,
} from "@/ui/icons";
import { formatReading, kelvinToCelsius, pascalsToBar, wattsToMegawatts } from "@/units";
import { PlcModeBadge } from "@/workspaces/control/PlcModeBadge";

const CONNECTION: Record<
  ConnectionState,
  { label: string; tone: BadgeTone; glyph: IconGlyph; spin?: boolean }
> = {
  connecting: { label: "Connecting…", tone: "warn", glyph: PendingIcon, spin: true },
  live: { label: "Live", tone: "ok", glyph: LiveIcon },
  reconnecting: { label: "Reconnecting…", tone: "warn", glyph: PendingIcon, spin: true },
  stopped: { label: "Offline", tone: "warn", glyph: OfflineIcon },
};

export const THEME: Record<ThemeChoice, { label: string; glyph: IconGlyph }> = {
  dark: { label: "Dark", glyph: ThemeDarkIcon },
  light: { label: "Light", glyph: ThemeLightIcon },
  system: { label: "As the system", glyph: ThemeSystemIcon },
};

/** The four figures the unit is run by. */
function Vitals({ plant }: { plant: PlantState }) {
  const figures = [
    ["Output", formatReading(wattsToMegawatts(plant.turbine.electrical_power_w), 1), "MW"],
    ["Drum", formatReading(pascalsToBar(plant.boiler.pressure_pa), 1), "bar"],
    ["Level", formatReading(plant.boiler.water_level_m, 2), "m"],
    ["Steam", formatReading(kelvinToCelsius(plant.turbine.steam_temp_in_k), 0), "°C"],
  ] as const;
  return (
    <dl className="hidden items-baseline gap-3 lg:flex xl:gap-5" aria-label="The unit now">
      {figures.map(([name, value, unit]) => (
        <div key={name} className="flex items-baseline gap-1.5">
          <dt className="text-[0.75rem] text-ink-3">{name}</dt>
          <dd className="font-mono text-[0.9375rem] font-semibold tabular-nums">
            {value}
            <span className="ml-1 text-[0.6875rem] font-normal text-ink-2">{unit}</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}

export function TopBar() {
  const { manager } = useSession();
  const user = useUser();
  const { connection: state, plant, plc } = useLive();
  const open = useDeck((deck) => deck.open);
  const theme = usePreferences((preferences) => preferences.theme);
  const choose = usePreferences((preferences) => preferences.choose);
  const connection = CONNECTION[state];
  const look = THEME[theme];

  return (
    <header className="flex h-(--topbar-h) items-center gap-2.5 border-b border-line bg-stage px-3">
      <span className="flex items-center gap-1.5 text-[0.9375rem] font-semibold">
        <Icon glyph={BrandIcon} className="text-heat" />
        CogniBoiler
      </span>
      <Badge
        tone={connection.tone}
        glyph={connection.glyph}
        spin={connection.spin}
        label="Live data connection"
      >
        {connection.label}
      </Badge>
      <PlcModeBadge plc={plc} />
      <div className="flex min-w-0 flex-1 justify-center overflow-hidden">
        {plant && <Vitals plant={plant} />}
      </div>
      <Button
        weight="quiet"
        glyph={SearchIcon}
        name="Find a workspace, a trend or a setting (Ctrl K)"
        onClick={() => {
          open("commands");
        }}
      >
        <span className="hidden xl:inline">Find</span>
        <kbd className="hidden rounded border border-line px-1 font-mono text-[0.6875rem] text-ink-3 xl:inline">
          Ctrl K
        </kbd>
      </Button>
      <Button
        weight="quiet"
        glyph={MapIcon}
        name="Map of the workspaces (M)"
        onClick={() => {
          open("map");
        }}
      />
      <Button
        weight="quiet"
        glyph={look.glyph}
        name={`Theme: ${look.label.toLowerCase()}`}
        onClick={() => {
          choose({ theme: nextTheme(theme) });
        }}
      />
      <Button
        weight="quiet"
        glyph={SettingsIcon}
        name="Settings"
        onClick={() => {
          open("settings");
        }}
      />
      <span className="h-5 border-l border-line" />
      <output aria-label="Signed in as" className="whitespace-nowrap">
        {user.username} <span className="hidden text-ink-3 xl:inline">({user.role})</span>
      </output>
      <Button
        weight="quiet"
        glyph={SignOutIcon}
        name="Sign out"
        onClick={() => {
          void manager.signOut();
        }}
      />
    </header>
  );
}
