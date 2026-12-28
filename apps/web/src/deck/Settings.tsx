// How the console looks and behaves for this operator. Everything applies at once and is kept
// in this browser.

import { type Density, type Motion, usePreferences } from "@/store/preferences";
import type { ThemeChoice } from "@/theme";
import { Button } from "@/ui/Button";
import { TitledLayer } from "@/ui/Dialog";
import { Check, Field, TextInput } from "@/ui/Field";
import { FirstBoardIcon } from "@/ui/icons";
import { Segments } from "@/ui/Segments";
import { THEME } from "./TopBar";
import { SHORTCUTS } from "./useDeckKeys";

const THEMES = (Object.keys(THEME) as ThemeChoice[]).map((value) => ({
  value,
  label: THEME[value].label,
}));
const DENSITIES: readonly { value: Density; label: string }[] = [
  { value: "roomy", label: "Roomy" },
  { value: "compact", label: "Compact" },
];
const MOTIONS: readonly { value: Motion; label: string }[] = [
  { value: "full", label: "Sliding" },
  { value: "calm", label: "None" },
];

export function Settings({ onClose }: { onClose: () => void }) {
  const preferences = usePreferences();
  const { choose } = preferences;
  return (
    <TitledLayer
      kind="drawer"
      title="Settings"
      subtitle="Kept in this browser."
      className="w-[min(24rem,94vw)]"
      onClose={onClose}
    >
      <div className="flex flex-col gap-5">
        <Setting title="Theme">
          <Segments
            name="Theme"
            options={THEMES}
            value={preferences.theme}
            onChoose={(theme) => {
              choose({ theme });
            }}
          />
        </Setting>
        <Setting title="Size of everything">
          <Segments
            name="Size of everything"
            options={DENSITIES}
            value={preferences.density}
            onChoose={(density) => {
              choose({ density });
            }}
          />
        </Setting>
        <Setting title="Movement between workspaces">
          <Segments
            name="Movement between workspaces"
            options={MOTIONS}
            value={preferences.motion}
            onChoose={(motion) => {
              choose({ motion });
            }}
          />
        </Setting>
        <Check
          label="Keep the bars in place"
          checked={preferences.barsPinned}
          onChange={(event) => {
            choose({ barsPinned: event.target.checked });
          }}
        />
        <Field
          label="Loudness of the alarm horn"
          hint="The horn sounds while a critical alarm is not acknowledged."
        >
          <TextInput
            type="range"
            min={0.1}
            max={1}
            step={0.1}
            className="border-0 bg-transparent px-0 accent-(--accent)"
            value={preferences.hornVolume}
            onChange={(event) => {
              choose({ hornVolume: Number(event.target.value) });
            }}
          />
        </Field>
        <Setting title="Tiles and curtains">
          <Button glyph={FirstBoardIcon} onClick={preferences.forgetLayouts}>
            Arrange every workspace as at first
          </Button>
        </Setting>
        <Setting title="Keys">
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5">
            {SHORTCUTS.map(([keys, meaning]) => (
              <div key={keys} className="contents">
                <dt className="font-mono text-[0.75rem] text-ink-3">{keys}</dt>
                <dd className="text-ink-2">{meaning}</dd>
              </div>
            ))}
          </dl>
        </Setting>
      </div>
    </TitledLayer>
  );
}

function Setting({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col items-start gap-1.5">
      <h3 className="text-[0.75rem] text-ink-2">{title}</h3>
      {children}
    </section>
  );
}
