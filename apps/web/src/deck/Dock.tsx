// The bar under the workspaces: where the deck stands, every workspace by its number and name,
// and what the bars themselves do.

import { useEffect, useRef } from "react";

import { usePreferences } from "@/store/preferences";
import { Button } from "@/ui/Button";
import { cn } from "@/ui/cn";
import { MaximiseIcon, PinIcon, RestoreIcon, UnpinIcon } from "@/ui/icons";
import { type Standing, twoDigits } from "./workspace";

const CENTRE = 20;
const RIM = 17;

/** A dial with a mark per workspace. Its pointer travels with the deck and never turns back. */
function Dial({ count, current, turn }: { count: number; current: number; turn: number }) {
  const at = (index: number, radius: number) => {
    const angle = ((index / count) * 360 - 90) * (Math.PI / 180);
    return { x: CENTRE + Math.cos(angle) * radius, y: CENTRE + Math.sin(angle) * radius };
  };
  return (
    <svg viewBox="0 0 40 40" className="hidden size-10 shrink-0 md:block" aria-hidden="true">
      <circle cx={CENTRE} cy={CENTRE} r={RIM} className="fill-sunken stroke-line" />
      {Array.from({ length: count }, (_, index) => {
        const mark = at(index, RIM - 4);
        return (
          <circle
            key={twoDigits(index)}
            cx={mark.x}
            cy={mark.y}
            r={index === current ? 0 : 1}
            className="fill-ink-3"
          />
        );
      })}
      <g
        className="dial-pointer"
        style={{ transform: `rotate(${String((turn / Math.max(count, 1)) * 360)}deg)` }}
      >
        <circle cx={CENTRE} cy={CENTRE - RIM + 4} r="2.5" className="fill-heat" />
        <path d="M 15.5 4.1 A 17 17 0 0 1 24.5 4.1" className="fill-none stroke-heat stroke-2" />
      </g>
      <text
        x={CENTRE}
        y={CENTRE + 4}
        textAnchor="middle"
        className="fill-ink font-mono text-[11px] font-semibold"
      >
        {current < 0 ? "–" : twoDigits(current + 1)}
      </text>
    </svg>
  );
}

export function Dock({
  standings,
  current,
  turn,
  maximised,
  onGo,
  onMaximise,
}: {
  standings: readonly Standing[];
  current: number;
  turn: number;
  maximised: boolean;
  onGo: (index: number) => void;
  onMaximise: () => void;
}) {
  const pinned = usePreferences((state) => state.barsPinned);
  const choose = usePreferences((state) => state.choose);
  // On a narrow window the names do not all fit: the one the deck stands at moves into sight.
  const names = useRef<HTMLElement>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: the mark moves with `current`
  useEffect(() => {
    const row = names.current;
    const here = row?.querySelector<HTMLElement>("[aria-current]");
    if (row && here) {
      const beside = (row.clientWidth - here.offsetWidth) / 2;
      row.scrollLeft = here.offsetLeft - row.offsetLeft - beside;
    }
  }, [current]);
  return (
    <footer className="dock">
      <Dial count={standings.length} current={current} turn={turn} />
      <nav ref={names} aria-label="Workspaces" className="flex min-w-0 gap-0.5 overflow-x-auto">
        {standings.map(({ workspace, number }, index) => (
          <button
            key={workspace.path}
            type="button"
            aria-current={index === current ? "page" : undefined}
            title={`${workspace.purpose} (${String(number)})`}
            onClick={() => {
              onGo(index);
            }}
            className={cn(
              "flex min-h-8 shrink-0 items-center gap-1.5 rounded-md px-2.5 text-ink-2 transition-colors hover:bg-raised hover:text-ink",
              "aria-[current]:bg-raised aria-[current]:font-semibold aria-[current]:text-ink aria-[current]:shadow-[inset_0_-2px_0_var(--accent)]",
            )}
          >
            <span className="font-mono text-[0.6875rem] text-ink-3" aria-hidden="true">
              {twoDigits(number)}
            </span>
            {workspace.name}
          </button>
        ))}
      </nav>
      <div className="flex shrink-0 border-l border-line pl-1.5">
        <Button
          weight="quiet"
          glyph={maximised ? RestoreIcon : MaximiseIcon}
          name={maximised ? "Bring the bars back (F)" : "This workspace over the whole window (F)"}
          aria-pressed={maximised}
          onClick={onMaximise}
        />
        <Button
          weight="quiet"
          glyph={pinned ? PinIcon : UnpinIcon}
          name={pinned ? "Let the bars fold away" : "Keep the bars in place"}
          aria-pressed={pinned}
          onClick={() => {
            choose({ barsPinned: !pinned });
          }}
        />
      </div>
    </footer>
  );
}
