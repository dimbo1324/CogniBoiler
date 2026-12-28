// All workspaces at once, each with what it is for. M opens it; a number or a click goes there.

import { useEffect, useEffectEvent } from "react";

import { TitledLayer } from "@/ui/Dialog";
import { Icon } from "@/ui/Icon";
import { type Standing, twoDigits } from "./workspace";

export function DeckMap({
  standings,
  current,
  onGo,
  onClose,
}: {
  standings: readonly Standing[];
  current: number;
  onGo: (index: number) => void;
  onClose: () => void;
}) {
  const onKey = useEffectEvent((event: KeyboardEvent) => {
    const digit = Number.parseInt(event.key, 10);
    if (digit >= 1 && digit <= standings.length) {
      onGo(digit - 1);
      onClose();
    } else if (event.key.toLowerCase() === "m") {
      onClose();
    }
  });
  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  return (
    <TitledLayer
      title="Workspaces"
      subtitle="They stand side by side; after the last one comes the first."
      className="w-[min(64rem,94vw)]"
      onClose={onClose}
    >
      <ol className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        {standings.map(({ workspace, number }, index) => (
          <li key={workspace.path}>
            <button
              type="button"
              data-first={index === current || undefined}
              aria-current={index === current ? "page" : undefined}
              onClick={() => {
                onGo(index);
                onClose();
              }}
              className="flex h-full w-full flex-col gap-1.5 rounded-lg border border-line bg-stage p-3.5 text-left hover:border-strong aria-[current]:border-accent"
            >
              <span className="flex w-full items-center justify-between">
                <span className="font-mono text-[0.75rem] font-semibold text-accent">
                  {twoDigits(number)}
                </span>
                <Icon glyph={workspace.glyph} tone="muted" />
              </span>
              <span className="text-[0.9375rem] font-semibold">{workspace.title}</span>
              <span className="text-ink-2">{workspace.purpose}</span>
            </button>
          </li>
        ))}
      </ol>
    </TitledLayer>
  );
}
