// Ctrl K: type a few letters, press Enter. It goes places and changes the console; nothing in
// it reaches the plant. A command to the unit is given where its consequences are on screen.

import { type KeyboardEvent, useId, useMemo, useRef, useState } from "react";
import { cn } from "@/ui/cn";
import { Layer } from "@/ui/Dialog";
import { Icon } from "@/ui/Icon";
import { SearchIcon } from "@/ui/icons";
import { type Command, find } from "./commands";

export function CommandList({
  commands,
  onClose,
}: {
  commands: readonly Command[];
  onClose: () => void;
}) {
  const [typed, setTyped] = useState("");
  const [chosen, setChosen] = useState(0);
  const listId = useId();
  const list = useRef<HTMLDivElement>(null);
  const found = useMemo(() => find(commands, typed), [commands, typed]);
  const at = Math.min(chosen, found.length - 1);
  const optionId = (index: number) => `${listId}-${String(index)}`;

  const run = (command: Command | undefined) => {
    if (command !== undefined) {
      onClose();
      command.run();
    }
  };
  const move = (to: number) => {
    const next = (to + found.length) % Math.max(found.length, 1);
    setChosen(next);
    list.current?.children[next]?.scrollIntoView({ block: "nearest" });
  };
  const onKey = (event: KeyboardEvent) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (step !== undefined) {
      event.preventDefault();
      move(at + step);
    } else if (event.key === "Enter") {
      event.preventDefault();
      run(found[at]);
    }
  };

  return (
    <Layer label="Find a command" className="mt-[12vh] w-[min(38rem,94vw)]" onClose={onClose}>
      <div className="layer-sheet max-h-[min(30rem,70dvh)]">
        <div className="flex items-center gap-2 border-b border-line px-4">
          <Icon glyph={SearchIcon} tone="muted" />
          <input
            data-first
            role="combobox"
            aria-label="Find a workspace, a trend or a setting"
            aria-expanded="true"
            aria-controls={listId}
            aria-activedescendant={found.length > 0 ? optionId(at) : undefined}
            autoComplete="off"
            spellCheck={false}
            placeholder="A workspace, a trend, a setting…"
            className="min-h-12 flex-1 bg-transparent text-[0.9375rem] outline-none placeholder:text-ink-3"
            value={typed}
            onChange={(event) => {
              setTyped(event.target.value);
              setChosen(0);
            }}
            onKeyDown={onKey}
          />
        </div>
        <div
          ref={list}
          id={listId}
          role="listbox"
          aria-label="Commands"
          className="overflow-auto p-1.5"
        >
          {found.length === 0 && <p className="px-3 py-6 text-center text-ink-3">Nothing found.</p>}
          {found.map((command, index) => (
            <button
              key={command.id}
              id={optionId(index)}
              type="button"
              role="option"
              tabIndex={-1}
              aria-selected={index === at}
              onPointerMove={() => {
                setChosen(index);
              }}
              onClick={() => {
                run(command);
              }}
              className={cn(
                "flex min-h-9 w-full items-center gap-2.5 rounded-md px-3 text-left",
                index === at && "bg-raised shadow-[inset_2px_0_0_var(--accent)]",
              )}
            >
              <Icon glyph={command.glyph} tone="muted" />
              <span className="flex-1 truncate">{command.name}</span>
              <span className="text-[0.75rem] text-ink-3">{command.group}</span>
            </button>
          ))}
        </div>
      </div>
    </Layer>
  );
}
