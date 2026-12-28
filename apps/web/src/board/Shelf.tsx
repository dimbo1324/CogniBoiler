// Tiles that are put away, in the heading of their workspace: a few as buttons in a row, many
// in a sheet that opens under one button. Beside them, two ways to put the board in order.

import { useEffect, useId, useRef, useState } from "react";

import { Button } from "@/ui/Button";
import { BoardIcon, FirstBoardIcon, TakeIcon, TidyIcon } from "@/ui/icons";

export interface ShelvedTile {
  id: string;
  title: string;
}

/** More than this and a row would hide some of them. */
const IN_A_ROW = 3;

function Tiles({
  shelved,
  onTake,
}: {
  shelved: readonly ShelvedTile[];
  onTake: (id: string) => void;
}) {
  return shelved.map(({ id, title }) => (
    <li key={id} className="shrink-0">
      <Button
        small
        glyph={TakeIcon}
        className="w-full justify-start!"
        title={`Put ${title} on the board`}
        onClick={() => {
          onTake(id);
        }}
      >
        {title}
      </Button>
    </li>
  ));
}

export function Shelf({
  shelved,
  changed,
  onTake,
  onTidy,
  onFirst,
}: {
  shelved: readonly ShelvedTile[];
  /** The board is no longer as the console first showed it. */
  changed: boolean;
  onTake: (id: string) => void;
  onTidy: () => void;
  onFirst: () => void;
}) {
  const [open, setOpen] = useState(false);
  const sheetId = useId();
  const sheet = useRef<HTMLDivElement>(null);
  const many = shelved.length > IN_A_ROW;
  const showSheet = many && open;

  useEffect(() => {
    if (!showSheet) {
      return;
    }
    const close = (event: Event) => {
      const outside = event.target instanceof Node && !sheet.current?.contains(event.target);
      if (event instanceof KeyboardEvent ? event.key === "Escape" : outside) {
        event.preventDefault();
        setOpen(false);
      }
    };
    // Before the board and the deck, whose Escape means something else.
    window.addEventListener("keydown", close, { capture: true });
    window.addEventListener("pointerdown", close);
    return () => {
      window.removeEventListener("keydown", close, { capture: true });
      window.removeEventListener("pointerdown", close);
    };
  }, [showSheet]);

  return (
    <>
      {many ? (
        <div ref={sheet} className="ml-auto">
          <Button
            small
            glyph={BoardIcon}
            aria-expanded={open}
            aria-controls={sheetId}
            onClick={() => {
              setOpen(!open);
            }}
          >
            {shelved.length} more on the shelf
          </Button>
          {open && (
            <ul id={sheetId} className="shelf-sheet" aria-label="Shelf">
              <Tiles shelved={shelved} onTake={onTake} />
            </ul>
          )}
        </div>
      ) : (
        <ul className="shelf" aria-label="Shelf">
          <Tiles shelved={shelved} onTake={onTake} />
        </ul>
      )}
      {changed && (
        <div className="flex shrink-0">
          <Button
            small
            weight="quiet"
            glyph={TidyIcon}
            name="Let the tiles fill the free space"
            onClick={onTidy}
          />
          <Button
            small
            weight="quiet"
            glyph={FirstBoardIcon}
            name="Arrange the board as at first"
            onClick={onFirst}
          />
        </div>
      )}
    </>
  );
}
