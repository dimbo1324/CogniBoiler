// A workspace laid out in tiles. The operator moves a tile by its title bar, pulls its edges,
// puts it on the shelf or opens it over the whole board; the arrangement is remembered. Every
// one of these has a key as well, on the grip at the left end of the title bar.

import {
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
  type PointerEvent as ReactPointerEvent,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
} from "react";

import { WorkspaceHead } from "@/deck/WorkspaceHead";
import { useDeck } from "@/store/deck";
import { notify } from "@/store/notices";
import { usePreferences } from "@/store/preferences";
import { Button } from "@/ui/Button";
import { cn } from "@/ui/cn";
import { Frame } from "@/ui/Frame";
import type { IconGlyph } from "@/ui/Icon";
import { FillIcon, GripIcon, ShelveIcon, UnfillIcon } from "@/ui/icons";
import {
  alike,
  arrange,
  COLUMNS,
  type Edge,
  type Landing,
  land,
  type Placed,
  pull,
  type Rect,
  ROWS,
  remember,
  shelve,
  type Tiles,
  tidy,
  unshelve,
} from "./layout";
import { Shelf } from "./Shelf";
import { useStrip } from "./useStrip";

export interface TileSpec {
  id: string;
  title: string;
  /** The region's name for assistive technology, where the title says too little. */
  label?: string;
  glyph?: IconGlyph;
  badge?: ReactNode;
  /** Buttons of the tile's own in its title bar. */
  tools?: ReactNode;
  /** The first place, in cells: x, y, width, height. */
  at: readonly [number, number, number, number];
  /** The smallest size that still shows something useful, in cells. */
  least: readonly [number, number];
  /** Starts on the shelf. */
  shelved?: boolean;
  /** Takes both rows where a narrow window shows the tiles as a strip. */
  tall?: boolean;
  bodyClassName?: string;
  content: ReactNode;
}

const EDGES: readonly Edge[] = ["n", "s", "e", "w", "ne", "nw", "se", "sw"];
const ARROWS: Record<string, readonly [number, number]> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};
const WHOLE_BOARD: Rect = { x: 0, y: 0, w: COLUMNS, h: ROWS };

function placeStyle({ x, y, w, h }: Rect): CSSProperties {
  return { "--x": x, "--y": y, "--w": w, "--h": h } as CSSProperties;
}

/** A tile in the operator's hand. */
interface Held {
  id: string;
  edge: Edge | null;
  /** Where the pointer took it, and the size of a cell with its gap, in pixels. */
  start: { x: number; y: number };
  cell: { w: number; h: number };
  board: { left: number; top: number };
  /** How far the pointer has gone since, in pixels. */
  gone: { x: number; y: number };
  landing: Landing | null;
  refused: boolean;
}

export function Board({
  id: boardId,
  specs,
  tools,
}: {
  id: string;
  specs: readonly TileSpec[];
  /** Controls of the whole workspace, such as a range of time. */
  tools?: ReactNode;
}) {
  const boardRef = useRef<HTMLDivElement>(null);
  const strip = useStrip(boardRef);
  const saved = usePreferences((state) => state.boards[boardId]);
  const keepBoard = usePreferences((state) => state.keepBoard);
  const forgetBoard = usePreferences((state) => state.forgetBoard);
  const [held, setHeld] = useState<Held | null>(null);
  const [full, setFull] = useState<string | null>(null);
  const [said, setSaid] = useState("");

  const shape = specs.map((spec) => `${spec.id}:${spec.at.join()}:${spec.least.join()}`).join(" ");
  // biome-ignore lint/correctness/useExhaustiveDependencies: `shape` stands for the places in `specs`, whose contents change with every reading
  const defaults = useMemo<Tiles>(
    () =>
      specs.map(({ id, at: [x, y, w, h], least: [minW, minH], shelved = false }) => {
        return { id, x, y, w, h, minW, minH, shelved };
      }),
    [shape],
  );
  const tiles = useMemo(() => arrange(defaults, saved), [defaults, saved]);
  // While an edge is pulled the board shows the result before it is kept.
  const [pulled, setPulled] = useState<Tiles | null>(null);
  const shown = pulled ?? tiles;

  const keep = (next: Tiles) => {
    // Back at the first arrangement, by whatever way, there is nothing to remember.
    if (alike(next, defaults)) {
      forgetBoard(boardId);
    } else {
      keepBoard(boardId, remember(next));
    }
  };
  const titleOf = (id: string) => specs.find((spec) => spec.id === id)?.title ?? id;

  useEffect(() => {
    if (full === null) {
      return;
    }
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) {
        event.preventDefault();
        setFull(null);
      }
    };
    // Before the deck hears it: Escape closes the tile first and the whole window after.
    window.addEventListener("keydown", onKey, { capture: true });
    return () => {
      window.removeEventListener("keydown", onKey, { capture: true });
    };
  }, [full]);

  // ─── By hand ──────────────────────────────────────────────────────────────

  const take = (event: ReactPointerEvent<HTMLElement>, id: string, edge: Edge | null) => {
    const board = boardRef.current?.getBoundingClientRect();
    const onButton = event.target instanceof Element && event.target.closest("button") !== null;
    if (event.button !== 0 || board === undefined || strip || full !== null || onButton) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    event.currentTarget.setPointerCapture(event.pointerId);
    setHeld({
      id,
      edge,
      start: { x: event.clientX, y: event.clientY },
      cell: { w: board.width / COLUMNS, h: board.height / ROWS },
      board: { left: board.left, top: board.top },
      gone: { x: 0, y: 0 },
      landing: null,
      refused: false,
    });
  };

  const carry = (event: ReactPointerEvent<HTMLElement>) => {
    if (held === null) {
      return;
    }
    const gone = { x: event.clientX - held.start.x, y: event.clientY - held.start.y };
    const dx = Math.round(gone.x / held.cell.w);
    const dy = Math.round(gone.y / held.cell.h);
    if (held.edge !== null) {
      const next = pull(tiles, held.id, held.edge, dx, dy);
      if (next !== null) {
        setPulled(next);
      }
      setHeld({ ...held, gone, refused: next === null });
      return;
    }
    const cell = {
      x: Math.floor((event.clientX - held.board.left) / held.cell.w),
      y: Math.floor((event.clientY - held.board.top) / held.cell.h),
    };
    setHeld({ ...held, gone, landing: land(tiles, held.id, dx, dy, cell) });
  };

  const drop = (kept: boolean) => {
    if (held === null) {
      return;
    }
    if (kept && pulled !== null) {
      keep(pulled);
    } else if (kept && held.landing !== null && held.landing.outcome !== "blocked") {
      keep(held.landing.tiles);
    }
    setHeld(null);
    setPulled(null);
  };

  const hold = (id: string, edge: Edge | null) => ({
    onPointerDown: (event: ReactPointerEvent<HTMLElement>) => {
      take(event, id, edge);
    },
    onPointerMove: carry,
    onPointerUp: () => {
      drop(true);
    },
    onPointerCancel: () => {
      drop(false);
    },
  });

  // ─── By key, and by button ────────────────────────────────────────────────

  const onGripKey = (event: KeyboardEvent<HTMLElement>, tile: Placed) => {
    const arrow = ARROWS[event.key];
    if (arrow === undefined || strip) {
      return;
    }
    event.preventDefault();
    const [dx, dy] = arrow;
    if (event.shiftKey) {
      const next = pull(tiles, tile.id, "se", dx, dy);
      if (next === null) {
        setSaid(`No room to resize ${titleOf(tile.id)}.`);
        return;
      }
      keep(next);
      const size = next.find((item) => item.id === tile.id) as Placed;
      setSaid(`${titleOf(tile.id)}: ${String(size.w)} by ${String(size.h)}.`);
      return;
    }
    // One cell on if that is free, else over to the tile that stands there.
    const next = {
      x: dx > 0 ? tile.x + tile.w : tile.x + dx,
      y: dy > 0 ? tile.y + tile.h : tile.y + dy,
    };
    const landing = land(tiles, tile.id, dx, dy, next);
    if (landing.outcome === "blocked" || alike(landing.tiles, tiles)) {
      setSaid(`${titleOf(tile.id)} cannot move there.`);
      return;
    }
    keep(landing.tiles);
    const { x, y } = landing.rect;
    setSaid(`${titleOf(tile.id)}: column ${String(x + 1)}, row ${String(y + 1)}.`);
  };

  const takeOffShelf = (id: string) => {
    const next = unshelve(tiles, id);
    if (next === null) {
      notify({
        tone: "info",
        title: "No room on the board",
        text: "Put another tile on the shelf or make one smaller first.",
      });
      return;
    }
    keep(next);
    setSaid(`${titleOf(id)} is on the board.`);
  };

  // Somebody asked for a tile by its name, in the command list.
  const wanted = useDeck((state) => (state.wanted?.board === boardId ? state.wanted.tile : null));
  const [called, setCalled] = useState<string | null>(null);
  const answer = useEffectEvent((id: string) => {
    if (tiles.find((tile) => tile.id === id)?.shelved) {
      takeOffShelf(id);
    }
    setFull(null);
    setCalled(id);
    useDeck.getState().want(null);
  });
  useEffect(() => {
    if (wanted !== null) {
      answer(wanted);
    }
  }, [wanted]);

  const landing = held?.landing ?? null;
  return (
    <>
      <WorkspaceHead tools={tools}>
        <Shelf
          shelved={shown
            .filter((tile) => tile.shelved)
            .map((tile) => ({ id: tile.id, title: titleOf(tile.id) }))}
          changed={saved !== undefined}
          onTake={takeOffShelf}
          onTidy={() => {
            keep(tidy(tiles));
          }}
          onFirst={() => {
            forgetBoard(boardId);
          }}
        />
      </WorkspaceHead>
      <div
        ref={boardRef}
        className={cn("board", strip && "strip")}
        style={{ "--columns": COLUMNS, "--rows": ROWS } as CSSProperties}
      >
        {landing !== null && (
          <div
            className="landing"
            data-outcome={landing.outcome}
            style={placeStyle(landing.rect)}
            aria-hidden="true"
          >
            {landing.outcome === "blocked" && "No room here"}
            {landing.outcome === "swapped" && "Change places"}
          </div>
        )}
        {specs.map((spec) => {
          const tile = shown.find((item) => item.id === spec.id);
          if (tile === undefined || tile.shelved) {
            return null;
          }
          const isFull = full === spec.id;
          const inHand = held?.id === spec.id ? held : null;
          const style = placeStyle(isFull ? WHOLE_BOARD : tile);
          if (inHand !== null && inHand.edge === null) {
            style.transform = `translate(${String(inHand.gone.x)}px, ${String(inHand.gone.y)}px)`;
          }
          return (
            <Frame
              key={spec.id}
              title={spec.title}
              label={spec.label}
              glyph={spec.glyph}
              badge={spec.badge}
              className="tile"
              bodyClassName={spec.bodyClassName}
              style={style}
              data-tile={spec.id}
              data-tall={spec.tall || undefined}
              data-full={isFull || undefined}
              data-held={inHand !== null || undefined}
              data-refused={inHand?.refused || undefined}
              data-called={called === spec.id || undefined}
              onAnimationEnd={() => {
                setCalled(null);
              }}
              inert={full !== null && !isFull}
              bar={{
                ...hold(spec.id, null),
                onDoubleClick: () => {
                  setFull(isFull ? null : spec.id);
                },
              }}
              actions={
                <>
                  {spec.tools}
                  {!strip && !isFull && (
                    <Button
                      small
                      weight="quiet"
                      glyph={GripIcon}
                      className="tile-tool"
                      data-owns-arrows=""
                      aria-label={`Arrange ${spec.title}`}
                      title="Arrow keys move this tile, with Shift they resize it"
                      onKeyDown={(event) => {
                        onGripKey(event, tile);
                      }}
                    />
                  )}
                  {!isFull && (
                    <Button
                      small
                      weight="quiet"
                      glyph={ShelveIcon}
                      className="tile-tool"
                      name={`Put ${spec.title} on the shelf`}
                      onClick={() => {
                        keep(shelve(tiles, spec.id));
                        setSaid(`${spec.title} is on the shelf.`);
                      }}
                    />
                  )}
                  <Button
                    small
                    weight="quiet"
                    glyph={isFull ? UnfillIcon : FillIcon}
                    className="tile-tool"
                    name={isFull ? `Back to all tiles` : `Open ${spec.title} over the whole board`}
                    onClick={() => {
                      setFull(isFull ? null : spec.id);
                    }}
                  />
                </>
              }
              overlay={
                !strip &&
                !isFull &&
                EDGES.map((edge) => (
                  <div key={edge} className={`pull ${edge}`} {...hold(spec.id, edge)} />
                ))
              }
            >
              {spec.content}
            </Frame>
          );
        })}
      </div>
      <p className="sr-only" role="status">
        {said}
      </p>
    </>
  );
}
