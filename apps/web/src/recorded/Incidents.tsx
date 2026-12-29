// The first thing a visitor sees, and the way to another incident: what this page is, and what
// was recorded.

import { Button } from "@/ui/Button";
import { TitledLayer } from "@/ui/Dialog";
import { RunIcon } from "@/ui/icons";
import { ErrorNote } from "@/ui/Note";
import { COVERS, type Cover } from "./library";
import { minutes } from "./minutes";

export const SOURCE_URL = "https://github.com/dimbo1324/CogniBoiler";

function Card({
  cover: { id, title, summary, durationMs },
  first,
  onPlay,
}: {
  cover: Cover;
  first: boolean;
  onPlay: (id: string) => void;
}) {
  return (
    <li className="flex flex-col gap-2 rounded-lg border border-line bg-stage p-4">
      <h3 className="text-[0.9375rem] font-semibold">{title}</h3>
      <p className="flex-1 text-ink-2">{summary}</p>
      <div className="flex items-center justify-between">
        <span className="font-mono text-[0.75rem] text-ink-3">{minutes(durationMs)}</span>
        <Button
          weight="primary"
          glyph={RunIcon}
          data-first={first || undefined}
          aria-label={`Play: ${title}`}
          onClick={() => {
            onPlay(id);
          }}
        >
          Play
        </Button>
      </div>
    </li>
  );
}

export function Incidents({
  failed,
  onPlay,
  onClose,
}: {
  /** Why the last one could not be played. */
  failed: string | null;
  onPlay: (id: string) => void;
  onClose: () => void;
}) {
  return (
    <TitledLayer
      title="CogniBoiler, recorded"
      subtitle="A digital twin of a 300 MW steam unit: its physics, a virtual PLC, alarms, a historian and an early fault diagnosis, each a service of its own."
      className="w-[min(60rem,94vw)]"
      onClose={onClose}
    >
      <div className="flex flex-col gap-4">
        <p>
          Each incident below happened on the running platform and was recorded there, at ten times
          real speed. The console is the real one, with nothing behind it: look around, move the
          tiles, open the trends. Commands are refused, because there is no plant to give them to.
        </p>
        {failed !== null && <ErrorNote>{failed}</ErrorNote>}
        <ul className="grid gap-3 md:grid-cols-3">
          {COVERS.map((cover, index) => (
            <Card key={cover.id} cover={cover} first={index === 0} onPlay={onPlay} />
          ))}
        </ul>
        <p className="text-ink-2">
          You look at it as an administrator, so every workspace is there. Sign out to see what a
          viewer, an operator or an engineer finds. <a href={SOURCE_URL}>The source code</a> starts
          the whole platform on one computer.
        </p>
      </div>
    </TitledLayer>
  );
}
