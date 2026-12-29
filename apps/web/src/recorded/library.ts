// The recordings that come with this build. The covers are part of the page; a recording is
// fetched when somebody wants to see it.

import { type Opened, open, type Recording } from "./recording";
import covers from "./recordings/index.json";

/** What is known of a recording before it is opened. The recorder writes the list. */
export interface Cover {
  id: string;
  title: string;
  summary: string;
  durationMs: number;
}

export const COVERS: readonly Cover[] = covers;

const FILES = import.meta.glob<string>(["./recordings/*.json", "!./recordings/index.json"], {
  query: "?url",
  import: "default",
  eager: true,
});

export async function fetchRecording(id: string): Promise<Opened> {
  const file = FILES[`./recordings/${id}.json`];
  if (file === undefined) {
    throw new Error(`there is no recording "${id}"`);
  }
  const reply = await fetch(file);
  if (!reply.ok) {
    throw new Error(`the recording "${id}" did not arrive: HTTP ${String(reply.status)}`);
  }
  return open((await reply.json()) as Recording);
}
