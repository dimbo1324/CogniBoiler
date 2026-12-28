// -----------
// entry point
// -----------
// Starts the console in the page of index.html; the work is in app/start.tsx.

import { start } from "@/app/start";

start(document.getElementById("root") as HTMLElement);
