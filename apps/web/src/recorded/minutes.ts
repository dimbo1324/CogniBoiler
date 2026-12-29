/** A length of time as a player shows it: "2:05". */
export function minutes(ms: number): string {
  const seconds = Math.floor(Math.max(ms, 0) / 1000);
  return `${String(Math.floor(seconds / 60))}:${String(seconds % 60).padStart(2, "0")}`;
}
