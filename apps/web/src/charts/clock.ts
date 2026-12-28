// Moments on a chart: always the 24-hour clock, in the zone of this browser.

const DAY_S = 86_400;
const MINUTE_S = 60;
const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");

function two(value: number): string {
  return String(value).padStart(2, "0");
}

/** "18:32", or "18:32:05" where seconds tell moments apart. */
export function clock(seconds: number, withSeconds = true): string {
  const date = new Date(seconds * 1000);
  const minutes = `${two(date.getHours())}:${two(date.getMinutes())}`;
  return withSeconds ? `${minutes}:${two(date.getSeconds())}` : minutes;
}

function day(seconds: number): string {
  const date = new Date(seconds * 1000);
  return `${String(date.getDate())} ${MONTHS[date.getMonth()] ?? ""}`;
}

/**
 * Labels of a time axis whose marks stand `step` seconds apart. The day is written under the
 * first mark and wherever a new one begins.
 */
export function timeLabels(marks: readonly number[], step: number): string[] {
  return marks.map((mark, index) => {
    if (step >= DAY_S) {
      return day(mark);
    }
    const time = clock(mark, step < MINUTE_S);
    const before = marks[index - 1];
    return before === undefined || day(before) !== day(mark) ? `${time}\n${day(mark)}` : time;
  });
}
