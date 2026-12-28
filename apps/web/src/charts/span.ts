// How tall a chart is in the units of its values.

/** Room above and below the line, as a share of the span. */
const AIR = 0.12;

/**
 * The range of the value axis. A steady value scatters by a fraction of a percent; stretched
 * over the whole chart it would look like a storm, so the axis never shows less than `least`.
 */
export function valueRange(
  low: number | null | undefined,
  high: number | null | undefined,
  least: number,
  bounds: readonly [number, number] = [0, Number.POSITIVE_INFINITY],
): [number, number] {
  if (typeof low !== "number" || typeof high !== "number") {
    return [0, least];
  }
  const span = Math.max((high - low) * (1 + 2 * AIR), least);
  const middle = (low + high) / 2;
  const bottom = middle - span / 2;
  // A value that cannot leave its bounds has no axis beyond them: most cannot be negative, a
  // share ends at 100 %.
  const [floor, ceiling] = bounds;
  const start = low >= floor && bottom < floor ? floor : bottom;
  return [start, high <= ceiling ? Math.min(start + span, ceiling) : start + span];
}
