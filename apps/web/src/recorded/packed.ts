// How the frames of a recording are kept small. Two states half a second apart differ in a few
// dozen numbers, so only the first is kept whole and every later one as what has changed since,
// each value beside the number of its path.

/** What was sent, and when. */
export interface Timed<T> {
  atMs: number;
  data: T;
}

type Path = string[];

export interface Packed {
  /** Every path that ever changed: ["boiler", "pressure_pa"]. */
  paths: Path[];
  first: Timed<unknown> | null;
  /** Milliseconds since the frame before, then pairs: the number of a path, the new value. */
  next: unknown[][];
}

/** Enough for every digit the console shows, and a third of the size of a full double. */
const SIGNIFICANT_DIGITS = 5;

function rounded(value: unknown): unknown {
  return typeof value === "number" && !Number.isInteger(value)
    ? Number(value.toPrecision(SIGNIFICANT_DIGITS))
    : value;
}

function roundedDeep<T>(value: T): T {
  return JSON.parse(JSON.stringify(value), (_, item: unknown) => rounded(item)) as T;
}

type Tree = Record<string, unknown>;

/** The keys of two values of the same shape, or null: then one simply replaces the other. */
function sharedKeys(before: unknown, after: unknown): string[] | null {
  if (typeof before !== "object" || typeof after !== "object" || !before || !after) {
    return null;
  }
  const keys = Object.keys(before);
  const alike =
    Array.isArray(before) === Array.isArray(after) &&
    keys.length === Object.keys(after).length &&
    keys.every((key) => key in after);
  return alike ? keys : null;
}

function changes(before: unknown, after: unknown, path: Path, found: [Path, unknown][]): void {
  if (Object.is(before, after)) {
    return;
  }
  const keys = sharedKeys(before, after);
  if (keys === null) {
    found.push([path, after]);
    return;
  }
  for (const key of keys) {
    changes((before as Tree)[key], (after as Tree)[key], [...path, key], found);
  }
}

export function pack(frames: readonly Timed<unknown>[]): Packed {
  const numbers = new Map<string, number>();
  const paths: Path[] = [];
  const numberOf = (path: Path): number => {
    const name = JSON.stringify(path);
    const known = numbers.get(name) ?? paths.push(path) - 1;
    numbers.set(name, known);
    return known;
  };
  const kept = frames.map(({ atMs, data }) => ({ atMs, data: roundedDeep(data) }));
  const next = kept.slice(1).map((frame, index) => {
    // `index` counts from the second frame, so it is the place of the one before.
    const before = kept[index] as Timed<unknown>;
    const found: [Path, unknown][] = [];
    changes(before.data, frame.data, [], found);
    return [frame.atMs - before.atMs, ...found.flatMap(([path, value]) => [numberOf(path), value])];
  });
  return { paths, first: kept[0] ?? null, next };
}

function put(tree: unknown, path: Path, value: unknown): unknown {
  const last = path.at(-1);
  if (last === undefined) {
    return value;
  }
  const parent = path.slice(0, -1).reduce<unknown>((node, key) => (node as Tree)[key], tree);
  (parent as Tree)[last] = value;
  return tree;
}

/** Every frame whole again. */
export function unpack<T>({ paths, first, next }: Packed): Timed<T>[] {
  if (first === null) {
    return [];
  }
  const frames = [first as Timed<T>];
  let { atMs, data } = first;
  for (const [sinceMs, ...pairs] of next) {
    atMs += sinceMs as number;
    data = structuredClone(data);
    for (let index = 0; index < pairs.length; index += 2) {
      data = put(data, paths[pairs[index] as number] as Path, pairs[index + 1]);
    }
    frames.push({ atMs, data: data as T });
  }
  return frames;
}
