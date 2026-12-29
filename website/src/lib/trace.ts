// Line traces on the photo. A text line can run over two rows of the clay (a line carried over, e.g. "9 {uruda}si-im
// | e2-ba-an"): its sign positions jump back left and down. The trace is cut there, so it draws one polyline per row
// instead of a "Z".

const median = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
};

export interface TraceScale {
  /** Typical distance between neighbouring signs on a row, in photo pixels. */
  signWidth: number;
  /** Typical distance between rows, in photo pixels. */
  lineHeight: number;
}

/**
 * The tablet's sign width (median rightward step between neighbouring signs) and line height (median downward step
 * between the mean heights of successive lines). Null when the tablet has no two neighbouring signs: no trace to cut.
 * With a single line, the line height is taken as the sign width (signs are about as tall as they are wide).
 */
export function traceScale(lines: readonly { xs: readonly number[]; ys: readonly number[] }[]): TraceScale | null {
  const steps = lines.flatMap((l) => l.xs.slice(1).map((x, i) => x - l.xs[i]!)).filter((d) => d > 0);
  if (steps.length === 0) return null;
  const signWidth = median(steps);
  const means = lines.filter((l) => l.ys.length > 0).map((l) => l.ys.reduce((a, b) => a + b, 0) / l.ys.length);
  const drops = means.slice(1).map((y, i) => y - means[i]!).filter((d) => d > 0);
  return { signWidth, lineHeight: drops.length > 0 ? median(drops) : signWidth };
}

/**
 * The runs of sign indices to draw as separate polylines: a new run starts where the next sign lies more than a
 * half a sign's width to the left of the previous one and more than half a line's height below it (a row carried
 * over starts back at the left, though not always a full sign back).
 */
export function traceRuns(xs: readonly number[], ys: readonly number[], scale: TraceScale | null): number[][] {
  const runs: number[][] = [];
  xs.forEach((x, i) => {
    const wraps = i > 0 && scale !== null && xs[i - 1]! - x > scale.signWidth / 2 && ys[i]! - ys[i - 1]! > scale.lineHeight / 2;
    if (i === 0 || wraps) runs.push([i]);
    else runs.at(-1)!.push(i);
  });
  return runs;
}
