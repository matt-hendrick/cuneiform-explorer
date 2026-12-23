// How the site shows a sign's calibrated confidence (its P(right), lines.parquet sign_p): four classes, each with a
// colour (the --conf-* variables in global.css) and the words of the legend. Display decisions live here only.

export const DOUBT_KEY = "A question mark can indicate low sign confidence or an unavailable word reading.";

export interface ConfidenceClass {
  key: "c4" | "c3" | "c2" | "c1";
  /** Lowest P(right) of the class. */
  min: number;
  label: string;
  plain: string;
}

export const CONFIDENCE_CLASSES: readonly ConfidenceClass[] = [
  { key: "c4", min: 0.95, label: "95% or more", plain: "fewer than 1 in 20 wrong" },
  { key: "c3", min: 0.9, label: "90–95%", plain: "1 in 20 to 1 in 10 wrong" },
  { key: "c2", min: 0.8, label: "80–90%", plain: "1 in 10 to 1 in 5 wrong" },
  { key: "c1", min: 0, label: "under 80%", plain: "more than 1 in 5 wrong" },
];

export function confidenceClass(p: number): ConfidenceClass {
  if (!(p >= 0 && p <= 1)) throw new Error(`confidence ${p} is outside [0, 1]`);
  return CONFIDENCE_CLASSES.find((c) => p >= c.min)!;
}

/** How many of P fall in each class, in CONFIDENCE_CLASSES order. */
export function classCounts(ps: readonly number[]): number[] {
  const counts = CONFIDENCE_CLASSES.map(() => 0);
  for (const p of ps) counts[CONFIDENCE_CLASSES.indexOf(confidenceClass(p))]! += 1;
  return counts;
}
