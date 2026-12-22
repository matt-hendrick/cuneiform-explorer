// A second posting family: some periods' edited lines under a second spelling of sign names (the one their photo
// readings use), at the same lines and positions as their first-spelling postings, in the shard layout of
// signgrams/ (shards.ts). A release lists it with its record, signgrams-alt/info.json, and the lines that read the
// same under both spellings, signgrams-alt/same-lines.json; releases without it are read and searched as before.

export const ALT_FAMILY = "signgrams-alt";
export const ALT_INFO = `${ALT_FAMILY}/info.json`;
export const ALT_SAME = `${ALT_FAMILY}/same-lines.json`;

/** signgrams-alt/info.json. */
export interface AltInfo {
  shards_format: string;
  periods: string[];
  lines: Record<string, { differing: number; indexed: number; first_spelling_only: number; unaligned_texts: number }>;
  grams: Record<string, number>;
  postings: Record<string, number>;
  bytes: Record<string, number>;
}

/** signgrams-alt/same-lines.json: per text of the family (tid), the lines that read the same under both spellings,
 * as aligned by the release, sorted. Search reads a text's second spelling as its family lines plus these. */
export type SameLines = Record<string, number[]>;

const STATS = ["differing", "indexed", "first_spelling_only", "unaligned_texts"];
const counts = (v: unknown, keys?: string[]) => typeof v === "object" && v !== null &&
  Object.values(v).every((c) => Number.isInteger(c) && (c as number) >= 0) && (!keys || keys.every((k) => k in v) && Object.keys(v).length === keys.length);

/** What is wrong with X as signgrams-alt/info.json, naming the field; undefined when nothing is. */
export function altInfoProblem(x: unknown): string | undefined {
  if (typeof x !== "object" || x === null) return "not an object";
  const a = x as Record<string, unknown>;
  const periods = a.periods;
  if (!Array.isArray(periods) || !periods.length || new Set(periods).size !== periods.length ||
      !periods.every((p) => typeof p === "string")) return "periods: not a non-empty list of distinct period codes";
  if (typeof a.shards_format !== "string") return "shards_format: not a string";
  const lines = a.lines as Record<string, unknown> | null;
  if (typeof lines !== "object" || lines === null || Object.keys(lines).length !== periods.length) return "lines: not one entry per period";
  const bad = periods.find((p: string) => !counts(lines[p], STATS));
  if (bad !== undefined) return `lines.${bad}: not the counts ${STATS.join(", ")}`;
  const field = (["grams", "postings", "bytes"] as const).find((k) => !counts(a[k]));
  return field && `${field}: not non-negative integer counts`;
}

/** What is wrong with X as signgrams-alt/same-lines.json; undefined when nothing is. */
export function sameLinesProblem(x: unknown): string | undefined {
  if (typeof x !== "object" || x === null || Array.isArray(x)) return "not an object";
  for (const [tid, ls] of Object.entries(x)) {
    if (!/^(0|[1-9]\d*)$/.test(tid)) return `${tid}: not a text number`;
    if (!Array.isArray(ls) || !ls.length || !ls.every((l, i) => Number.isInteger(l) && (l as number) >= 0 && (i === 0 || (l as number) > (ls[i - 1] as number)))) {
      return `${tid}: not a non-empty, increasing list of line numbers`;
    }
  }
  return undefined;
}
