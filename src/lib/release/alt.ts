// A second posting family: some periods' edited lines under a second spelling of sign names (the one their photo
// readings use), at the same lines and positions as their first-spelling postings, in the shard layout of
// signgrams/ (shards.ts). A release lists it with its record, signgrams-alt/info.json; releases without it are
// read and searched as before.

export const ALT_FAMILY = "signgrams-alt";
export const ALT_INFO = `${ALT_FAMILY}/info.json`;

/** signgrams-alt/info.json. */
export interface AltInfo {
  shards_format: string;
  periods: string[];
  lines: Record<string, { differing: number; indexed: number; first_spelling_only: number; unaligned_texts: number }>;
  grams: Record<string, number>;
  postings: Record<string, number>;
  bytes: Record<string, number>;
}

const STATS = ["differing", "indexed", "first_spelling_only", "unaligned_texts"];
const counts = (v: unknown, keys?: string[]) => typeof v === "object" && v !== null &&
  Object.values(v).every((c) => Number.isInteger(c) && (c as number) >= 0) && (!keys || keys.every((k) => k in v) && Object.keys(v).length === keys.length);

export function isAltInfo(x: unknown): x is AltInfo {
  if (typeof x !== "object" || x === null) return false;
  const a = x as Record<string, unknown>;
  const periods = a.periods;
  if (!Array.isArray(periods) || !periods.length || new Set(periods).size !== periods.length ||
      !periods.every((p) => typeof p === "string")) return false;
  const lines = a.lines as Record<string, unknown> | null;
  return typeof a.shards_format === "string" && typeof lines === "object" && lines !== null &&
    Object.keys(lines).length === periods.length && periods.every((p: string) => counts(lines[p], STATS)) && counts(a.grams) && counts(a.postings) && counts(a.bytes);
}
