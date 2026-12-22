// A second posting family: some periods' edited lines under a second spelling of sign names (the one their photo
// readings use), at the same lines and positions as their first-spelling postings, in the shard layout of
// signgrams/ (shards.ts). A release lists it with its record, signgrams-alt/info.json, and the lines that read the
// same under both spellings, signgrams-alt/same-lines.json; releases without it are read and searched as before.

import contract from "../../../contracts/signgrams-alt.schema.json";
import { validator } from "./validate";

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

const records = contract.files;
const infoShape = validator(records[ALT_INFO]);
const sameShape = validator(records[ALT_SAME]);

/** What is wrong with X as signgrams-alt/info.json (contracts/signgrams-alt.schema.json, and one line count per
 * period), naming the field; undefined when nothing is. */
export function altInfoProblem(x: unknown): string | undefined {
  if (!infoShape.check(x)) return infoShape.message();
  const { periods, lines } = x as AltInfo;
  const keys = Object.keys(lines);
  if (keys.length !== periods.length || !periods.every((p) => keys.includes(p))) return "lines: not one entry per period";
  return undefined;
}

/** What is wrong with X as signgrams-alt/same-lines.json (the contract, and each text's lines increasing); undefined
 * when nothing is. */
export function sameLinesProblem(x: unknown): string | undefined {
  if (!sameShape.check(x)) return sameShape.message();
  const bad = Object.entries(x as SameLines).find(([, ls]) => ls.some((l, i) => i > 0 && l < ls[i - 1]!));
  return bad && `${bad[0]}: lines not increasing`;
}
