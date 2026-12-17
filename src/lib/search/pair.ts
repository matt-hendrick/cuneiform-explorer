import { comparisonPath, passagePath, type PassageIdentity } from "../passage-link";

// The search URL carries a comparison in one parameter: "choose" while the
// first occurrence is open, then that occurrence's key (src/lib/occurrence.ts).
// The key names the tablet, line, signs, source digest and release, so Back,
// reload and a shared link restore the exact first choice.
export const PAIR = "compare";
export const CHOOSE = "choose";
// start-end . line signature . line . tablet . source digest . release
const KEY = /^[1-9]\d*-[1-9]\d*\.[0-9a-z]+\.(0|[1-9]\d*)\.(.+)\.([0-9a-f]{64})\.(.+)$/s;

export interface Choice extends PassageIdentity {
  key: string;
  tablet: string;
  line: number;
}

export type Pair =
  | { state: "off" }
  | { state: "choosing" }
  | { state: "chosen"; first: Choice }
  | { state: "invalid"; problem: string };

export function readPair(params: URLSearchParams): Pair {
  const values = params.getAll(PAIR);
  if (!values.length) return { state: "off" };
  if (values.length > 1) return { state: "invalid", problem: "This link names more than one first occurrence." };
  const key = values[0]!;
  if (key === CHOOSE) return { state: "choosing" };
  const first = parseChoice(key);
  return first ? { state: "chosen", first } : { state: "invalid", problem: "This link's first occurrence is malformed." };
}

export function parseChoice(key: string): Choice | undefined {
  const parts = KEY.exec(key);
  return parts ? { key, line: Number(parts[1]), tablet: parts[2]!, source: parts[3]!, release: parts[4]! } : undefined;
}

/** The search query with the comparison off (null), choosing (CHOOSE) or holding a first occurrence's key. */
export function writePair(params: URLSearchParams, value: string | null): URLSearchParams {
  const out = new URLSearchParams(params);
  out.delete(PAIR);
  if (value !== null) out.set(PAIR, value);
  return out;
}

/** Copy the comparison parameter exactly as the current URL has it, even when it is invalid. */
export function keepPair(from: URLSearchParams, to: URLSearchParams): URLSearchParams {
  for (const value of from.getAll(PAIR)) to.append(PAIR, value);
  return to;
}

/**
 * Back or Forward to an entry made during this comparison shows the latest choice, not the one that
 * entry was made with: choosing A only rewrites the current entry. Entries from before the comparison
 * started (no parameter) stay as they are. Returns the query to put in place, or undefined to keep it.
 */
export function carryPair(restored: URLSearchParams, latest: string[]): URLSearchParams | undefined {
  const values = restored.getAll(PAIR);
  if (!values.length || values.join("\n") === latest.join("\n")) return undefined;
  const out = new URLSearchParams(restored);
  out.delete(PAIR);
  for (const value of latest) out.append(PAIR, value);
  return out;
}

/** A first choice from another release or other source data, before any tablet is fetched. */
export function staleChoice(first: Choice, identity: PassageIdentity): string | undefined {
  if (first.release !== identity.release) return `A cites release ${first.release}. This site serves ${identity.release}.`;
  if (first.source !== identity.source) return "A cites source data that differ from this release.";
  return undefined;
}

export function choicePassage(first: Choice): URLSearchParams {
  return new URL(passagePath(first, first.tablet, first.line, first.line, first.key), "https://x.invalid").searchParams;
}

export function pairPath(first: Choice, second: Choice): string {
  return comparisonPath(choicePassage(first), choicePassage(second));
}

/** Only a matched line of a photo reading with a photo can be compared. */
export function pairEligibility(drafted: boolean, photo: boolean): "eligible" | "no-photo" | "ineligible" {
  if (!drafted) return "ineligible";
  return photo ? "eligible" : "no-photo";
}
