// Sign names for one edited reading line, for a search run in the browser. The reading stays on the device.
// A sign the reading does not name unambiguously makes the line unavailable; nothing is guessed.
import { normaliseSign } from "./search/query";

export interface Grapheme {
  /** The reading as written, without ? and # marks. */
  value: string;
  /** Any part of the sign lies inside [ ]: a proposed restoration, not a visible sign. */
  restored: boolean;
}

/** The graphemes of a reading that passes readingProblem: words split at spaces, hyphens and determinative braces;
 * |compounds| kept whole; a numeral's unit kept with its count, as in 3(disz). */
export function graphemes(text: string): Grapheme[] {
  const out: Grapheme[] = [];
  let value = "", restored = false, inBreak = false, compound = false;
  const end = () => {
    if (value) out.push({ value, restored });
    value = "";
    restored = false;
  };
  for (const c of text) {
    if (c === "[" || c === "]") {
      inBreak = c === "[";
      continue;
    }
    if (c === "|") {
      if (compound) { value += c; compound = false; end(); continue; }
      end();
      compound = true;
    } else if (!compound && " -{}.+".includes(c)) {
      end();
      continue;
    } else if (c === "?" || c === "#") continue;
    value += c;
    if (inBreak) restored = true;
  }
  end();
  return out;
}

export interface SignList {
  /** A written value to the sign the photo readings spell it with; null when it can name more than one sign. */
  values: ReadonlyMap<string, string | null>;
  /** The sign names that occur in the release's index. */
  names: ReadonlySet<string>;
}

export type LineSigns = { ok: true; signs: string[] } | { ok: false; reason: string };

const NUMERAL = /^(?:\d+(?:\/\d+)?|n)\(/;

/** The sign a written value names, or why it is not unambiguous. LOCAL: the values of this tablet's own reading, with
 * the one sign each stands for in the original photo reading. */
function signOf(value: string, list: SignList, local: ReadonlyMap<string, string>): string | { reason: string } {
  if (value === "x" || value === "X") return "x";
  const own = local.get(value);
  if (own) return own;
  const lower = value.toLowerCase();
  // A numeral in capitals is still a numeral: 3(DISZ) is spelled as 3(disz) is.
  if (!NUMERAL.test(lower) && /[A-Z|]/.test(value)) return namedSign(value, list);
  const sign = list.values.get(lower);
  if (sign === undefined) return { reason: `${value} is not in the release's sign list.` };
  if (sign === null) return { reason: `${value} can stand for more than one sign. Write the sign name in capitals.` };
  return sign;
}

/** A sign written by name: |A.B|, a qualified value such as kux(DU) (the sign in parentheses), or capitals. */
function namedSign(value: string, list: SignList): string | { reason: string } {
  const qualifier = /^[^()|]+\((.*[A-Z].*)\)$/.exec(value)?.[1];
  const name = normaliseSign(qualifier ?? value);
  if (!list.names.has(name)) return { reason: `${value} is not a sign name in this release.` };
  if (qualifier || value.startsWith("|")) return name;
  // Capitals can write a logogram's value (GIN for gin, a value of DU) as well as a sign's name.
  const read = list.values.get(value.toLowerCase());
  return read === undefined || read === name ? name : { reason: `${value} can stand for more than one sign.` };
}

/** Sign names for one reading line. A restored sign becomes x, like an unread sign in a photo reading. */
export function lineSigns(text: string, list: SignList, local: ReadonlyMap<string, string> = new Map()): LineSigns {
  const signs: string[] = [];
  for (const { value, restored } of graphemes(text)) {
    if (restored) {
      signs.push("x");
      continue;
    }
    const sign = signOf(value, list, local);
    if (typeof sign !== "string") return { ok: false, reason: sign.reason };
    signs.push(sign);
  }
  return { ok: true, signs };
}

/** The values of the original reading that stand for one sign each in the photo reading. A line whose graphemes do
 * not line up one to one with its signs teaches nothing, and a value seen with two signs is dropped. */
export function localValues(pairs: Iterable<[text: string, signs: readonly string[]]>): Map<string, string> {
  const seen = new Map<string, string | null>();
  for (const [text, signs] of pairs) {
    const parts = graphemes(text);
    if (parts.length !== signs.length) continue;
    parts.forEach(({ value, restored }, i) => {
      const sign = signs[i]!;
      if (restored || value === "x" || sign === "x") return;
      const known = seen.get(value);
      if (known === undefined) seen.set(value, sign);
      else if (known !== sign) seen.set(value, null);
    });
  }
  return new Map([...seen].filter((e): e is [string, string] => e[1] !== null));
}

interface PhotoLine { surface: string; column: string; label: string; signs: string[] }

/** The photo reading's line for each line of its edition, matched by face, column and label (the edition orders
 * faces its own way); null unless every line matches exactly one. */
export function editionLines(readings: readonly { section: string; label: string }[], lines: readonly PhotoLine[]) {
  const key = (section: string, label: string) => section + "\n" + label;
  const byKey = new Map<string, PhotoLine | null>();
  for (const line of lines) {
    const face = line.surface.replace(/^envelope /, "envelope, ");
    const k = key(line.column === "0" ? face : `${face}, column ${line.column}`, line.label);
    byKey.set(k, byKey.has(k) ? null : line);
  }
  if (byKey.size !== readings.length) return null;
  const out = readings.map((r) => byKey.get(key(r.section, r.label)));
  return out.every((l) => l) ? out as PhotoLine[] : null;
}

/** The written values a scholar can use, as photo readings spell their signs. Start from the release's sign list
 * (READINGS), leaving open a numeral (written 2(disz), read as MIN or 2(DISZ)) and a value that is also the name of
 * another sign (hi, listed under DIN, beside the sign HI). Then take the signs the photo readings' own editions write
 * each value for (PAIRS, an edition line and its photo line): a value they write for one sign at least 99% of the time
 * names it; any other value they use is left open. */
export function signValues(readings: Iterable<{ reading: string; sign: string }>, names: ReadonlySet<string>,
  pairs: Iterable<[text: string, signs: readonly string[]]>): Map<string, string | null> {
  const values = new Map<string, string | null>();
  for (const { reading, sign } of readings) {
    const same = reading.toUpperCase();
    const named = NUMERAL.test(reading) || (sign !== same && names.has(same)) ? null : sign;
    // A reading the list gives two signs is left open.
    values.set(reading, values.has(reading) && values.get(reading) !== named ? null : named);
  }
  const usage = new Map<string, Map<string, number>>();
  for (const [text, signs] of pairs) {
    const parts = graphemes(text);
    if (parts.length !== signs.length) continue;
    parts.forEach(({ value, restored }, i) => {
      const sign = signs[i]!;
      if (restored || value === "x" || sign === "x" || /[A-Z|]/.test(value)) return;
      const counts = usage.get(value) ?? new Map<string, number>();
      counts.set(sign, (counts.get(sign) ?? 0) + 1);
      usage.set(value, counts);
    });
  }
  // Even one use decides: a photo reading's edition writes each value for the sign the reading itself names.
  for (const [value, counts] of usage) {
    const total = [...counts.values()].reduce((a, b) => a + b, 0);
    const [sign, n] = [...counts].sort((a, b) => b[1] - a[1])[0]!;
    values.set(value, n >= 0.99 * total ? sign : null);
  }
  return values;
}

export type SearchLines =
  | { ok: true; lines: string[][]; revised: number[] }
  | { ok: false; line: number; reason: string };

/** The lines to search: the photo reading's own signs for an unchanged line, the revised reading's signs for an edited
 * one (EDITS by edition row). LOCAL values come from the unchanged original, never from the scholar's edits. Every
 * revised line must name its signs unambiguously, or nothing is searched. */
export function searchLines(readings: readonly { row: number; original: string }[], photo: readonly { signs: readonly string[] }[],
  edits: ReadonlyMap<number, string>, list: SignList): SearchLines {
  const local = localValues(readings.map((r, i) => [r.original, photo[i]!.signs]));
  const lines: string[][] = [];
  const revised: number[] = [];
  for (const [i, r] of readings.entries()) {
    const text = edits.get(r.row);
    if (text === undefined || text === r.original) {
      lines.push(photo[i]!.signs.slice());
      continue;
    }
    const parsed = lineSigns(text, list, local);
    if (!parsed.ok) return { ok: false, line: i, reason: parsed.reason };
    lines.push(parsed.signs);
    revised.push(i);
  }
  return { ok: true, lines, revised };
}

/** Whether a shared phrase (sign names joined by spaces) exists only in the revision: no line of the photo reading
 * contains it. Only the phrase shown is checked; other shared sequences behind a match's count are not. */
export function onlyInRevision(phrase: string, original: readonly (readonly string[])[]) {
  const signs = phrase.split(" ");
  return !original.some((line) => line.some((_, i) => signs.every((s, j) => line[i + j] === s)));
}
