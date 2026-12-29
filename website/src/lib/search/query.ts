// Parsing what a visitor types into search queries.
//
// Sign queries: sign names separated by spaces, `*` for any one sign, sequences separated by commas
// ("MU USZ SA, SZE GUR"). Names are normalised the way Assyriologists type them: case does not matter, š = sz,
// ṣ = s, ṭ = t, ḫ = h, ĝ = g, subscript digits are digits, and x between sign names inside |...| is ×.
// A name resolves through a SignKeys table: today the release's sign names map to themselves; when a release ships a
// sign list (readings to signs, e.g. udu -> LU), it drops in as more keys and readings resolve too (README).

export type Term = { kind: "sign"; name: string } | { kind: "any" };

export interface Sequence {
  terms: Term[];
}

export interface QueryError { ok: false; error: string; unknownSign?: true }
export type Parsed<T> = { ok: true; value: T } | QueryError;

const LETTERS: Record<string, string> = {
  š: "sz", Š: "SZ", ṣ: "s,", Ṣ: "S,", ṭ: "t,", Ṭ: "T,", ḫ: "h", Ḫ: "H", ĝ: "g", Ĝ: "G", ŋ: "g", Ŋ: "G", ₓ: "x",
  "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
};

/** Folds Assyriological letters and subscripts to the release's ASCII spelling (š -> sz, ₂ -> 2, ᵈ -> {d}). */
export function foldLetters(s: string): string {
  return s
    .normalize("NFC")
    .replace(/ᵈ/g, "{d}")
    .replace(/[šŠṣṢṭṬḫḪĝĜŋŊₓ₀-₉]/g, (c) => LETTERS[c] ?? c);
}

/** A sign name typed by a visitor, in the release's spelling: upper case, × inside compounds. */
export function normaliseSign(raw: string): string {
  let s = foldLetters(raw.trim()).toUpperCase();
  if (s.startsWith("|") && s.endsWith("|")) s = s.replace(/(?<=[A-Z0-9)])X(?=[A-Z0-9(|])/g, "×");
  return s;
}

/** Maps what a visitor types (after normaliseSign) to sign names. */
export class SignKeys {
  private readonly keys: Map<string, string>;

  /** NAMES: the release's sign names; EXTRA: further keys (a sign list's readings) to sign names. */
  constructor(names: Iterable<string>, extra: Iterable<[string, string]> = []) {
    this.keys = new Map([...names].map((n) => [n, n]));
    for (const [k, v] of extra) this.keys.set(normaliseSign(k), v);
  }

  resolve(raw: string): string | null {
    const key = normaliseSign(raw);
    return this.keys.get(key) ?? this.keys.get(key.replace(/X/g, "×")) ?? null;
  }
}

/** Parses a sign query. Every sequence needs two known signs in a row: the index holds pairs and triples of signs. */
export function parseSignQuery(text: string, keys: SignKeys): Parsed<Sequence[]> {
  const parts = text.split(",").map((p) => p.trim());
  if (parts.every((p) => p === "")) return { ok: false, error: "Type sign names, e.g. MU USZ SA." };
  const sequences: Sequence[] = [];
  for (const part of parts) {
    if (part === "") return { ok: false, error: "A comma needs a sequence on each side." };
    const terms: Term[] = [];
    for (const tok of part.split(/\s+/)) {
      if (tok === "*") {
        terms.push({ kind: "any" });
        continue;
      }
      const name = keys.resolve(tok);
      if (name === null) return { ok: false, unknownSign: true, error: `No sign is named ${normaliseSign(tok)} in this release.` };
      terms.push({ kind: "sign", name });
    }
    if (!runs(terms).some((r) => r.names.length >= 2)) {
      return { ok: false, error: `"${part}" needs two sign names in a row: the index holds pairs and triples of signs.` };
    }
    sequences.push({ terms });
  }
  return { ok: true, value: sequences };
}

// A digit suffix such as the 3 in SILA3 identifies a sign. Bare sign names can have nonnumeric readings.
export function mentionsCount(sequences: Sequence[]) {
  return sequences.some((s) => s.terms.some((t) => t.kind === "sign" && /^(?:\d|N\()/.test(t.name)));
}

export interface Run {
  /** Offset of the run's first sign in its sequence. */
  offset: number;
  names: string[];
}

/** The maximal runs of named signs of a sequence's terms. */
export function runs(terms: readonly Term[]): Run[] {
  const out: Run[] = [];
  terms.forEach((t, i) => {
    if (t.kind !== "sign") return;
    const last = out.at(-1);
    if (last && last.offset + last.names.length === i) last.names.push(t.name);
    else out.push({ offset: i, names: [t.name] });
  });
  return out;
}

/** A word reading typed by a visitor, in the words table's spelling (lower case, š -> sz, ₂ -> 2). */
export const normaliseReading = (raw: string): string =>
  foldLetters(raw.trim()).toLowerCase().replace(/[\u2010\u2011]/g, "-").replace(/ᵏⁱ/g, "{ki}");

/** Parses a words query: readings separated by spaces, matched as consecutive words of a line. */
export function parseWordQuery(text: string): Parsed<string[]> {
  const words = text.split(/\s+/).map(normaliseReading).filter(Boolean);
  return words.length ? { ok: true, value: words } : { ok: false, error: "Type a word, e.g. sila3 or udu niga." };
}

/** A complete CDLI number is an identifier. Keep all six digits, including leading zeros. */
export function cdliNumber(raw: string): string | undefined {
  const match = /^p[\s._-]*(\d{6})$/i.exec(raw.trim());
  return match ? "P" + match[1]! : undefined;
}

/** An id as compared: lower case, without spaces, dots, commas or hyphens, and without a number's leading zeros
 * ("BM.130101" = "bm 130101", "CBS 08242" = "CBS 8242"). */
export const normaliseId = (raw: string): string =>
  raw.toLowerCase().replace(/\d+/g, (n) => n.replace(/^0+(?=\d)/, "")).replace(/[\s.,\-_]+/g, "");
