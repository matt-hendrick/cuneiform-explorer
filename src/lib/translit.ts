// Display of the release's ASCII transliteration (C-ATF) in the conventional Unicode form: sz -> š, s, -> ṣ,
// t, -> ṭ, h -> ḫ, j -> ĝ; a value's index as a subscript (kiszib3 -> kišib₃, dux -> duₓ); determinatives
// superscript in HTML ({d}szu -> ᵈšu) and in braces in plain text. Sign names keep capitals and plain-digit indices
// (|SAL.TUG2|, USZ -> UŠ). The data stay ASCII; search folds both forms (src/lib/search/query.ts).

const SUB: Record<string, string> = { "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉", x: "ₓ" };

function letters(s: string): string {
  return s
    .replace(/sz/g, "š").replace(/SZ/g, "Š")
    .replace(/s,/g, "ṣ").replace(/S,/g, "Ṣ")
    .replace(/t,/g, "ṭ").replace(/T,/g, "Ṭ")
    .replace(/h/g, "ḫ").replace(/H/g, "Ḫ");
}

/** Keep J literal in sign names. Search reads Ĝ as G, and JIR2@G and GIR2@G are distinct index keys. */
export const signName = (name: string): string => letters(name);

/** A reading's plain-text form: letters converted, value indices subscript, determinatives in braces. */
export function reading(ascii: string): string {
  // An index follows a lower-case value: kiszib3, e2, dux. Counts such as 3(disz) and sign names in capitals keep
  // their digits.
  return letters(ascii).replace(/j/g, "ĝ").replace(/J/g, "Ĝ")
    .replace(/(?<=[a-zšṣṭḫĝ'])(\d+|x)(?![\d(a-z])/g, (d) => [...d].map((c) => SUB[c]!).join(""));
}

export interface Part {
  text: string;
  determinative: boolean;
}

/** A reading cut into its determinatives and the rest, for HTML (determinatives superscript). */
export function readingParts(ascii: string): Part[] {
  const out: Part[] = [];
  for (const m of reading(ascii).matchAll(/\{([^}]*)\}|[^{]+/g)) {
    out.push(m[1] === undefined ? { text: m[0], determinative: false } : { text: m[1], determinative: true });
  }
  return out;
}
