import { normaliseSign, type SignKeys } from "./query";

// Unqualified readings with one main sign in the Oracc Global Sign List
// (benchmark/f42beeef4037ba3b-ogsl-sl.json). The index and entry agree.
// A sign search finds all readings of that sign, including other words.
const readings = new Map([
  ["ITI", "|UD×(U.U.U)|"],
  ["BAR2", "BARA2"],
  ["U4", "UD"],
  ["DUMU", "TUR"],
  ["UDU", "LU"],
]);

/** Offer a complete alternative for a simple query. Never change a valid sign name. */
export function suggestSigns(text: string, keys: SignKeys): string | null {
  const names: string[] = [];
  let changed = false;
  for (const token of text.trim().split(/\s+/)) {
    const key = normaliseSign(token);
    if (!/^[A-Z]+\d*$/.test(key) || key === "X" || key === "N") return null;
    const known = keys.resolve(key);
    const name = known ?? readings.get(key);
    if (!name || keys.resolve(name) !== name) return null;
    if (!known) changed = true;
    names.push(name);
  }
  return changed ? names.join(" ") : null;
}
