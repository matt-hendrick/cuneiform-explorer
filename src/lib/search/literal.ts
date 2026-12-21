import { signName } from "../translit";
import { parseSignQuery, SignKeys } from "./query";

// The selected signs must survive the search syntax, including commas and wildcards.
export function literalSequence(signs: string[], keys = new SignKeys(signs)) {
  const text = signs.map(signName).join(" ");
  const parsed = parseSignQuery(text, keys);
  if (!parsed.ok || parsed.value.length !== 1) return null;
  const { terms } = parsed.value[0]!;
  if (terms.length !== signs.length || terms.some((t, i) => t.kind !== "sign" || t.name !== signs[i])) return null;
  return text;
}
