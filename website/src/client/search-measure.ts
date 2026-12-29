import { KIND, type Catalog } from "../lib/search/data";
import type { Request, Result } from "../lib/search/engine";
import { normaliseSign, type SignKeys } from "../lib/search/query";
import { reading, signName } from "../lib/translit";
import { h } from "./result-header";
import { selectedPeriod, wordLink } from "./search-words";
import { signLookup } from "./search-history";

// OGSL (benchmark/f42beeef4037ba3b-ogsl-sl.json) lists these counted forms as
// values of other sign names. Counts 3–8 already use their own glyph names.
const shapes = new Map([["1", "DISZ"], ["2", "MIN"], ["9", "ILIMMU"]]);

function choices(count: string, words: boolean, keys: SignKeys) {
  const current = new URLSearchParams(location.search);
  const links: HTMLElement[] = [];
  const shape = shapes.get(count);
  if (shape && keys.resolve(shape) === shape) {
    const query = shape + " SILA3";
    links.push(h("a", { href: signLookup(query, current) }, "Sign shapes · " + signName(query)));
  }
  if (words) {
    const query = count + "(disz) sila3";
    links.push(wordLink(query, "Words · " + reading(query)));
  }
  return links;
}

// Only after a valid Signs search. Photo readings precede all text records in the ranking.
export function relatedMeasure(req: Request, keys: SignKeys, results: Result[], cat: Pick<Catalog, "kind">, form: HTMLFormElement) {
  if (req.mode !== "signs" || req.texts === "editions" || !/^\s*[1-9]\(/.test(req.text)) return null;
  const match = /^([1-9])\(DISZ\)\s+SILA3$/.exec(normaliseSign(req.text));
  if (!match || (results[0] && cat.kind[results[0].row] === KIND.drafted)) return null;
  const period = selectedPeriod(form, req);
  if (period?.hasAttribute("data-record-only")) return null;
  const words = !period?.hasAttribute("data-sign-only") && !!form.querySelector('input[name="mode"][value="words"]');
  const links = choices(match[1]!, words, keys);
  if (!links.length) return null;
  return h("li", { className: "my-2" }, "No photo readings matched these sign names. ",
    "A sign shape can have other readings. Check the whole number on the photo.",
    h("div", { className: "flex flex-wrap gap-x-5" }, ...links));
}
