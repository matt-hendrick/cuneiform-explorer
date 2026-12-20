import { counted } from "../lib/format";
import { lineReference } from "../lib/passage-link";
import { KIND } from "../lib/search/data";
import { hitLines, resultNames, search } from "../lib/search/engine";
import { parseSignQuery, SignKeys } from "../lib/search/query";
import { element, link } from "./photo-controls";
import { getJson, querySource } from "./search-source";
import { shared } from "./search-chunks";

const keys = shared(async () => new SignKeys(await getJson<string[]>("/data/search/signs.json")));

function checkLiteral(text: string, names: SignKeys, signs: string[]) {
  // A literal unknown or separator must never turn into a wildcard or multiple sequences.
  const parsed = parseSignQuery(text, names);
  if (!parsed.ok || parsed.value.length !== 1 || parsed.value[0]!.terms.length !== signs.length ||
    parsed.value[0]!.terms.some((t, i) => t.kind !== "sign" || t.name !== signs[i])) {
    throw new Error("This sequence cannot be searched exactly in the sign index.");
  }
}

export async function findRecords(signs: string[], manifest: string, signal: AbortSignal) {
  const source = querySource(signal, manifest);
  const text = signs.join(" ");
  const names = await keys();
  checkLiteral(text, names, signs);
  const out = await search({ text, mode: "signs", scope: "line", texts: "editions", edited: "any",
    facets: {}, facts: {}, floor: 0 }, names, source);
  if (!out.ok) throw new Error(out.error);
  const content = document.createDocumentFragment();
  const total = out.results.reduce((n, r) => n + r.hits.length, 0);
  if (!total) return { message: "No indexed match. Try fewer signs or check other numeral spellings.", content };
  for (const note of out.notes) content.append(element("p", note));
  const shown = out.results.slice(0, 5).map(r => ({ ...r, hits: r.hits.slice(0, 3) }));
  const cat = await source.catalog();
  const [refs, lines] = await Promise.all([resultNames(shown, source), hitLines(shown, cat, source)]);
  const list = element("ul", "", "my-2 divide-y divide-rule border-y border-rule");
  for (const r of shown) {
    const ref = refs.get(r.tid)!;
    if (!ref.url || cat.kind[r.row] === KIND.drafted) throw new Error("Missing edition source.");
    const item = element("li", "", "grid grid-cols-2 items-baseline gap-x-3 py-2");
    const sourceName = cat.kind[r.row] === KIND.cdli ? "CDLI" : "eBL";
    const record = link(`${sourceName} ${ref.id}`, ref.url);
    const sourceLabel = element("div");
    sourceLabel.append(record, " · ", cat.facets.period[cat.period[r.row]!] ?? "Period unknown");
    const places = r.hits.map(h => {
      const e = lines.edited.get(`${r.tid}:${h.line}`);
      if (!e) throw new Error("Missing edition line.");
      return { line: lineReference({ surface: e[0], column: e[1], label: e[2] }), slot: h.start + 1 };
    });
    const where = element("details", "", "text-muted");
    const labels = [...new Set(places.map(p => p.line))];
    const more = labels.length > 1 ? ` + ${labels.length - 1} more` : "";
    where.append(element("summary", labels[0]! + more, "cursor-pointer"));
    for (const place of places) where.append(element("p", `${place.line}, index slot ${place.slot}`));
    item.append(sourceLabel, where);
    list.append(item);
  }
  const all = new URLSearchParams({ mode: "signs", q: text, texts: "editions" });
  const preview = shown.reduce((n, r) => n + r.hits.length, 0);
  content.append(list, link("All results and downloads", `/search/?${all}`), " · ", link("Link to search", location.href));
  const extra = preview < total ? ` Showing ${preview}.` : "";
  return { message: `${counted(total, "match", "matches")} in ${counted(out.results.length, "text record")}.${extra}`, content };
}
