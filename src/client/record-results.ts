import { projectAt, projectName } from "../lib/release/edition";
import { counted } from "../lib/format";
import { lineReference } from "../lib/passage-link";
import { KIND, type Names, type Kind, SECOND_HIT } from "../lib/search/data";
import { hitLines, resultNames, search } from "../lib/search/engine";
import { literalSequence } from "../lib/search/literal";
import { SignKeys } from "../lib/search/query";
import { element, link } from "./photo-controls";
import { getJson, querySource } from "./search-source";
import { shared } from "./search-chunks";

function sourceLink(ref: Names, kind: Kind, line: number) {
  const project = projectAt(ref.oracc, line);
  const sourceName = project ? projectName(project.project) : kind === KIND.cdli ? "CDLI" : "eBL";
  return link(`${sourceName} ${ref.id}`, project?.url ?? ref.url!);
}

const keys = shared(async () => new SignKeys(await getJson<string[]>("/data/search/signs.json")));

/** ALT: the page's second-spelling periods (JSON), when the release has the family. */
export async function findRecords(signs: string[], manifest: string, signal: AbortSignal, alt?: string) {
  const source = querySource(signal, manifest, alt);
  const names = await keys();
  const text = literalSequence(signs, names);
  if (!text) throw new Error("This sequence cannot be searched exactly in the sign index.");
  const out = await search({ text, mode: "signs", scope: "line", texts: "editions", edited: "any",
    facets: {}, facts: {}, floor: 0 }, names, source);
  if (!out.ok) throw new Error(out.error);
  const content = document.createDocumentFragment();
  const total = out.results.reduce((n, r) => n + r.hits.length, 0);
  if (!total) return { message: "No match in edited texts. Try fewer signs or check other numeral spellings.", content };
  for (const note of out.notes) content.append(element("p", note));
  const shown = out.results.slice(0, 5).map(r => ({ ...r, hits: r.hits.slice(0, 3) }));
  const cat = await source.catalog();
  const [refs, lines] = await Promise.all([resultNames(shown, source), hitLines(shown, cat, source)]);
  const list = element("ul", "", "my-2 divide-y divide-rule border-y border-rule");
  for (const r of shown) {
    const ref = refs.get(r.tid)!;
    if (!ref.url || cat.kind[r.row] === KIND.drafted) throw new Error("Missing edition source.");
    const item = element("li", "", "grid grid-cols-2 items-baseline gap-x-3 py-2");
    const record = sourceLink(ref, cat.kind[r.row]!, r.hits[0]!.line);
    const sourceLabel = element("div");
    sourceLabel.append(record, " · ", cat.facets.period[cat.period[r.row]!] ?? "Period unknown");
    const places = r.hits.map(h => {
      const e = lines.edited.get(`${r.tid}:${h.line}`);
      if (!e) throw new Error("Missing edition line.");
      return { project: ref.oracc && ref.oracc.length > 1 ? projectAt(ref.oracc, h.line) : undefined, line: lineReference({ surface: e[0], column: e[1], label: e[2] }), slot: h.start + 1, second: h.second };
    });
    const where = element("details", "", "text-muted");
    const labels = [...new Set(places.map(p => p.line))];
    const more = labels.length > 1 ? ` + ${labels.length - 1} more` : "";
    where.append(element("summary", labels[0]! + more, "cursor-pointer"));
    for (const place of places) {
      const p = element("p");
      if (place.project) p.append(link(projectName(place.project.project), place.project.url), " · ");
      p.append(`${place.line}, index slot ${place.slot}${place.second ? SECOND_HIT : ""}`);
      where.append(p);
    }
    item.append(sourceLabel, where);
    list.append(item);
  }
  const all = new URLSearchParams({ mode: "signs", q: text, texts: "editions" });
  const preview = shown.reduce((n, r) => n + r.hits.length, 0);
  content.append(list, link("All edited matches and downloads", `/search/?${all}`), " · ", link("Link to search", location.href));
  const extra = preview < total ? ` Showing ${preview}.` : "";
  return { message: `${counted(total, "match", "matches")} in ${counted(out.results.length, "text record")}.${extra}`, content };
}
