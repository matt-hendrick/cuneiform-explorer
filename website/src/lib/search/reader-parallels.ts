import { projectAt } from "../release/edition";
import { gramsOf, shardOf, type Posting } from "../release/shards";
import { KIND, textUnit, type Catalog, type Names } from "./data";
import { resultNames, type Source } from "./engine";

export interface ReaderParallel {
  id: string;
  period: string;
  source: "OCR" | "CDLI" | "eBL" | "ORACC";
  href: string;
  shared: number;
  /** One-based line in the user's reading, and the exact shared sign sequence on that line. */
  line: number;
  example: string;
}

type Lines = readonly (readonly string[])[];
const limit = 36;
const maxExample = 8;

// Sample adjacent triples across the reading rather than truncating to the first lines.
function sample(lines: Lines) {
  const loops = new Set<string>();
  const unique = new Set<string>();
  for (const line of lines) {
    let previous = "";
    for (const [, gram] of gramsOf(line, 3)) {
      // Adjacent identical triples imply at least four consecutive copies of one sign.
      if (gram === previous) loops.add(gram);
      previous = gram;
      if (gram.split(" ").some(token => !token || token === "<unk>" || token === "x")) continue;
      unique.add(gram);
    }
  }
  // Keep the sample anchors fixed before discounting unreliable keys.
  const all = [...unique];
  const usable = new Set(all.filter(gram => !loops.has(gram)));
  if (all.length <= limit) return { total: usable.size, selected: usable };
  const selected = new Set<string>();
  for (let i = 0; i < limit / 3; i++) {
    const start = Math.round(i * (all.length - 3) / (limit / 3 - 1));
    for (const gram of all.slice(start, start + 3)) if (usable.has(gram)) selected.add(gram);
  }
  return { total: usable.size, selected };
}

// Record the actual line of each example, including later uses of repeated phrases.
function examples(lines: Lines, selected: Set<string>) {
  const found = new Map<string, number>();
  for (const [line, signs] of lines.entries()) {
    for (const [pos, key] of gramsOf(signs, 3)) {
      if (!selected.has(key)) continue;
      for (let n = 3; n <= maxExample && pos + n <= signs.length; n++) {
        const text = signs.slice(pos, pos + n).join(" ");
        if (!found.has(text)) found.set(text, line + 1);
      }
    }
  }
  return found;
}

interface Candidate {
  tid: number;
  keys: Set<string>;
  // The index stores unsigned 16-bit line and position. Keep them separate at line ends.
  hits: Map<number, string>;
  score: number;
  distinctive: boolean;
}
const stride = 65536;

function collect(candidates: Map<string, Candidate>, cat: Catalog, gram: string, hits: Posting[]) {
  const frequency = new Set(hits.map(hit => hit.tid)).size;
  const weight = Math.log((cat.tid.length + 1) / (frequency + 1));
  for (const hit of hits) {
    const key = textUnit(cat.projectStarts, hit);
    let candidate = candidates.get(key);
    if (!candidate) {
      candidate = { tid: hit.tid, keys: new Set(), hits: new Map(), score: 0, distinctive: false };
      candidates.set(key, candidate);
    }
    if (!candidate.keys.has(gram)) {
      candidate.keys.add(gram);
      candidate.score += weight;
      if (frequency <= Math.max(2, cat.tid.length / 100)) candidate.distinctive = true;
    }
    candidate.hits.set(hit.line * stride + hit.pos, gram);
  }
}

function bestRun(hits: Map<number, string>, snippets: Map<string, number>) {
  let longest = 0, example = "", line = 0, target = 0;
  for (const [start, gram] of hits) {
    let text = gram;
    for (let offset = 0; offset <= maxExample - 3 && start % stride + offset < stride; offset++) {
      if (offset) {
        const next = hits.get(start + offset);
        if (!next) break;
        text += " " + next.slice(next.lastIndexOf(" ") + 1);
      }
      const input = snippets.get(text);
      if (!input) break;
      if (offset + 3 > longest) {
        longest = offset + 3;
        example = text;
        line = input;
        target = Math.floor(start / stride);
      }
    }
  }
  return { longest, example, line, target };
}

function rank(candidates: Map<string, Candidate>, snippets: Map<string, number>) {
  const ranked = [];
  for (const { tid, keys, score, hits, distinctive } of candidates.values()) {
    if (!distinctive || keys.size < 2) continue;
    const run = bestRun(hits, snippets);
    if (run.longest < 4 && keys.size < 3) continue;
    ranked.push({ tid, shared: keys.size, score: score + run.longest - 3, ...run });
  }
  return ranked.sort((a, b) => b.score - a.score || b.shared - a.shared || a.tid - b.tid);
}

function destination(cat: Catalog, row: number, names: Names, target: number) {
  const kind = cat.kind[row];
  const source = (["OCR", "CDLI", "eBL", "ORACC"] as const)[kind!];
  const href = kind === KIND.drafted ? "/tablets/" + encodeURIComponent(names.id) + "/#line-" + String(target)
    : projectAt(names.oracc, target)?.url ?? names.url;
  if (!href || !source) throw Error("Missing source for " + names.id);
  const period = names.cataloguePeriod ?? cat.facets.period[cat.period[row]!] ?? "Period unknown";
  return { id: names.id, period, source, href };
}

/** Match only primary sign spellings, in the browser. No sign strings are sent to a search endpoint. EXCLUDE: the
 * identifiers of the object being read, so neither its own reading nor an edition of it is offered as a parallel. */
export async function readerParallels(lines: Lines, source: Source, exclude: ReadonlySet<string> = new Set()) {
  const { total, selected } = sample(lines);
  const matches: ReaderParallel[] = [];
  const result = { total, checked: selected.size, matches };
  if (total < 2) return { ...result, checked: 0 };
  const cat = await source.catalog();
  const shards = new Map<string, string[]>();
  for (const gram of selected) {
    const key = await shardOf(gram);
    const group = shards.get(key) ?? [];
    group.push(gram);
    shards.set(key, group);
  }
  const candidates = new Map<string, Candidate>();
  // Bound concurrent downloads and release each shard after extracting its matches.
  const entries = [...shards];
  for (let i = 0; i < entries.length; i += 4) {
    const batch = entries.slice(i, i + 4);
    const loaded = await Promise.all(batch.map(([key]) => source.shard(3, key)));
    for (const [j, [, terms]] of batch.entries()) {
      for (const term of terms) collect(candidates, cat, term, loaded[j]!.postings(term));
    }
  }
  const shortlist = rank(candidates, examples(lines, selected)).slice(0, 10);
  const rows = shortlist.map(({ tid }) => ({ tid, row: cat.tid.indexOf(tid), hits: [] }));
  const names = await resultNames(rows, source);
  const seen = new Set<string>();
  for (const [i, hit] of shortlist.entries()) {
    const name = names.get(hit.tid)!;
    const key = name.photoReadingId ?? name.cdliId ?? name.id;
    if (seen.has(key) || [name.id, name.photoReadingId, name.cdliId].some(id => id && exclude.has(id))) continue;
    seen.add(key);
    const link = destination(cat, rows[i]!.row, name, hit.target);
    matches.push({ ...link, shared: hit.shared, example: hit.example, line: hit.line });
    if (matches.length === 5) break;
  }
  return result;
}
