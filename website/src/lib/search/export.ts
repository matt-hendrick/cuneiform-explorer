import { projectAt, projectName } from "../release/edition";
import { isEnvelope } from "../envelope";
import { repeatLabels } from "../repeat-labels";
import { lineKey, occurrenceKey } from "../occurrence";
import { passagePath, type PassageIdentity } from "../passage-link";
import { reading, signName } from "../translit";
import { editedChunkOf, FACETS, KIND, type Catalog, type Names } from "./data";
import { hitLines, resultNames, type Hit, type Matches, type Result, type Source } from "./engine";

export type Format = "csv" | "tsv";
type Field = string | number | null;
type Lines = Awaited<ReturnType<typeof hitLines>>;
export interface ExportQuery extends PassageIdentity, Pick<Matches, "sources" | "notes"> {
  site: string;
  params: URLSearchParams;
}

/** Appended to a second-spelling match's search notes (second.ts addSecond). */
const SECOND_ROW = " This match required alternate sign names.";

const columns = [
  "release", "mode", "query", "search_url", "tid", "text_id", "cdli_id", "designation", "museum_number",
  ...FACETS, "reading_status", "edited", "source", "source_url", "photo_credit", "edition_url", "text_url",
  "searched_sources", "search_notes",
  "line_id", "surface", "column", "line_label", "position_unit", "position_start", "position_end", "matched_signs", "matched_words",
  "line_signs", "line_included", "passage_url",
];
const NOTES = columns.indexOf("search_notes");

// Quoting alone does not prevent spreadsheets from interpreting a formula.
export function record(fields: Field[], format: Format) {
  const separator = format === "csv" ? "," : "\t";
  return fields.map((field) => {
    let text = String(field ?? "");
    if (typeof field === "string" && /^[\s\p{Cc}\p{Cf}]*[=+@\-＝＋＠－]/u.test(text)) text = "'" + text;
    return /["\r\n\t]/.test(text) || text.includes(separator) ? `"${text.replaceAll('"', '""')}"` : text;
  }).join(separator) + "\r\n";
}

function editionSource(names: Names, kind: number, site: string, line?: number) {
  const { id, url } = names;
  const draft = kind === KIND.drafted;
  const match = line === undefined || draft ? undefined : projectAt(names.oracc, line);
  const edition = match?.url ?? (names.oracc && names.oracc.length > 1 ? new URL(`/tablets/${id}/#oracc`, site).href : names.oracc?.[0]?.url ?? url);
  const source = match ? projectName(match.project) : names.oracc ? "ORACC" : kind === KIND.cdli ? "CDLI" : "eBL";
  return { source, edition };
}

function metadata(r: Result, names: Names, cat: Catalog, query: ExportQuery, envelope = false, line?: number): Field[] {
  const { params, site, release } = query;
  const { id, designation, museum, cdliId, url } = names;
  const photo = envelope ? names.envelope ?? ["Envelope photo unavailable", null, null] : names.photo;
  const kind = cat.kind[r.row];
  const draft = kind === KIND.drafted;
  if (draft ? !photo : !url) throw new Error(`Missing source for ${id}`);
  const { source, edition } = editionSource(names, kind!, site, line);
  const facets = FACETS.map((f) => f === "period" && names.cataloguePeriod
    ? names.cataloguePeriod : cat.facets[f][cat[f][r.row]!] ?? null);
  return [
    release, params.get("mode"), params.get("q"), new URL(`/search/?${params}`, site).href,
    r.tid, id, cdliId, designation, museum, ...facets,
    draft ? "photo reading" : "indexed edition", cat.edited[r.row]!,
    draft ? photo![0] : source, draft ? photo![1] : edition,
    photo?.[2] ?? null, edition, draft ? new URL(`/tablets/${id}/`, site).href : edition,
    { drafts: "photo readings", editions: "text records", all: "photo readings and text records" }[query.sources], query.notes.join(" "),
  ];
}

// Only revisit tablets with a cue. The longest run on a side can belong to a different hit.
function lineRepeats(r: Result, lines: Lines) {
  if (!lines.repeats.has(r.tid)) return;
  const flagged = lines.repeatSurfaces.get(r.tid);
  const labels = new Map<number, string>();
  for (const line of new Set(r.hits.map((h) => h.line))) {
    const d = lines.drafts.get(`${r.tid}:${line}`);
    if (!d) throw new Error(`Missing line at ${r.tid}:${line}`);
    const [label] = repeatLabels([d], flagged?.includes(d.surface) ? [d.surface] : []);
    if (label) labels.set(line, label);
  }
  return labels;
}

function hitNotes(fields: Field[], hit: Hit, repeat?: string): Field[] {
  if (!hit.second && !repeat) return fields;
  const out = [...fields];
  const cue = repeat ? ` Check the repeated reading against the photo (${repeat}).` : "";
  out[NOTES] = `${String(out[NOTES] ?? "")}${hit.second ? SECOND_ROW : ""}${cue}`.trim();
  return out;
}

function validateSpan(hit: Hit, key: string, count?: number) {
  if (![hit.line, hit.start, hit.length, hit.start + hit.length].every(Number.isSafeInteger) ||
      hit.line < 0 || hit.start < 0 || hit.length < 1 || (count !== undefined && hit.start + hit.length > count)) {
    throw new Error(`Invalid match at ${key}`);
  }
}

function occurrence(hit: Hit, tid: number, id: string, lines: Lines, query: ExportQuery): Field[] {
  const key = `${tid}:${hit.line}`;
  const d = lines.drafts.get(key);
  const e = lines.edited.get(key);
  const end = hit.start + hit.length;
  if (!d && !e) throw new Error(`Missing line at ${key}`);
  // Edition postings count gaps in their offsets. The released n_signs
  // excludes those gaps, so it cannot bound a span in index slots.
  validateSpan(hit, key, d?.signs.length);
  if (d && (d.column === undefined || d.included === undefined)) throw new Error(`Missing line metadata at ${key}`);
  const reference = d ? [d.surface, d.column, d.label] : e!.slice(0, 3);
  const position = [hit.line, ...reference, d ? "sign" : "index slot including gaps", hit.start + 1, end];
  // Editions only supply locations. Never reconstruct text from the query.
  if (!d) return [...position, null, null, null, null, null];
  const signs = d.signs.map(signName);
  const words = hit.words?.map(reading).join(" ") ?? null;
  return [...position, signs.slice(hit.start, end).join(" "), words, signs.join(" "), Number(d.included),
    new URL(passagePath(query, id, hit.line, hit.line, occurrenceKey(query, id, lineKey(d.signs), hit)), query.site).href];
}

// Fetch each chunk once per export. A group fits one edited-lines chunk and
// at most two names and draft chunks. Emit in search order, not fetch order.
export async function exportResults(results: Result[], cat: Catalog, source: Source, query: ExportQuery,
  format: Format, progress: (done: number) => void) {
  const groups = new Map<number, number[]>();
  results.forEach((r, i) => {
    const k = editedChunkOf(r.tid);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k)!.push(i);
  });
  const rows = new Array<string>(results.length);
  let done = 0;
  const queue = groups.values();
  let failed = false;
  async function worker() {
    for (const indices of queue) {
      if (failed) return;
      const batch = indices.map((i) => results[i]!);
      const [names, lines] = await Promise.all([resultNames(batch, source), hitLines(batch, cat, source)]);
      if (failed) return;
      for (const i of indices) {
        const r = results[i]!;
        const name = names.get(r.tid)!;
        const common = metadata(r, name, cat, query);
        const repeats = lineRepeats(r, lines);
        const fields = (hit: Hit) => {
          if (cat.kind[r.row] === KIND.oracc) return metadata(r, name, cat, query, false, hit.line);
          return isEnvelope(lines.drafts.get(`${r.tid}:${hit.line}`)?.surface ?? "") ? metadata(r, name, cat, query, true) : common;
        };
        rows[i] = r.hits.length ? r.hits.map((hit) =>
          record([
            ...hitNotes(fields(hit), hit, repeats?.get(hit.line)),
            ...occurrence(hit, r.tid, name.id, lines, query),
          ], format)).join("")
          : record([...common, ...Array<Field>(columns.length - common.length).fill(null)], format);
        done += Math.max(1, r.hits.length);
      }
      progress(done);
    }
  }
  try {
    await Promise.all([worker(), worker()]);
  } finally {
    failed = true;
  }
  const type = format === "csv" ? "text/csv" : "text/tab-separated-values";
  return new Blob(["\uFEFF", record(columns, format), ...rows], { type: `${type};charset=utf-8` });
}
