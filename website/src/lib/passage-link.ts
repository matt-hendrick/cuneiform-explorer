import { readerName } from "./public-version";
import { envelopeSource, isEnvelope } from "./envelope";
import { lineKey, resolveOccurrence } from "./occurrence";
import type { Witness } from "./concordance";
import type { Line } from "./release/model";
import { photoDetail } from "./photo-check";
import { citationText } from "./seo";

export interface PassageIdentity {
  release: string;
  source: string;
}

// Both endpoints are inclusive release line numbers, never display labels or
// array offsets. Use this same path in the UI, copied citations and exports.
export function passagePath(identity: PassageIdentity, tablet: string, from: number, to = from, hit?: string): string {
  const { release, source } = identity;
  return `/passage/?${new URLSearchParams({ tablet, release, source, from: String(from), to: String(to), ...(hit && { hit }) })}`;
}

export function resolvePassage(params: URLSearchParams, identity: PassageIdentity, lines: Pick<Line, "line">[]) {
  for (const key of ["tablet", "release", "source", "from", "to"]) {
    if (params.getAll(key).length !== 1 || !params.get(key)) throw new Error("The passage link is incomplete or ambiguous.");
  }
  const release = params.get("release")!;
  if (release !== identity.release) throw new Error(`This link cites release ${release}. This site serves ${identity.release}.`);
  if (params.get("source") !== identity.source) throw new Error("The source data differ from the cited release.");
  const start = lines.findIndex((line) => String(line.line) === params.get("from"));
  const end = lines.findIndex((line) => String(line.line) === params.get("to"));
  if (start < 0 || end < start) throw new Error("The cited line range is unavailable.");
  return { start, end };
}

export function selectedPassage(params: URLSearchParams, identity: PassageIdentity, witness: Witness) {
  const { id, lines } = witness;
  const { start, end } = resolvePassage(params, identity, lines);
  if (params.get("tablet") !== id) throw new Error("Tablet mismatch.");
  const first = lines[start]!;
  const match = start === end ? resolveOccurrence(params, identity, id, first.line, lineKey(first.signs), first.signs.length) : undefined;
  if (params.has("hit") && !match) throw new Error("The cited sign range is unavailable.");
  return { start, end, match, identity };
}

export function comparisonPath(passage: URLSearchParams, second?: URLSearchParams) {
  return `/compare/?${new URLSearchParams({
    a: passage.get("tablet")!, "start-a": passage.get("from")!, "passage-a": passage.toString(),
    ...(second && { b: second.get("tablet")!, "start-b": second.get("from")!, "passage-b": second.toString() }),
  })}`;
}

export function signReference({ start, end }: { start: number; end: number }) {
  return start + 1 === end ? `sign ${end}` : `signs ${start + 1}-${end}`;
}

export function lineReference(line: Pick<Line, "surface" | "column" | "label">) {
  return [line.surface, !line.column || line.column === "0" ? "" : `col. ${line.column}`, line.label].filter(Boolean).join(" ");
}

export function photoSource(photo: Witness["photo"]) {
  const source = [photo.source, photoDetail(photo.url, photo.positionsWithheld), photo.credit, photo.page ?? photo.url].filter(Boolean).join(", ");
  return photo.positionsWithheld ? `${source}. ${photo.positionsWithheld.replace(/\.$/, "")}` : source;
}

export function sources(witness: Witness, lines = witness.lines) {
  const envelope = lines.some((l) => isEnvelope(l.surface));
  const tablet = !envelope || lines.some((l) => !isEnvelope(l.surface));
  return [tablet && photoSource(witness.photo), envelope && `Envelope · ${envelopeSource(witness.envelope)}`]
    .filter(Boolean).join(". ");
}

export function readerGroup(period: string) {
  return `OCR period: ${period}`;
}

export function readingSource(witness: Witness, lines = witness.lines) {
  const model = readerName(witness.model);
  return `Automated reading by ${model}. Photograph via ${sources(witness, lines)}`;
}

export function referenceCitation(id: string, span: string, source: string, release: string, date: string, url: string) {
  return citationText({
    title: `${id}${span ? ", " + span : ""}. ${source}`, release, date, url, identifiers: [id], sourceUrl: null,
  });
}

export function passageCitation(witness: Witness, first: Line, last: Line, release: string, date: string, url: string, position = "") {
  const { id } = witness;
  const span = first.line === last.line ? lineReference(first) : `${lineReference(first)}–${lineReference(last)}`;
  return referenceCitation(id, span + position, readingSource(witness, witness.lines.filter((l) => l.line >= first.line && l.line <= last.line)), release, date, url);
}
