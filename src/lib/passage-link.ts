import type { Witness } from "./concordance";
import type { Line } from "./release/model";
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
  const release = params.get("release");
  if (release !== identity.release) throw new Error(`This link cites release ${release}. This site serves ${identity.release}.`);
  if (params.get("source") !== identity.source) throw new Error("The source data differ from the cited release.");
  const start = lines.findIndex((line) => String(line.line) === params.get("from"));
  const end = lines.findIndex((line) => String(line.line) === params.get("to"));
  if (start < 0 || end < start) throw new Error("The cited line range is unavailable.");
  return { start, end };
}

export function lineReference(line: Pick<Line, "surface" | "column" | "label">) {
  return [line.surface, line.column === "0" ? "" : `col. ${line.column}`, line.label].filter(Boolean).join(" ");
}

export function photoSource(photo: Witness["photo"]) {
  return [photo.source, photo.credit, photo.page ?? photo.url].filter(Boolean).join(", ");
}

export function referenceCitation(id: string, span: string, source: string, release: string, date: string, url: string) {
  return citationText({
    title: `${id}${span ? ", " + span : ""}. Photo source · ${source}`, release, date, url, identifiers: [id], sourceUrl: null,
  });
}

export function passageCitation(witness: Witness, first: Line, last: Line, release: string, date: string, url: string, position = "") {
  const { id, photo } = witness;
  const span = first.line === last.line ? lineReference(first) : `${lineReference(first)}–${lineReference(last)}`;
  return referenceCitation(id, span + position, photoSource(photo), release, date, url);
}
