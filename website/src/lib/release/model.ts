import { estimatedPoints, photoAreas, type Estimate, type Area } from "./photo-areas";
import { isEnvelope } from "../envelope";
import { unindexedTablets } from "./edition";
import { signNames } from "../search/build";
import { SignKeys } from "../search/query";
// The site's view of a checked release: tablets with their lines, words and facts in reading order, the browse
// groups, and each draft's ranked similar edited texts. Built once per build from readRelease().
import { readRelease, type Release } from "./read";
import { GramPool, type Candidate } from "./similar";
import type { EditedRow, EditionRow, FactRow, LineRow, PeriodInfo, TabletRow } from "./types";
import { ReleaseError } from "./validate";
import { slugify } from "../slug";

export interface Token {
  /** The word's reading; null for a sign no word covers. */
  reading: string | null;
  /** Indices of the line's signs. */
  signs: number[];
}

export interface Line {
  line: number;
  surface: string;
  column: string;
  label: string;
  included: boolean;
  p: number | null;
  signs: string[];
  signP: number[] | null;
  /** The signs the draft edition marks "?". */
  signDoubt: boolean[] | null;
  tokens: Token[];
  frame: "photo" | "raw" | "unknown" | null;
  /** Only calibrated coordinates can reach the photo endpoint. */
  points: [number[], number[]] | null;
  area?: Area;
  estimate?: Estimate;
}

export interface Similar extends Candidate {
  edited: EditedRow;
}

export interface Tablet {
  row: TabletRow;
  period: PeriodInfo;
  lines: Line[];
  facts: FactRow[];
  similar: Similar[];
  /** The draft edition; null when the tablet's words are withheld. */
  edition: EditionRow | null;
}

export interface Group {
  slug: string;
  name: string;
  tablets: TabletRow[];
}

export interface Site {
  release: Release;
  /** Drafted tablets by id. */
  tablets: Map<string, Tablet>;
  withheld: TabletRow[];
  proveniences: Group[];
  collections: Group[];
  editedByTid: Map<number, EditedRow>;
  unindexed: Set<string>;
}

export const SIMILAR_SHOWN = 5;

function tokens(line: LineRow, words: { reading: string; signs: number[] }[] | undefined): Token[] {
  const covered = new Set<number>();
  const out: Token[] = [];
  for (const w of words ?? []) {
    out.push({ reading: w.reading, signs: [...w.signs].sort((a, b) => a - b) });
    w.signs.forEach((i) => covered.add(i));
  }
  line.signs.forEach((_, i) => {
    if (!covered.has(i)) out.push({ reading: null, signs: [i] });
  });
  return out.sort((a, b) => a.signs[0]! - b.signs[0]!);
}

function groupBy(rows: TabletRow[], key: (t: TabletRow) => string | null, what: string): Group[] {
  const groups = new Map<string, Group>();
  const slugs = new Map<string, string>();
  for (const t of rows) {
    const name = key(t);
    if (name === null) continue;
    const slug = slugify(name);
    const other = slugs.get(slug);
    if (other !== undefined && other !== name) throw new ReleaseError(`${what} "${name}" and "${other}" share the slug ${slug}`);
    slugs.set(slug, name);
    const g = groups.get(slug) ?? { slug, name, tablets: [] };
    g.tablets.push(t);
    groups.set(slug, g);
  }
  return [...groups.values()].sort((a, b) => b.tablets.length - a.tablets.length || a.name.localeCompare(b.name));
}

function linePositions(l: LineRow): Pick<Line, "frame" | "points"> {
  return {
    frame: isEnvelope(l.surface) || l.sign_x === null ? null : l.position_frame ?? "unknown",
    points: !isEnvelope(l.surface) && l.position_frame === "photo" && l.sign_x && l.sign_y ? [l.sign_x, l.sign_y] : null,
  };
}

export function buildSite(release: Release): Site {
  const t = release.tables;
  const wordsByLine = new Map<string, { reading: string; signs: number[]; word: number }[]>();
  for (const w of t["words.parquet"]) {
    const k = `${w.tid}:${w.line}`;
    wordsByLine.set(k, [...(wordsByLine.get(k) ?? []), w]);
  }
  const areas = photoAreas(release);
  const estimates = estimatedPoints(release, areas);
  function location(row: LineRow) {
    return {
      ...(estimates?.has(row) && { estimate: estimates.get(row)! }),
      ...(areas?.has(row) && { area: areas.get(row)! }),
    };
  }
  const linesByTid = new Map<number, Line[]>();
  for (const l of t["lines.parquet"]) {
    const words = wordsByLine.get(`${l.tid}:${l.line}`)?.sort((a, b) => a.word - b.word);
    const line: Line = {
      line: l.line, surface: l.surface, column: l.column, label: l.label, included: l.included, p: l.line_p,
      ...linePositions(l),
      ...location(l),
      signs: l.signs, signP: l.sign_p, signDoubt: l.sign_doubt, tokens: tokens(l, words),
    };
    linesByTid.set(l.tid, [...(linesByTid.get(l.tid) ?? []), line]);
  }
  const factsByTid = new Map<number, FactRow[]>();
  for (const f of t["facts.parquet"]) factsByTid.set(f.tid, [...(factsByTid.get(f.tid) ?? []), f]);
  const editedByTid = new Map(t["edited.parquet"].map((e) => [e.tid, e]));
  const editionByTid = new Map(t["editions.parquet"].map((e) => [e.tid, e]));
  const search = { keys: new SignKeys(signNames(release)), manifest: release.searchSha256 };
  const pool = new GramPool(release.shards[3]!.values(), new Set(editedByTid.keys()), t["edited_lines.parquet"],
    tid => release.oracc?.get(editedByTid.get(tid)!.edition));

  const drafted = t["tablets.parquet"].filter((r) => r.status === "drafted");
  const tablets = new Map<string, Tablet>();
  for (const row of drafted) {
    const lines = (linesByTid.get(row.tid) ?? []).sort((a, b) => a.line - b.line);
    const similar = pool
      .rank(lines.filter((l) => l.included), SIMILAR_SHOWN, search)
      .map((c) => ({ ...c, edited: editedByTid.get(c.tid)! }));
    tablets.set(row.id, { row, period: release.info.periods[row.period]!, lines, facts: factsByTid.get(row.tid) ?? [], similar, edition: editionByTid.get(row.tid) ?? null });
  }
  return {
    release,
    tablets,
    withheld: t["tablets.parquet"].filter((r) => r.status === "withheld"),
    proveniences: groupBy(drafted, (r) => r.provenience, "provenience"),
    collections: groupBy(drafted, (r) => r.collection, "collection"),
    editedByTid, unindexed: unindexedTablets(t),
  };
}

let site: Promise<Site> | undefined;

/** The site of the release named by CUNEIFORM_RELEASE (astro.config.mjs has already checked it is set). */
export function getSite(): Promise<Site> {
  const dir = process.env.EXPLORER_RELEASE_DIR;
  if (!dir) throw new ReleaseError("CUNEIFORM_RELEASE is not set: point it at a release folder (see README)");
  site ??= readRelease(dir).then(buildSite);
  return site;
}
