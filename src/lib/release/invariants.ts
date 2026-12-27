// What schema.json cannot say: the tables agree with each other and with release.json's counts. Every page's
// numbers rest on these, so any break stops the build.
import { validAdvisories } from "./advisories";
import type { Release } from "./read";
import {
  isMeasure, isStated, MEASURE_FORMAT, SET_FORMAT, POLICY_FORMAT, RELEASE_FORMAT, scoredOf, type LineRow, type Measure, type Measure9,
} from "./types";
import { ReleaseError } from "./validate";
import { EDGE_CANDIDATE } from "../photo-coverage";

class Problems {
  list: string[] = [];
  add(ok: boolean, message: () => string): void {
    if (!ok && this.list.length < 20) this.list.push(message());
  }
}

function validPrecisionGap(r: Release, key: string, mine: Release["tables"]["tablets.parquet"]): boolean {
  const period = r.info.periods[key]!;
  if (period.sign_precision_unavailable === undefined) return true;
  const ids = new Set(mine.map((t) => t.tid));
  return r.info.format === RELEASE_FORMAT && Boolean(period.sign_precision_unavailable?.trim()) && period.sign_only_reason == null
    && period.sign_precision === null && period.facts === null && period.facts_info === null
    && !r.tables["facts.parquet"].some((f) => ids.has(f.tid));
}

function checkEvidence(r: Release, p: Problems, key: string, mine: Release["tables"]["tablets.parquet"]): void {
  const period = r.info.periods[key]!;
  p.add(validPrecisionGap(r, key, mine), () => `period ${key}: inconsistent reason for unavailable threshold precision`);
  const precision = period.sign_precision ?? period.sign_precision_unavailable ?? null;
  const availability = [period.words, period.calibration, period.doubt, period.line_threshold, precision];
  if (period.sign_only_reason != null) {
    p.add(Boolean(period.sign_only_reason.trim()) && availability.every((v) => v === null)
      && period.facts === null && period.facts_info === null && period.matching === null
      && (statedFormat(r)
        ? Object.values(period.measured).every((m) => m.cer === null)
        : !Object.keys(period.measured).length), () => `period ${key}: inconsistent sign-only evidence`);
    const ids = new Set(mine.map((t) => t.tid));
    p.add(mine.every((t) => t.mean_sign_p === null && (t.status === "withheld" || !!t.words_withheld)),
      () => `period ${key}: sign-only tablets must have no probability or words`);
    p.add(!r.tables["words.parquet"].some((w) => ids.has(w.tid)) && !r.tables["facts.parquet"].some((f) => ids.has(f.tid)),
      () => `period ${key}: sign-only tablets have word or fact data`);
  } else {
    p.add(availability.every((v) => v !== null) && period.measured.test?.role === "test",
      () => `period ${key}: missing test measure or calibrated evidence`);
  }
}

/** Format 10 adds counts for the full set to the stated measures introduced in format 9. */
const setFormat = (r: Release) => r.info.format === RELEASE_FORMAT || r.info.format === POLICY_FORMAT || r.info.format === SET_FORMAT;
const statedFormat = (r: Release) => setFormat(r) || r.info.format === MEASURE_FORMAT;

/** Figures a format 9 or 10 measure gives or names in `missing`; those of them, but the last three, also name a
 * source. A format 9 measure always gives numerals.predicted when it gives numerals. */
const OPTIONAL = [
  "decoder", "cer", "lines", "numerals", "languages", "scripts", "numerals.predicted", "numerals.precision", "same_decoder_as_drafts",
] as const;
const UNSOURCED = new Set<string>(["numerals.predicted", "numerals.precision", "same_decoder_as_drafts"]);

const sameKeys = (a: object, b: Iterable<string>) => {
  const want = [...b].sort();
  return JSON.stringify(Object.keys(a).sort()) === JSON.stringify(want);
};
const stated = (o: Record<string, string>) => Object.values(o).every((v) => v.trim() !== "");

const reasoned = (o: Record<string, number>) => Object.entries(o).every(([why, n]) => why.trim() && n > 0);

/** A format 9 measure says what kind of figure it is and whether its tablets make up a fixed set. */
function checkSet9(m: Measure9, name: string, p: Problems): void {
  const refused = sum(m.refusals);
  p.add(m.frozen_set
    ? m.set_tablets === m.tablets + refused && reasoned(m.refusals)
    : m.status === "historical" && m.set_tablets === null && refused === 0,
  () => `${name}: inconsistent set, tablets and refusals`);
}

/** A format 10 measure accounts for every tablet of its fixed set: scored + excluded + unavailable = set_tablets,
 * eligible = set_tablets - excluded, each total its reasons' sum; outside a fixed set it has no set count, eligible
 * count, exclusion or unavailable tablet, and only a historical figure may come from there. */
function checkSet(m: Measure, name: string, p: Problems): void {
  const totals = m.excluded === sum(m.excluded_reasons) && m.unavailable === sum(m.unavailable_reasons)
    && reasoned(m.excluded_reasons) && reasoned(m.unavailable_reasons);
  p.add(totals && (m.frozen_set
    ? m.set_tablets !== null && m.scored + m.excluded + m.unavailable === m.set_tablets
      && m.eligible === m.set_tablets - m.excluded
    : m.status === "historical" && m.set_tablets === null && m.eligible === null && m.excluded === 0 && m.unavailable === 0),
  () => `${name}: inconsistent set, excluded, eligible, unavailable and scored tablets`);
}

/** Every figure is accounted for: a value with its source, or a reason it has none. The scorecard shows these as
 * given, so a gap here would read as a measured value. */
function checkAccounted(m: Measure | Measure9, name: string, p: Problems): void {
  const values: Record<(typeof OPTIONAL)[number], unknown> = {
    decoder: m.decoder, cer: m.cer, lines: m.lines, numerals: m.numerals, languages: m.languages, scripts: m.scripts,
    "numerals.predicted": m.numerals ? m.numerals.predicted : undefined,
    "numerals.precision": m.numerals ? m.numerals.precision : undefined, same_decoder_as_drafts: m.same_decoder_as_drafts,
  };
  const absent = OPTIONAL.filter((k) => values[k] === null);
  const sourced = ["sign", "model", ...OPTIONAL.filter((k) => values[k] != null && !UNSOURCED.has(k))];
  p.add(sameKeys(m.missing, absent) && stated(m.missing), () => `${name}: missing must give a reason for exactly ${absent.join(", ") || "nothing"}`);
  p.add(sameKeys(m.sources, sourced) && stated(m.sources), () => `${name}: sources must name exactly ${sourced.join(", ")}`);
  p.add((m.cer === null) === (m.cer_ci === null) && (m.cer === null) === (m.cer_control === null),
    () => `${name}: a character error rate needs its interval and control`);
}

const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);

/** Numerals that agree with themselves: glyph recovery at reference numeric positions gives no predicted count or
 * precision (never a zero for an unknown); numeral signs give the predicted count, and a precision exactly when some
 * were predicted. */
function numeralsAgree(m: Measure | Measure9): boolean {
  const n = m.numerals;
  if (!n) return true;
  if (!(0 <= n.matches && n.matches <= n.references)) return false;
  if ("kind" in n && n.kind === "glyphs_at_reference_numerals") return n.predicted === null && n.precision === null;
  return n.predicted !== null && n.predicted >= 0 && (n.precision === null) === (n.predicted === 0);
}

/** Line, numeral and language counts that agree with themselves and with the tablets scored. */
function checkCounts(m: Measure | Measure9, name: string, p: Problems): void {
  const { lines: l, languages: g } = m;
  const tablets = scoredOf(m);
  p.add(!l || (0 <= l.exact && l.exact <= l.eligible && l.eligible <= l.reference && 0 <= l.omitted && l.omitted <= l.reference),
    () => `${name}: inconsistent line counts`);
  p.add(numeralsAgree(m), () => `${name}: inconsistent numeral counts`);
  p.add(!g || sum(g.counts) + g.no_language + g.not_in_catalogue === tablets,
    () => `${name}: the languages do not count the ${tablets} tablets`);
}

function checkMeasures(r: Release, p: Problems): void {
  for (const [key, period] of Object.entries(r.info.periods)) {
    for (const [k, m] of Object.entries(period.measured)) {
      const name = `period ${key} measured.${k}`;
      p.add(isStated(m) === statedFormat(r) && isMeasure(m) === setFormat(r),
        () => `${name}: not a measure of ${r.info.format}`);
      if (isStated(m)) {
        p.add(m.role !== "test" || m.status === "final_test", () => `${name}: a test measure must be a final_test figure`);
        if (isMeasure(m)) checkSet(m, name, p);
        else checkSet9(m, name, p);
        checkAccounted(m, name, p);
        checkCounts(m, name, p);
      }
    }
    const test = period.measured.test;
    p.add(!test || !isStated(test) || test.status === "final_test", () => `period ${key}: measured.test must be the final test`);
  }
}

// Format 11 caption vocabulary. The release selects the permitted subset, including the empty set.
const licencePages = new Map([
  ["CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"],
  ["CC-PDM-1.0", "https://creativecommons.org/publicdomain/mark/1.0/"],
  ["CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"],
  ["CC-BY-NC-4.0", "https://creativecommons.org/licenses/by-nc/4.0/"],
  ["CC-BY-NC-SA-4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/"],
]);

function checkPhotos(t: Release["tables"]["tablets.parquet"][number], allowed: Set<string> | undefined, p: Problems): void {
  if (allowed) {
    checkDisplay(t.id, {
      url: t.photo_url, source: t.photo_source, sha256: t.photo_sha256, credit: t.photo_credit,
      display: t.photo_display, display_basis: t.photo_display_basis, licence: t.photo_licence, licence_url: t.photo_licence_url,
    }, allowed, p);
  }
  const envelope = t.envelope_photo;
  if (envelope) {
    if (allowed) checkDisplay(t.id + " envelope", envelope, allowed, p);
    const pid = /^P(\d{6})$/.exec(t.id)?.[1];
    p.add(!t.withheld && !!pid && envelope.url === `https://cdli.earth/dl/photo/${t.id}_e.jpg`
      && envelope.page_url === `https://cdli.earth/artifacts/${Number(pid)}` && envelope.url !== t.photo_url
      && envelope.width > 0 && envelope.height > 0 && envelope.bytes > 0 && /^[0-9a-f]{64}$/.test(envelope.sha256),
    () => `tablets: ${t.id} has invalid envelope evidence`);
  }
}

interface PhotoEvidence {
  url: string | null;
  source: string | null;
  sha256: string | null;
  credit: string | null;
  display?: string | null | undefined;
  display_basis?: string | null | undefined;
  licence?: string | null | undefined;
  licence_url?: string | null | undefined;
}

function checkDisplay(id: string, photo: PhotoEvidence, allowed: Set<string>, p: Problems): void {
  const { url, display, display_basis: basis, licence, licence_url: page } = photo;
  p.add(url ? !!display && !!basis?.trim() : display == null && basis == null && licence == null,
    () => `tablets: ${id} lacks a photo display decision`);
  p.add(licence == null ? page == null : !!page && licencePages.get(licence) === page,
    () => `tablets: ${id} has invalid photo licence information`);
  if (display === "inline") {
    p.add(!!licence && allowed.has(licence), () => `tablets: ${id} licence not in inline_licences`);
    p.add(!!photo.credit?.trim() && photo.source === "CDLI" && /^[0-9a-f]{64}$/.test(photo.sha256 ?? ""),
      () => `tablets: ${id} lacks inline photo attribution or a CDLI checksum`);
  }
}

function checkPolicy(r: Release, p: Problems) {
  if (r.info.format !== RELEASE_FORMAT && r.info.format !== POLICY_FORMAT) return;
  p.add(!!r.info.overlay_credit?.trim(), () => "release.json: missing overlay credit");
  const labels = r.info.inline_licences!;
  p.add(labels.every((label, i) => licencePages.has(label) && (i === 0 || labels[i - 1]! < label)),
    () => "release.json: inline_licences must be sorted, distinct, known licence labels");
  return new Set(labels);
}

function checkTablets(r: Release, p: Problems): void {
  const allowed = checkPolicy(r, p);
  const tablets = r.tables["tablets.parquet"];
  const ids = new Set<string>();
  for (const t of tablets) {
    p.add(!ids.has(t.id), () => `tablets: ${t.id} appears twice`);
    ids.add(t.id);
    p.add(t.period in r.info.periods, () => `tablets: ${t.id} has period ${t.period}, not in release.json`);
    p.add(t.release === r.info.release, () => `tablets: ${t.id} is of release ${t.release}`);
    const withheld = t.status === "withheld";
    p.add(validAdvisories(t.advisories, t.withheld), () => `tablets: ${t.id} has inconsistent surface advisories`);
    p.add(withheld === (t.withheld !== null), () => `tablets: ${t.id} is ${t.status} with reason ${String(t.withheld)}`);
    p.add(t.withheld === null || t.withheld in r.info.withheld_reasons, () => `tablets: ${t.id}: unknown reason ${String(t.withheld)}`);
    p.add(!withheld || t.n_lines === 0, () => `tablets: withheld ${t.id} has ${t.n_lines} lines`);
    p.add(t.edited === (t.cdli_url !== null || t.ebl_url !== null || !!r.oracc?.has("oracc:" + t.id)), () => `tablets: ${t.id}: edited ${String(t.edited)} disagrees with its links`);
    if (t.positions_withheld != null) {
      p.add(!!t.positions_withheld.trim(), () => `tablets: ${t.id} has a blank positions_withheld reason`);
      p.add(t.faces === null, () => `tablets: ${t.id} has face regions despite withheld positions`);
    }
    checkPhotos(t, allowed, p);
    const photo = [t.photo_url, t.photo_read_width, t.photo_read_height];
    p.add(withheld || photo.every((v) => v !== null), () => `tablets: drafted ${t.id} lacks its photo URL or read size`);
  }
  for (const [key, period] of Object.entries(r.info.periods)) {
    const mine = tablets.filter((t) => t.period === key);
    checkEvidence(r, p, key, mine);
    const c = period.coverage;
    p.add(mine.length === c.considered, () => `coverage ${key}: ${mine.length} tablets, release.json says ${c.considered} considered`);
    const drafted = mine.filter((t) => t.status === "drafted").length;
    p.add(drafted === c.drafted, () => `coverage ${key}: ${drafted} drafted, release.json says ${c.drafted}`);
    const reasons = new Map<string, number>();
    for (const t of mine) if (t.withheld) reasons.set(t.withheld, (reasons.get(t.withheld) ?? 0) + 1);
    for (const reason of new Set([...reasons.keys(), ...Object.keys(c.withheld)])) {
      p.add(reasons.get(reason) === c.withheld[reason], () => `coverage ${key}: ${reasons.get(reason) ?? 0} withheld for ${reason}, release.json says ${c.withheld[reason] ?? 0}`);
    }
    const edited = mine.filter((t) => t.edited).length;
    p.add(edited === c.edited_since, () => `coverage ${key}: ${edited} edited, release.json says ${c.edited_since}`);
  }
}

function noPositions(l: LineRow): boolean {
  return l.position_frame === null && l.sign_x === null && l.sign_y === null;
}

function checkSignOnlyLine(l: LineRow, p: Problems): void {
  const at = `lines: ${l.tid}:${l.line}`;
  p.add(l.signs.length > 0 && l.included && l.sign_p === null && l.line_p === null && l.sign_doubt === null
    && noPositions(l), () => `${at}: inconsistent sign-only line`);
}

function checkCalibratedLine(l: LineRow, p: Problems): void {
  const n = l.signs.length;
  const at = `lines: ${l.tid}:${l.line}`;
  if (!l.sign_p || !l.sign_doubt || l.line_p === null) {
    p.add(false, () => `${at}: missing calibrated evidence`);
    return;
  }
  p.add(n > 0 && l.sign_p.length === n, () => `${at} has ${n} signs and ${String(l.sign_p?.length)} confidences`);
  p.add(l.sign_doubt.length === n, () => `${at} has ${n} signs and ${String(l.sign_doubt?.length)} doubt marks`);
  if (l.position_frame !== undefined) {
    p.add((l.position_frame === null) === (l.sign_x === null), () => `${at}: position frame and coordinates disagree`);
  }
  p.add((l.sign_x === null) === (l.sign_y === null), () => `${at}: sign_x and sign_y disagree`);
  p.add(l.sign_x === null || (l.sign_x.length === n && l.sign_y?.length === n), () => `${at}: positions are not one per sign`);
  p.add(l.sign_p.every((v) => v >= 0 && v <= 1), () => `${at}: a confidence outside [0, 1]`);
}

function partition<T>(items: readonly T[], test: (item: T) => boolean): [T[], T[]] {
  return [items.filter(test), items.filter((item) => !test(item))];
}

function checkCoverage(r: Release, p: Problems): void {
  const counts = new Map<number, Map<string, number>>();
  for (const line of r.tables["lines.parquet"]) {
    const surfaces = counts.get(line.tid) ?? new Map<string, number>();
    surfaces.set(line.surface, (surfaces.get(line.surface) ?? 0) + 1);
    counts.set(line.tid, surfaces);
  }
  for (const t of r.tables["tablets.parquet"]) {
    if (!t.surface_coverage) continue;
    const remaining = counts.get(t.tid) ?? new Map<string, number>();
    const seen = new Set<string>();
    const [edges, surfaces] = partition(t.surface_coverage.surfaces, (s) => s.surface === EDGE_CANDIDATE);
    p.add(edges.every((s) => s.state === "skipped" && s.lines === 0), () => `tablets: ${t.id} an edge candidate region that is not skipped with no lines`);
    for (const { surface, lines, state } of surfaces) {
      const read = state === "text" || state === "partial";
      p.add(!seen.has(surface) && !!surface.trim() && read === (lines > 0)
        && lines === (remaining.get(surface) ?? 0), () => `tablets: ${t.id} invalid surface coverage for ${surface}`);
      seen.add(surface);
      remaining.delete(surface);
    }
    p.add(!remaining.size, () => `tablets: ${t.id} missing surface coverage for recorded lines`);
  }
}

function checkLines(r: Release, p: Problems): void {
  checkCoverage(r, p);
  const byTid = new Map(r.tables["tablets.parquet"].map((t) => [t.tid, t]));
  const counts = new Map<number, { lines: number; included: number; signs: number }>();
  for (const l of r.tables["lines.parquet"]) {
    const t = byTid.get(l.tid);
    p.add(t?.status === "drafted", () => `lines: tid ${l.tid} is not a drafted tablet`);
    if (t?.positions_withheld != null) {
      p.add(noPositions(l),
        () => `lines: ${t.id} line ${l.line} has a frame or coordinates despite withheld positions`);
    }
    if (t && r.info.periods[t.period]?.sign_only_reason != null) checkSignOnlyLine(l, p);
    else checkCalibratedLine(l, p);
    const n = l.signs.length;
    const c = counts.get(l.tid) ?? { lines: 0, included: 0, signs: 0 };
    c.lines += 1;
    c.included += l.included ? 1 : 0;
    c.signs += n;
    counts.set(l.tid, c);
  }
  for (const t of byTid.values()) {
    const c = counts.get(t.tid) ?? { lines: 0, included: 0, signs: 0 };
    p.add(c.lines === t.n_lines && c.included === t.n_lines_included && c.signs === t.n_signs, () => `tablets: ${t.id} says ${t.n_lines} lines (${t.n_lines_included} included); lines.parquet has ${c.lines} (${c.included}); signs ${t.n_signs} against ${c.signs}`);
  }
}

function checkSpans(r: Release, p: Problems): void {
  const lineSigns = new Map(r.tables["lines.parquet"].map((l) => [`${l.tid}:${l.line}`, l.signs.length]));
  for (const w of r.tables["words.parquet"]) {
    const n = lineSigns.get(`${w.tid}:${w.line}`);
    p.add(n !== undefined && w.signs.length > 0 && w.signs.every((i) => i >= 0 && i < n), () => `words: ${w.tid}:${w.line} word ${w.word} spans signs outside its line`);
  }
  for (const f of r.tables["facts.parquet"]) {
    const n = lineSigns.get(`${f.tid}:${f.line}`);
    p.add(n !== undefined && f.start >= 0 && f.start < f.end && f.end <= n, () => `facts: ${f.tid}:${f.line} spans [${f.start}, ${f.end}) outside its line`);
  }
}

/** One draft edition per drafted tablet with words, marking "?" on as many signs as its lines do. */
function checkEditions(r: Release, p: Problems): void {
  const doubtful = new Map<number, number>();
  for (const l of r.tables["lines.parquet"]) doubtful.set(l.tid, (doubtful.get(l.tid) ?? 0) + (l.sign_doubt?.filter(Boolean).length ?? 0));
  const editions = new Map(r.tables["editions.parquet"].map((e) => [e.tid, e]));
  p.add(editions.size === r.tables["editions.parquet"].length, () => "editions: a tablet has two editions");
  for (const t of r.tables["tablets.parquet"]) {
    const e = editions.get(t.tid);
    const want = t.status === "drafted" && t.words_withheld === null;
    p.add(want === (e !== undefined), () => `editions: ${t.id} ${want ? "has none" : "has one but is withheld or has no words"}`);
    if (e) p.add(e.doubtful === (doubtful.get(t.tid) ?? 0), () => `editions: ${t.id} marks ${e.doubtful} signs, its lines ${doubtful.get(t.tid) ?? 0}`);
  }
}

function checkEdited(r: Release, p: Problems): void {
  const drafted = new Set(r.tables["tablets.parquet"].map((t) => t.tid));
  const edited = new Set<number>();
  for (const e of r.tables["edited.parquet"]) {
    p.add(!drafted.has(e.tid) && !edited.has(e.tid), () => `edited: tid ${e.tid} is used twice`);
    edited.add(e.tid);
  }
  const rows = r.tables["edited.parquet"];
  p.add(rows.length === r.info.edited.tablets, () => `edited: ${rows.length} tablets, release.json says ${r.info.edited.tablets}`);
  const bySource = {
    cdli: rows.filter((e) => e.cdli_id !== null).length,
    ebl: rows.reduce((n, e) => n + e.ebl_ids.length, 0),
  };
  for (const [source, n] of Object.entries(bySource)) {
    p.add(n === (r.info.edited.texts[source] ?? 0), () => `edited: ${n} ${source} texts, release.json says ${r.info.edited.texts[source] ?? 0}`);
  }
  for (const l of r.tables["edited_lines.parquet"]) {
    p.add(edited.has(l.tid), () => `edited_lines: tid ${l.tid} is not an edited text`);
  }
}

/** Every pair and triple posting on a drafted tablet names the signs its line holds there: sign search trusts the
 * postings of an exact sequence without reading the line (src/lib/search/engine.ts). */
function checkDraftedPostings(r: Release, p: Problems): void {
  const lines = new Map(r.tables["lines.parquet"].map((l) => [`${l.tid}:${l.line}`, l.signs]));
  const drafted = new Set(r.tables["tablets.parquet"].filter((t) => t.status === "drafted").map((t) => t.tid));
  for (const n of [2, 3]) {
    for (const shard of r.shards[n]!.values()) {
      for (const gram of Object.keys(shard.head.grams)) {
        for (const q of shard.postings(gram)) {
          if (!drafted.has(q.tid)) continue;
          const signs = lines.get(`${q.tid}:${q.line}`);
          p.add(signs?.slice(q.pos, q.pos + n).join(" ") === gram, () => `signgrams/${n}: "${gram}" at ${q.tid}:${q.line}:${q.pos} is not in lines.parquet`);
        }
      }
    }
  }
}

/** The single signs (n = 1 postings) of FAMILY on the LINES asked for ("tid:line"), as "tid:line" -> slot -> name. */
function signsOf(family: Release["shards"], lines: ReadonlySet<string> | null): Map<string, Map<number, string>> {
  const out = new Map<string, Map<number, string>>();
  for (const shard of family[1]!.values()) {
    for (const gram of Object.keys(shard.head.grams)) {
      for (const q of shard.postings(gram)) {
        const key = `${q.tid}:${q.line}`;
        if (lines && !lines.has(key)) continue;
        let slots = out.get(key);
        if (!slots) out.set(key, (slots = new Map<number, string>()));
        slots.set(q.pos, gram);
      }
    }
  }
  return out;
}

const slotList = (slots: Map<number, string> | undefined) => [...(slots?.keys() ?? [])].sort((x, y) => x - y).join(",");

/** Every second-spelling line is an edited text's line whose signs fill exactly the slots its first-spelling signs
 * fill, and each pair or triple is that line's single signs at its slots: search verifies its spans with that line's
 * first-spelling coverage and trusts exact pairs and triples (src/lib/search/engine.ts). A line that reads the same
 * in both is an edited line with first-spelling signs and none in the family. */
function checkAltPostings(r: Release, p: Problems): void {
  if (!r.alt) return;
  const edited = new Set(r.tables["edited.parquet"].map((e) => e.tid));
  const alt = signsOf(r.alt.shards, null);
  const same = Object.entries(r.alt.same).flatMap(([tid, ls]) => ls.map((l) => `${tid}:${l}`));
  const first = signsOf(r.shards, new Set([...alt.keys(), ...same]));
  const family = new Set([...alt.keys()].map((k) => k.split(":")[0]));
  for (const key of same) {
    const ok = family.has(key.split(":")[0]) && !alt.has(key) && first.has(key);
    p.add(ok, () => `signgrams-alt/same-lines.json: line ${key} is not a line with signs of a second-spelling text outside its family lines`);
  }
  for (const [key, slots] of alt) {
    const same = edited.has(Number(key.split(":")[0])) && slotList(slots) === slotList(first.get(key));
    p.add(same, () => `signgrams-alt: line ${key} is not an edited line with its first spelling's filled slots`);
  }
  for (const n of [2, 3] as const) {
    for (const shard of r.alt.shards[n]!.values()) {
      for (const gram of Object.keys(shard.head.grams)) {
        for (const q of shard.postings(gram)) {
          const slots = alt.get(`${q.tid}:${q.line}`);
          const names = Array.from({ length: n }, (_, i) => slots?.get(q.pos + i));
          p.add(names.join(" ") === gram, () => `signgrams-alt/${n}: "${gram}" at ${q.tid}:${q.line}:${q.pos} is not its line's single signs`);
        }
      }
    }
  }
}

export function checkInvariants(r: Release): void {
  const p = new Problems();
  checkTablets(r, p);
  checkMeasures(r, p);
  checkLines(r, p);
  checkSpans(r, p);
  checkEditions(r, p);
  checkEdited(r, p);
  checkDraftedPostings(r, p);
  checkAltPostings(r, p);
  if (p.list.length) throw new ReleaseError(`The release's tables disagree:\n  ${p.list.join("\n  ")}`);
}
