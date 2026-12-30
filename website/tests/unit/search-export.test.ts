import { expect, test } from "vitest";
import type { Catalog, NamesChunk } from "../../src/lib/search/data";
import type { Source } from "../../src/lib/search/engine";
import { exportResults } from "../../src/lib/search/export";

const catalog: Catalog = {
  tid: [0], kind: [0], edited: [0], period: [-1], provenience: [-1], genre: [-1], collection: [-1],
  facets: { period: [], provenience: [], genre: [], collection: [] }, idShards: [],
};
const unused = () => { throw new Error("Unexpected lookup"); };
const query = {
  sources: "drafts" as const, site: "https://example.org", source: "digest", release: "t0",
  params: new URLSearchParams("mode=signs&q=DISZ+DISZ+DISZ"),
};

test.each(["csv", "tsv"] as const)("keeps repeat notes local to each matched line in %s", async (format) => {
  const lines = [59, 96, 3, 3].map((n, line) => ({
    line, label: String(line + 1), column: "0", surface: line === 2 ? "obverse" : "reverse",
    signs: Array<string>(n).fill("DISZ"), p: null, included: line !== 0,
  }));
  const input: Source = {
    catalog: unused, shard: unused, checks: unused, words: unused, ids: unused, facts: unused, editedLines: unused,
    names: () => Promise.resolve<NamesChunk>({ 0: ["P100001", null, null, null, null, ["CDLI", "https://example.org", null]] }),
    drafts: () => Promise.resolve({ 0: { id: "P100001", lines, repeatSurfaces: ["reverse"] } }),
  };
  const hits = [0, 0, 1, 2, 3].map((line, i) => ({ line, start: i === 1 ? 1 : 0, length: 3 }));
  const file = await exportResults([{ row: 0, tid: 0, hits }], catalog, input,
    { ...query, notes: ["Query note."] }, format, () => {});
  const rows = (await file.text()).trimEnd().split("\r\n").slice(1);
  expect(rows).toHaveLength(hits.length);
  const sep = format === "csv" ? "," : "\t";
  const labels = ["reverse 1 · 59 consecutive DIŠ", "reverse 1 · 59 consecutive DIŠ", "reverse 2 · 96 consecutive DIŠ", "", "reverse"];
  rows.forEach((row, i) => {
    const cue = labels[i] ? ` Check the repeated reading against the photo (${labels[i]}).` : "";
    expect(row).toContain(["Query note." + cue, hits[i]!.line, lines[hits[i]!.line]!.surface].join(sep));
  });
});
