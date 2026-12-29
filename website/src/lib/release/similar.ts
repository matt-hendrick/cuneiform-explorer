// "Similar edited texts": the edited texts of the release ranked against a draft by the sign 3-grams they share,
// each shared gram weighted by its idf over the edited texts, log(N / df). A score cannot say whether the draft has
// an edition at all, so the site shows candidates, never a match.
import { lineReference } from "../passage-link";
import { parseSignQuery, type SignKeys } from "../search/query";
import { signName } from "../translit";
import { gramsOf, type Shard } from "./shards";
import type { EditedLineRow, LineRow } from "./types";
import { ReleaseError } from "./validate";

interface TieSearch { keys: SignKeys; manifest: string }
type Reading = Pick<LineRow, "line" | "surface" | "column" | "label" | "signs">;

export function exampleLocation(row: Pick<Reading, "surface" | "column" | "label">) {
  const column = row.column.trim() || "0";
  const label = row.label.trim();
  return lineReference({ surface: row.surface, column, label: label ? (column === "0" ? label : `line ${label}`) : "unlabelled line" });
}

export interface Candidate {
  tid: number;
  score: number;
  shared: number;
  // Size of the highest-scoring group for this query, including texts beyond the display limit.
  topCount: number;
  // Only on the first result, when Search can return exactly the full set of leaders.
  tiesPath?: string;
  // One example of the rarest shared triple, first in reading order on ties.
  draft: Reading;
  start: number;
  indexed: EditedLineRow;
  frequency: number;
}

export class GramPool {
  private readonly texts = new Map<string, number[]>();
  private readonly shards: Shard[];
  private readonly lines = new Map<number, EditedLineRow[]>();
  readonly n: number;

  constructor(shards: Iterable<Shard>, edited: ReadonlySet<number>, lines: EditedLineRow[]) {
    this.shards = [...shards];
    for (const line of lines) {
      const rows = this.lines.get(line.tid) ?? [];
      rows[line.line] = line;
      this.lines.set(line.tid, rows);
    }
    for (const shard of this.shards) {
      for (const gram of Object.keys(shard.head.grams)) {
        const tids = new Set<number>();
        for (const p of shard.postings(gram)) if (edited.has(p.tid)) tids.add(p.tid);
        if (tids.size) this.texts.set(gram, [...tids]);
      }
    }
    this.n = edited.size;
  }

  // Search can require several triples anywhere in the same text. Check their posting intersection
  // against every leader, including those we omit. Equal scores can come from different triples.
  private tiesPath(grams: string[], leaders: { tid: number }[], { keys, manifest }: TieSearch) {
    const shared = grams.filter((gram) => this.texts.get(gram)!.includes(leaders[0]!.tid));
    const q = shared.map((g) => g.split(" ").map(signName).join(" ")).join(", ");
    const path = `/search/?${new URLSearchParams({ mode: "signs", texts: "editions", scope: "text", q, tieIndex: manifest })}`;
    // Leave room for the origin in a short shareable URL. A comma inside a number can split a query.
    if (path.length > 1800) return;
    const parsed = parseSignQuery(q, keys);
    if (!parsed.ok || parsed.value.length !== shared.length) return;
    for (const [i, { terms }] of parsed.value.entries()) {
      const names = shared[i]!.split(" ");
      if (terms.length !== 3 || terms.some((t, j) => t.kind !== "sign" || t.name !== names[j])) return;
    }

    // Start with the rarest triple. Only inspect posting lists already used to rank this tablet.
    let matches = new Set(this.texts.get(shared[0]!));
    for (const gram of shared.slice(1)) {
      matches = new Set(this.texts.get(gram)!.filter((tid) => matches.has(tid)));
      if (matches.size < leaders.length) return;
    }
    return matches.size === leaders.length && leaders.every(({ tid }) => matches.has(tid)) ? path : undefined;
  }

  /** Rank by distinct triples, counting each once per text even on repeated lines. */
  rank(lines: Reading[], k: number, search?: TieSearch): Candidate[] {
    const query = new Map<string, { draft: Reading; start: number }>();
    for (const draft of lines) {
      for (const [start, gram] of gramsOf(draft.signs, 3)) {
        if (!query.has(gram) && this.texts.has(gram)) query.set(gram, { draft, start });
      }
    }
    const scores = new Map<number, Pick<Candidate, "tid" | "score" | "shared">>();
    for (const gram of query.keys()) {
      const tids = this.texts.get(gram)!;
      const idf = Math.log(this.n / tids.length);
      for (const tid of tids) {
        const c = scores.get(tid) ?? { tid, score: 0, shared: 0 };
        c.score += idf;
        c.shared += 1;
        scores.set(tid, c);
      }
    }
    // Look up examples only for the displayed results. Common triples can
    // score many thousands of texts on a single draft.
    const byRarity = [...query.keys()].sort((a, b) => this.texts.get(a)!.length - this.texts.get(b)!.length);
    const ranked = [...scores.values()]
      .filter((c) => c.score > 0)
      .sort((a, b) => b.score - a.score || a.tid - b.tid);
    let topCount = 0;
    while (topCount < ranked.length && ranked[topCount]!.score === ranked[0]!.score) topCount++;
    const tiesPath = search && topCount > k ? this.tiesPath(byRarity, ranked.slice(0, topCount), search) : undefined;
    return ranked.slice(0, k)
      .map((c, i) => {
        const gram = byRarity.find((g) => this.texts.get(g)!.includes(c.tid))!;
        const shard = this.shards.find((s) => s.head.grams[gram])!;
        const { line } = shard.postings(gram).find((p) => p.tid === c.tid)!;
        const indexed = this.lines.get(c.tid)?.[line];
        if (!indexed) throw new ReleaseError(`Missing indexed line at ${c.tid}:${line}`);
        return { ...c, topCount, ...query.get(gram)!, indexed, frequency: this.texts.get(gram)!.length,
          ...(i === 0 && tiesPath ? { tiesPath } : {}) };
      });
  }
}
