// "Similar edited texts": the edited texts of the release ranked against a draft by the sign 3-grams they share,
// each shared gram weighted by its idf over the edited texts, log(N / df), as the release builder measured the ranking
// alongside the release. A ranking only: a score cannot say whether the draft has
// an edition at all, so the site shows candidates, never a match.
import { gramsOf, type Shard } from "./shards";

export interface Candidate {
  tid: number;
  score: number;
  shared: number;
}

export class GramPool {
  private readonly texts = new Map<string, number[]>();
  readonly n: number;

  /** SHARDS: the 3-gram shards; EDITED: the tids of the edited texts (the pool; drafts' postings are skipped). */
  constructor(shards: Iterable<Shard>, edited: ReadonlySet<number>) {
    for (const shard of shards) {
      for (const gram of Object.keys(shard.head.grams)) {
        const tids = new Set<number>();
        for (const p of shard.postings(gram)) if (edited.has(p.tid)) tids.add(p.tid);
        if (tids.size) this.texts.set(gram, [...tids]);
      }
    }
    this.n = edited.size;
  }

  /** The K best-scoring edited texts for a draft of LINES (sign names per line); texts scoring 0 are left out. */
  rank(lines: readonly (readonly string[])[], k: number): Candidate[] {
    const query = new Set(lines.flatMap((signs) => gramsOf(signs, 3).map(([, g]) => g)));
    const scores = new Map<number, Candidate>();
    for (const gram of query) {
      const tids = this.texts.get(gram);
      if (!tids) continue;
      const idf = Math.log(this.n / tids.length);
      for (const tid of tids) {
        const c = scores.get(tid) ?? { tid, score: 0, shared: 0 };
        c.score += idf;
        c.shared += 1;
        scores.set(tid, c);
      }
    }
    return [...scores.values()]
      .filter((c) => c.score > 0)
      .sort((a, b) => b.score - a.score || a.tid - b.tid)
      .slice(0, k);
  }
}
