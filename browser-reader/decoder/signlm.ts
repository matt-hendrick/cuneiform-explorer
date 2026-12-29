// decode.SignLM (src/cuneiform/reader/decode.py, class SignLM): the stupid-backoff sign n-gram LM every period of
// release 1.0 ships (cuneiform-reader-1.0-sign-model-<period>.pkl, all SignLM, n = 4). Read from the shipped file as
// it is (pickle.ts); only what lp() reads is kept: n, V, total and the n-gram counts (not the "lines" table).
//
// Counts are stored per order in sorted typed arrays: each n-gram's token ids packed into one integer-valued double
// (13 bits per token, at most 4 tokens: 52 bits), looked up by binary search. lp() is SignLM.lp operation for
// operation in double precision.

import { PyDict, PyTuple, readPickle } from "./pickle.ts";

const BITS = 8192;          // 2^13 token ids per slot
const LOG04 = Math.log(0.4);

interface Order { keys: Float64Array; counts: Float64Array; }

export class SignLM {
  readonly n: number;
  readonly V: number;
  readonly total: number;
  /** token -> id, every token of the unigram table (<s> and </s> included) */
  readonly ids: Map<string, number>;
  private readonly orders: Order[];   // orders[k]: the k-grams

  private constructor(n: number, V: number, total: number, ids: Map<string, number>, orders: Order[]) {
    this.n = n; this.V = V; this.total = total; this.ids = ids; this.orders = orders;
  }

  /** The LM in a shipped sign-model .pkl (cuneiform.plainstate, class SignLM). Any other class stops. */
  static fromPickle(buf: Uint8Array): SignLM {
    const d = readPickle(buf);
    if (!(d instanceof PyDict) || d.get("format") !== "cuneiform-object") throw new Error("not a cuneiform-object file");
    if (d.get("version") !== 1) throw new Error(`cuneiform-object version ${String(d.get("version"))}: reads 1`);
    if (d.get("class") !== "SignLM") {
      throw new Error(`a saved ${String(d.get("class"))}: this port reads SignLM (the class release 1.0 ships); ` +
        "SignLMKN / MixLM are not ported");
    }
    const st = d.get("state") as PyDict;
    const n = st.get("n") as number, V = st.get("V") as number, total = st.get("total") as number;
    const ng = st.get("ng") as unknown[];
    if (!Number.isInteger(n) || n < 1 || n > 4 || ng.length !== n + 1) throw new Error(`SignLM n=${n}: reads n <= 4`);
    const table = (k: number): PyDict => {
      const c = ng[k] as PyDict;
      if (!(c instanceof PyDict) || c.get("__plainstate__") !== "Counter") throw new Error(`ng[${k}] is not a Counter`);
      return c.get("items") as PyDict;
    };
    const ids = new Map<string, number>();
    const uni = table(1);
    for (const key of uni.keys) {
      const w = (key as PyTuple)[0] as string;
      if (!ids.has(w)) ids.set(w, ids.size);
    }
    if (ids.size >= BITS) throw new Error(`SignLM vocabulary ${ids.size} >= ${BITS}: the packed keys need fewer`);
    const orders: Order[] = [{ keys: new Float64Array(0), counts: new Float64Array(0) }];
    for (let k = 1; k <= n; k++) {
      const t = table(k);
      const m = t.keys.length;
      const keys = new Float64Array(m), counts = new Float64Array(m);
      for (let i = 0; i < m; i++) {
        const g = t.keys[i] as PyTuple;
        if (!(g instanceof PyTuple) || g.length !== k) throw new Error(`ng[${k}] holds a key that is not a ${k}-tuple`);
        let key = 0;
        for (const w of g) {
          const id = ids.get(w as string);
          if (id === undefined) throw new Error(`ng[${k}] token ${String(w)} missing from the unigrams`);
          key = key * BITS + id;
        }
        keys[i] = key;
        const c = t.values[i];
        if (typeof c !== "number" || !Number.isSafeInteger(c)) throw new Error(`ng[${k}] count ${String(c)}`);
        counts[i] = c;
      }
      const idx = new Uint32Array(m);
      for (let i = 0; i < m; i++) idx[i] = i;
      idx.sort((a, b) => keys[a] - keys[b]);
      const sk = new Float64Array(m), sc = new Float64Array(m);
      for (let i = 0; i < m; i++) {
        sk[i] = keys[idx[i]]; sc[i] = counts[idx[i]];
        if (i > 0 && sk[i] === sk[i - 1]) throw new Error(`ng[${k}]: a duplicate key`);
      }
      orders.push({ keys: sk, counts: sc });
    }
    return new SignLM(n, V, total, ids, orders);
  }

  /** The LM id of a token, -1 outside its vocabulary (every such token is counted 0, as SignLM's dict lookups do). */
  id(tok: string): number { return this.ids.get(tok) ?? -1; }

  /** The count of the n-gram g[s .. e) (LM ids; a -1 id: 0). */
  count(g: readonly number[], s: number, e: number): number {
    let key = 0;
    for (let i = s; i < e; i++) {
      if (g[i] < 0) return 0;
      key = key * BITS + g[i];
    }
    const { keys, counts } = this.orders[e - s];
    let lo = 0, hi = keys.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const v = keys[mid];
      if (v === key) return counts[mid];
      if (v < key) lo = mid + 1; else hi = mid - 1;
    }
    return 0;
  }

  /** SignLM.lp: natural-log stupid backoff P(w | hist), hist and w as LM ids. */
  lp(hist: readonly number[], w: number): number {
    const g = hist.concat([w]);
    let s = Math.max(0, g.length - this.n);
    const e = g.length;
    let pen = 0.0;
    while (e - s > 1) {
      const c = this.count(g, s, e);
      const h = this.count(g, s, e - 1);
      if (c && h) return pen + Math.log(c / h);
      pen += LOG04;
      s += 1;
    }
    return pen + Math.log((this.count(g, s, e) + 0.1) / (this.total + 0.1 * this.V));
  }

  /** Bytes held by the count tables (keys and counts, 16 per n-gram). */
  tableBytes(): number {
    return this.orders.reduce((a, o) => a + o.keys.byteLength + o.counts.byteLength, 0);
  }
}
