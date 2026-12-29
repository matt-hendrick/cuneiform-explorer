// decode.beam_lines (src/cuneiform/reader/decode.py) and its witnesses (src/cuneiform/reader/ctc_witness.py), ported
// operation for operation, including the arithmetic types: under numpy 2 (NEP 50) a numpy float32 scalar combined with
// a Python float gives a float32 (the Python float first rounded to float32), so every CTC score the Python search
// keeps (blank and non-blank log-probs, which all add a float32 posterior) is a float32, its _lse is float32
// (max + float32(log(exp(a-m) + exp(b-m)))), and the ranking key and final score are float32 sums of that with the
// float32-rounded LM score; the LM score itself (alpha * log P + beta, summed along the prefix) is a double, as are
// the confidences (math.exp of a float32 posterior). Ranking keeps width entries, ties in insertion order
// (heapq.nsmallest = a stable sort); dicts keep insertion order (Map). The witness rules are ctc_witness's.

import type { SignLM } from "./signlm.ts";

const fround = Math.fround;
const NINF = -Infinity;
const exp = Math.exp, log = Math.log;

/** The beam's input: per frame the blank log-posterior and the classes above a prune threshold (sparse rows). */
export interface Frames {
  T: number;
  blank: ArrayLike<number>;     // [T] float32 values: log P(blank) per frame
  off: ArrayLike<number>;       // [T + 1]: frame t's entries are idx/val[off[t] .. off[t+1])
  idx: ArrayLike<number>;       // class ids >= 1, ascending within a frame
  val: ArrayLike<number>;       // their float32 log-posteriors
  prune: number;                // every class with log-posterior > prune is listed
}

/** Sparse frames of dense log-posteriors logp [T, V] (float32, C order), keeping the classes above PRUNE. */
export function framesFromDense(logp: Float32Array, T: number, V: number, prune = -8.0): Frames {
  const pr = fround(prune);
  const blank = new Float32Array(T), off = new Int32Array(T + 1);
  const idx: number[] = [], val: number[] = [];
  for (let t = 0; t < T; t++) {
    const o = t * V;
    blank[t] = logp[o];
    for (let k = 1; k < V; k++) {
      const v = logp[o + k];
      if (v > pr) { idx.push(k); val.push(v); }
    }
    off[t + 1] = idx.length;
  }
  return { T, blank, off, idx: Int32Array.from(idx), val: Float32Array.from(val), prune };
}

// ---- ctc_witness ------------------------------------------------------------------------------------------------
interface WitnessNode { c: number; t: number; p: Witness; }
type Witness = WitnessNode | null;

const conf = (w: Witness): number => (w !== null ? w.c : 0.0);
const live = (w: Witness, s: number): Witness => (s > NINF ? w : null);

function pick(wa: Witness, sa: number, wb: Witness, sb: number): Witness {
  if (sb === NINF) return wa;
  if (sa === NINF) return wb;
  const ca = conf(wa), cb = conf(wb);
  return cb > ca || (cb === ca && sb > sa) ? wb : wa;
}

class Entry {   // a beam entry under construction: [p_blank, p_nonblank, witnesses, the kept witnesses' contributions]
  a: number; b: number; wa: Witness; wb: Witness; ka: number; kb: number;
  constructor(a: number, b: number, wa: Witness, wb: Witness, ka: number, kb: number) {
    this.a = a; this.b = b; this.wa = wa; this.wb = wb; this.ka = ka; this.kb = kb;
  }
}

function merge(e: Entry, i: 0 | 1, w: Witness, s: number): void {
  if (s === NINF) return;
  const k = i === 0 ? e.ka : e.kb, wo = i === 0 ? e.wa : e.wb;
  if (k === NINF || conf(w) > conf(wo) || (conf(w) === conf(wo) && s > k)) {
    if (i === 0) { e.wa = w; e.ka = s; } else { e.wb = w; e.kb = s; }
  }
}

function collapse(e: Entry, wn: Witness, ep: number, t: number, s: number): void {
  if (wn !== null) merge(e, 1, ep > wn.c ? { c: ep, t, p: wn.p } : wn, s);
}

const emit = (ep: number, t: number, src: Witness, v: number): Witness => (v > NINF ? { c: ep, t, p: src } : null);

function report(w: Witness, n: number): [number[], (number | null)[]] {
  if (w === null) return [new Array(n).fill(0.0), new Array(n).fill(null)];
  const cs: number[] = [], ts: number[] = [];
  while (w !== null) { cs.push(w.c); ts.push(w.t); w = w.p; }
  if (cs.length !== n) throw new Error(`decode: a witness of ${cs.length} symbols for a prefix of ${n}`);
  cs.reverse(); ts.reverse();
  return [cs, ts];
}

// ---- float32 score arithmetic -------------------------------------------------------------------------------------
/** decode._lse on float32 scores (NEP 50 typing, see the module comment). */
function lse(a: number, b: number): number {
  if (a === NINF) return b;
  if (b === NINF) return a;
  const m = b > a ? b : a;
  return fround(m + fround(log(exp(fround(a - m)) + exp(fround(b - m)))));
}

// ---- the search ---------------------------------------------------------------------------------------------------
class Node {   // decode._Node: a trie node per prefix (h: the LM history as LM ids; hkey: its cache key)
  par: Node | null; sym: string | null; lm: number; h: number[]; hkey: string;
  kids: Map<string, Node> | null = null;
  constructor(par: Node | null, sym: string | null, lm: number, h: number[], hkey: string) {
    this.par = par; this.sym = sym; this.lm = lm; this.h = h; this.hkey = hkey;
  }
}

interface State { pb: number; pnb: number; wb: Witness; wn: Witness; }

export interface BeamOptions {
  alpha: number;            // LM weight (LM_ALPHA)
  beta: number;             // insertion bonus per sign (LM_BETA)
  blankPenalty: number;     // nats subtracted from log P(blank) on non-skipped frames (LM_BLANK)
  width?: number;           // 16
  prune?: number;           // -8.0
  nl?: string;              // "<nl>"
  blankSkip?: number;       // -0.001
}

export interface Sign { sign: string; conf: number; t: number | null; }
export interface BeamResult { lines: Sign[][]; score: number; }

interface Search { final: [number, Node][]; wit: Map<Node, Witness>; nl: string; }

function search(fr: Frames, itos: readonly string[], lm: SignLM | null, o: BeamOptions): Search {
  const { alpha, beta, blankPenalty } = o;
  const width = o.width ?? 16, prune = o.prune ?? -8.0, nl = o.nl ?? "<nl>", blankSkip = o.blankSkip ?? -0.001;
  if (!Number.isFinite(alpha) || !Number.isFinite(beta) || !Number.isFinite(blankPenalty)) {
    throw new Error("beamLines: alpha, beta and blankPenalty are required numbers (no defaults)");
  }
  if (prune < fr.prune) throw new Error(`beamLines: prune ${prune} below the frames' threshold ${fr.prune}`);
  const pr = fround(prune), bskip = fround(blankSkip), bpen = fround(blankPenalty);
  const nlId = itos.indexOf(nl);
  const useLm = lm !== null;
  // LM ids of the vocabulary, and the cached lookups (SignLM.lp is a pure function of the last n-1 history entries)
  const keep = lm ? Math.max(lm.n - 1, 1) : 0;
  const lmIds = lm ? itos.map((s) => lm.id(s)) : [];
  const BOS = lm ? lm.id("<s>") : -1, EOS = lm ? lm.id("</s>") : -1;
  const cache = new Map<string, Map<number, number>>();
  const lmlp = (node: Node, w: number): number => {
    let c = cache.get(node.hkey);
    if (c === undefined) { c = new Map(); cache.set(node.hkey, c); }
    let v = c.get(w);
    if (v === undefined) { v = (lm as SignLM).lp(node.h, w); c.set(w, v); }
    return v;
  };
  const history = (h: number[], k: number): number[] => {   // decode._history (cross_line False: SignLM has none)
    if (k === nlId) return [BOS];
    const g = h.concat([lmIds[k]]);
    return g.length > keep ? g.slice(g.length - keep) : g;
  };
  const root = new Node(null, null, 0.0, [BOS], String(BOS));
  let beams = new Map<Node, State>([[root, { pb: 0.0, pnb: NINF, wb: null, wn: null }]]);
  for (let t = 0; t < fr.T; t++) {
    const r0 = fr.blank[t];
    if (r0 > bskip) {                       // near-certain blank: only blank extensions
      const nb2 = new Map<Node, State>();
      for (const [pre, s] of beams) {
        nb2.set(pre, { pb: fround(lse(s.pb, s.pnb) + r0), pnb: NINF, wb: pick(s.wb, s.pb, s.wn, s.pnb), wn: null });
      }
      beams = nb2;
      continue;
    }
    const b0 = blankPenalty ? fround(r0 - bpen) : r0;
    const cks: number[] = [], cps: number[] = [];
    for (let j = fr.off[t]; j < fr.off[t + 1]; j++) {
      if (fr.val[j] > pr) { cks.push(fr.idx[j]); cps.push(fr.val[j]); }
    }
    const nb = new Map<Node, Entry>();
    for (const [pre, st] of beams) {
      const { pb, pnb, wb, wn } = st;
      const tot = lse(pb, pnb);
      const wt = pick(wb, pb, wn, pnb);
      const x = fround(tot + b0);
      let e = nb.get(pre);
      if (e === undefined) {
        e = new Entry(x, NINF, live(wt, x), null, x, NINF);
        nb.set(pre, e);
      } else {
        e.a = lse(e.a, x);
        merge(e, 0, wt, x);
      }
      const last = pre.sym;
      let kids = pre.kids;
      if (kids === null) { kids = new Map(); pre.kids = kids; }
      for (let j = 0; j < cks.length; j++) {
        const k = cks[j], s = itos[k], p = cps[j];
        let child = kids.get(s);
        const ep = exp(p);
        let v: number, wv: Witness;
        if (s === last) {
          const y = fround(pnb + p);
          e.b = lse(e.b, y);                 // the repeat collapses into the last symbol's run
          collapse(e, wn, ep, t, y);
          v = fround(pb + p);                // the child: after a blank
          wv = emit(ep, t, wb, v);
        } else {
          v = fround(tot + p);
          wv = emit(ep, t, wt, v);
        }
        if (child === undefined) {
          let cl: number;
          if (k === nlId) {
            const l = useLm ? lmlp(pre, EOS) : 0.0;
            cl = pre.lm + alpha * l;
          } else {
            const l = useLm ? lmlp(pre, lmIds[k]) : 0.0;
            cl = pre.lm + alpha * l + beta;
          }
          const h = useLm ? history(pre.h, k) : pre.h;
          child = new Node(pre, s, cl, h, h.join(","));
          kids.set(s, child);
          nb.set(child, new Entry(NINF, v, null, wv, NINF, v));
        } else {
          const e2 = nb.get(child);
          if (e2 === undefined) {
            nb.set(child, new Entry(NINF, v, null, wv, NINF, v));
          } else {
            e2.b = lse(e2.b, v);
            merge(e2, 1, wv, v);
          }
        }
      }
    }
    // key: -(float32(_lse(pb, pnb) + float32(node.lm))); keep the width smallest, ties in insertion order
    const items: { n: Node; e: Entry; key: number }[] = [];
    for (const [n, e] of nb) items.push({ n, e, key: -fround(lse(e.a, e.b) + fround(n.lm)) });
    items.sort((p, q) => (p.key < q.key ? -1 : p.key > q.key ? 1 : 0));
    beams = new Map();
    for (let i = 0; i < Math.min(width, items.length); i++) {
      const { n, e } = items[i];
      beams.set(n, { pb: e.a, pnb: e.b, wb: e.wa, wn: e.wb });
    }
  }
  const final: [number, Node][] = [];
  const wit = new Map<Node, Witness>();
  for (const [pre, { pb, pnb, wb, wn }] of beams) {
    const lEnd = useLm && pre.par !== null && pre.sym !== nl ? alpha * lmlp(pre, EOS) : 0.0;
    final.push([fround(fround(lse(pb, pnb) + fround(pre.lm)) + fround(lEnd)), pre]);
    wit.set(pre, pick(wb, pb, wn, pnb));
  }
  if (final.length === 0) final.push([0.0, root]);
  return { final, wit, nl };
}

function symbols(node: Node): string[] {
  const syms: string[] = [];
  for (let n: Node = node; n.par !== null; n = n.par) syms.push(n.sym as string);
  return syms.reverse();
}

function toLines(node: Node, wit: Map<Node, Witness>, nl: string): Sign[][] {
  const seq = symbols(node);
  const [cs, ts] = report(wit.get(node) ?? null, seq.length);
  const lines: Sign[][] = [];
  let cur: Sign[] = [];
  seq.forEach((s, i) => {
    if (s === nl) { lines.push(cur); cur = []; } else cur.push({ sign: s, conf: cs[i], t: ts[i] });
  });
  lines.push(cur);
  return lines;
}

/** decode.beam_lines(logp, itos, lm, alpha, beta, width, prune, nl, blank_skip, with_t=True, blank_penalty): the best
 * decode as lines of {sign, conf, t}, and its final score (which Python computes but does not return). */
export function beamLines(fr: Frames, itos: readonly string[], lm: SignLM | null, o: BeamOptions): BeamResult {
  const { final, wit, nl } = search(fr, itos, lm, o);
  let best = final[0][1], bs = NINF;
  let found = false;
  for (const [sc, pre] of final) {             // first maximum (ties keep beam order)
    if (sc > bs) { best = pre; bs = sc; found = true; }
  }
  if (!found) {                                 // every entry -inf: Python's best stays the root
    let root = best; while (root.par !== null) root = root.par;
    return { lines: toLines(root, wit, nl), score: NINF };
  }
  return { lines: toLines(best, wit, nl), score: bs };
}

/** decode.beam_lines(..., nbest=N): up to N (lines of signs, score) from the final beam, best first. */
export function beamLinesNBest(fr: Frames, itos: readonly string[], lm: SignLM | null, o: BeamOptions,
                               nbest: number): { lines: string[][]; score: number }[] {
  const { final, wit, nl } = search(fr, itos, lm, o);
  const order = final.map((x, i) => ({ x, i }));
  order.sort((a, b) => (b.x[0] > a.x[0] ? 1 : b.x[0] < a.x[0] ? -1 : a.i - b.i));
  return order.slice(0, nbest).map(({ x: [sc, pre] }) => ({
    lines: toLines(pre, wit, nl).map((ln) => ln.map((s) => s.sign)), score: sc }));
}
