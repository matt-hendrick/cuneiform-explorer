"""CTC decoding with a sign-level n-gram LM (and optional formula-attestation rescoring).

SignLM is trained on OSL sign-name sequences of complete lines from the Ur III admin corpus,
excluding evaluation tablets. Prefix beam search follows Hannun et al. (2014):
score = log P_ctc + alpha * log P_lm + beta * len.
"""

from __future__ import annotations

import heapq
import math
import sys
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any, Protocol, Self, cast

import numpy as np

from cuneiform import atf as A
from cuneiform import corpus as C
from cuneiform import plainstate as PS
from cuneiform.reader import ctc_witness as W

if TYPE_CHECKING:
    from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    Row = tuple[str, str, list[str], bool]      # lm_text_lines: (pid, surface, visible signs, complete)


class LanguageModel(Protocol):
    """What the beam searches ask of an LM: the natural-log P(w | hist). SignLM, SignLMKN and MixLM (MARKOV_LMS, whose
    lookups beam_lines caches) and any other object with this method (tests' recorders, an uncached wrapper)."""

    def lp(self, hist: tuple[str, ...], w: str, /) -> float: ...


class SignLM:
    excluded: list[str]          # set by the builder (scripts/recog/build_signlm.py): the ids left out
    build: dict                  # ... and its recipe, so a rebuild needs no archaeology

    def __init__(self, n: int = 3) -> None:
        self.n = n
        self.ng = [Counter() for _ in range(n + 1)]
        self.lines = Counter()
        self.V = 1

    def fit(self, pids: Iterable[str], texts: Mapping[str, str] | None = None,
            drop: Mapping[str, Container[tuple[str, ...]]] | None = None,
            log: dict[str, dict[str, int]] | None = None, *, gold_parse: str) -> Self:
        """pids: the texts read, exclusions already left out (build_signlm.py). texts: {pid: C-ATF} to read instead of
        the CDLI corpus (e.g. eBL fragments; build_signlm.py --texts). drop:
        {pid: sign 4-grams} whose lines of the pid are left out, LOG what was (lm_text_lines; the frozen sets'
        relatives, I-474). gold_parse: the parse the lines are read under (lm_text_lines; the builder records it)."""
        self.cdli_snapshot = C.snapshot_name()   # the corpus snapshot read (texts= adds to or replaces it; I-211)
        return self.fit_rows(lm_text_lines(pids, texts, drop, log, gold_parse=gold_parse))

    def fit_rows(self, rows: Iterable[Row]) -> Self:
        """Fit on lm_text_lines rows (pid, surface, visible signs, complete), in order: fit()'s counting, for rows a
        caller has filtered (87913c091f:scripts/studies/i474_lm_minus_relatives.py: a recorded LM's rows less some lines)."""
        vocab = set()
        for _p, _sf, s, complete in rows:
            if complete:
                self.lines[tuple(s)] += 1
            seq = ["<s>"] + s + ["</s>"]
            vocab.update(seq)
            for k in range(1, self.n + 1):
                for i in range(len(seq) - k + 1):
                    self.ng[k][tuple(seq[i:i + k])] += 1
        self.V = len(vocab)
        self.total = sum(self.ng[1].values())
        return self

    def lp(self, hist: tuple[str, ...], w: str) -> float:
        """natural-log stupid backoff P(w | hist)."""
        pen = 0.0
        g = (hist + (w,))[-self.n:]
        while len(g) > 1:
            c = self.ng[len(g)].get(g, 0)
            h = self.ng[len(g) - 1].get(g[:-1], 0)
            if c and h:
                return pen + math.log(c / h)
            pen += math.log(0.4)
            g = g[1:]
        return pen + math.log((self.ng[1].get(g, 0) + 0.1) / (self.total + 0.1 * self.V))

    def save(self, path: str | Path) -> None:
        """Write the LM to PATH as plain data (plainstate; IDEAS I-417)."""
        PS.save(self, path, LM_CLASSES)

    @staticmethod
    def load(path: str | Path) -> Any:
        """The LM at PATH, whichever class it is (SignLM, SignLMKN or MixLM): load_lm."""
        return load_lm(path)


# ---- sign LM v4 (IDEAS I-360): interpolated modified Kneser-Ney, and a linear mixture of such LMs ----------------------
UNK = "<unk>"   # the class of every sign outside an LM's vocabulary (scored as one token, as SignLM's floor is)


def lm_text_lines(pids: Iterable[str], texts: Mapping[str, str] | None = None,
                  drop: Mapping[str, Container[tuple[str, ...]]] | None = None,
                  log: dict[str, dict[str, int]] | None = None, *, gold_parse: str) -> Iterator[Row]:
    """(pid, surface, visible signs, complete) of every line SignLM.fit reads, in its order and with its filter: the
    visible signs that are not "x", lines with none skipped; complete = no sign of the line was left out. TEXTS as in
    SignLM.fit (None: the CDLI corpus). A pid listed twice is read twice, as SignLM.fit reads it. DROP {pid: sign 4-grams}
    (cuneiform.textoverlap, across the text's line breaks): the pid's lines they touch are left out; a listed pid whose
    parse here holds none of its 4-grams (another snapshot's or source's edition of the text) is left out WHOLE, so the
    filter never silently keeps a relative (IDEAS I-474 v3). LOG {pid: {"lines", "dropped", "whole"}} records each
    listed pid read (lm.build's frozen_relatives record). GOLD_PARSE: the gold parse version the texts are read under
    (atf.GOLD_PARSES; no default, IDEAS I-524: an LM's signs must match its reader's targets, so the builder records it
    in lm.build "gold_parse" and a rebuild reads the recorded one, lmbuild.lm_gold_parse)."""
    from cuneiform import textoverlap as TO
    opts = A.gold_parse_options(gold_parse)          # an unknown version stops
    tx = C.texts() if texts is None else texts
    for p in pids:
        if p not in tx:
            continue
        rows = []
        for L in A.parse(tx[p], p, **opts).lines:
            s = [sys.intern(x.sign) for x in L.signs if x.visible and x.reading != "x"]   # interned: one object
            if s:                                                                          # per sign name
                rows.append((p, L.surface, s, len(s) == len(L.signs)))
        cut: set[int] = set()
        if drop is not None and p in drop:
            cut = TO.dropped([r[2] for r in rows], drop[p])
            whole = not cut
            if whole:
                cut = set(range(len(rows)))
            if log is not None:
                log[p] = {"lines": len(rows), "dropped": len(cut), "whole": int(whole)}
        yield from (r for i, r in enumerate(rows) if i not in cut)


def lm_sequences(rows: Iterable[Row], cross_line: bool = False) -> Iterator[list[str]]:
    """The token sequences an LM is fitted on, from lm_text_lines rows. Per line (SignLM's): <s> signs </s>. Cross-line:
    one sequence per surface of a text (consecutive rows of one pid and surface), its lines joined by </s>:
    <s> line1 </s> line2 </s> ... </s>, so a line's first signs have the previous line as context; beam_lines then
    carries the history across a line break (</s> appended) instead of restarting it."""
    if not cross_line:
        for _p, _sf, s, _c in rows:
            yield ["<s>"] + s + ["</s>"]
        return
    cur: list[str] = []                 # falsy, as no surface yet
    key = None
    for p, sf, s, _c in rows:
        if (p, sf) != key:
            if cur:
                yield cur
            cur, key = ["<s>"], (p, sf)
        cur += s + ["</s>"]
    if cur:
        yield cur


def kn_discounts(counts: Iterable[int]) -> tuple[float, float, float]:
    """Chen and Goodman's modified Kneser-Ney discounts (D1, D2, D3+) of one order from its counts (an iterable of the
    n-grams' counts): Y = n1 / (n1 + 2 n2), D1 = 1 - 2Y n2/n1, D2 = 2 - 3Y n3/n2, D3+ = 3 - 4Y n4/n3, n_r the number
    of n-grams with count r. Too few distinct counts to estimate them (an n_r of 0, or a discount outside (0, r]) stops:
    no silent default (rule 4); give the discounts explicitly instead."""
    nr = Counter(c for c in counts if c <= 4)
    n1, n2, n3, n4 = (nr.get(r, 0) for r in (1, 2, 3, 4))
    if not (n1 and n2 and n3 and n4):
        raise ValueError(f"modified Kneser-Ney discounts need n1..n4 > 0, got {n1, n2, n3, n4}: give discounts=")
    y = n1 / (n1 + 2 * n2)
    d = (1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3)
    if not all(0 < x <= r for x, r in zip(d, (1, 2, 3))):
        raise ValueError(f"modified Kneser-Ney discounts {d} out of range (n1..n4 {n1, n2, n3, n4}): give discounts=")
    return d


class SignLMKN:
    """Interpolated modified Kneser-Ney sign n-gram LM (Chen and Goodman 1998, TR-10-98 §3.3/§4.1.6), the v4 sign LM
    (IDEAS I-360). The same inputs and line filter as SignLM (lm_text_lines); a normalised distribution over its
    vocabulary (every token seen after <s>, </s> included) plus UNK:
        p_k(w | h) = max(c_k(hw) - D_k(c_k(hw)), 0) / S_k(h) + gamma_k(h) p_{k-1}(w | h'),
        gamma_k(h) = (D_k1 N1(h.) + D_k2 N2(h.) + D_k3+ N3+(h.)) / S_k(h),   p_0(w) = 1 / |vocabulary + UNK|,
    h' = h less its first token, S_k(h) = sum_w c_k(hw), N_r(h.) = the number of w with c_k(hw) = r (3+: >= 3); a
    context h with S_k(h) = 0 gives p_k = p_{k-1}. c_n is the raw count at the top order; below it, c_k is the
    continuation count (the number of distinct tokens seen before the k-gram), except for k-grams that begin with <s>,
    which nothing can precede: those keep their raw counts (as SRILM and KenLM do). <s> is never predicted.
    cross_line: fitted on surfaces whose lines are joined by </s> (lm_sequences); beam_lines then carries the history
    across line breaks. vocab: extra tokens for the base distribution (a mixture's components share one vocabulary,
    so their mixture is normalised too). lp(hist, w) reads only the last n-1 entries of hist, as SignLM.lp."""

    lm_type = "kn"
    excluded: list[str]          # set by the builder (47d20b1226:scripts/recog/build_signlm_v4.py), as on SignLM
    build: dict[str, Any]
    cdli_snapshot: str           # the corpus snapshot of the rows fitted, set by the builder
    A: list[dict[tuple[str, ...], float]]       # by order: A[k][hw], the discounted relative count of hw (fit_sequences)
    G: list[dict[tuple[str, ...], float]]       # by order: G[k][h], gamma_k(h)

    def __init__(self, n: int = 4, cross_line: bool = False) -> None:
        self.n = n
        self.cross_line = cross_line
        self.lines = Counter()

    def fit_rows(self, rows: Iterable[Row], vocab: Iterable[str] = (),
                 discounts: Mapping[int, Sequence[float]] | None = None) -> Self:
        """Fit on lm_text_lines rows (the complete-line table as SignLM's, the sequences by lm_sequences)."""
        def tap() -> Iterator[Row]:
            for r in rows:
                if r[3]:
                    self.lines[tuple(r[2])] += 1
                yield r
        return self.fit_sequences(lm_sequences(tap(), self.cross_line), vocab=vocab, discounts=discounts)

    def fit_sequences(self, seqs: Iterable[list[str]], vocab: Iterable[str] = (),
                      discounts: Mapping[int, Sequence[float]] | None = None) -> Self:
        """Fit on token sequences (each starting with <s>); the counting and smoothing of fit()."""
        n = self.n
        raw: dict[int, Counter[tuple[str, ...]]] = {k: Counter() for k in range(1, n + 1)}      # by order
        for given in seqs:
            seq = [sys.intern(t) for t in given]
            L = len(seq)
            for k in range(1, n + 1):
                rk = raw[k]
                for i in range(L - k + 1):
                    rk[tuple(seq[i:i + k])] += 1
        # the counts each order's distribution uses: raw at the top order; below, continuation counts, except for
        # the k-grams that begin with <s>
        cnt: dict[int, dict[tuple[str, ...], int]] = {n: raw[n]}
        for k in range(n - 1, 0, -1):
            cont = Counter()
            for g in raw[k + 1]:
                cont[g[1:]] += 1
            cnt[k] = {g: (c if g[0] == "<s>" else cont[g]) for g, c in raw[k].items()}
            del raw[k + 1]
        del raw
        cnt[1].pop(("<s>",), None)                  # <s> is never predicted
        self.seen = frozenset(g[0] for g in cnt[1])
        self.set_vocab(vocab)
        self.total = sum(cnt[1].values())
        self.discounts = {}
        # orders count from 1: A[0] and G[0] are empty and never read (LMs written before 2026-12-05 hold None there)
        self.A = [{} for _ in range(n + 1)]         # A[k][hw]: the discounted relative count of hw at order k
        self.G = [{} for _ in range(n + 1)]         # G[k][h]: gamma_k(h), for every context h seen at order k
        for k in range(1, n + 1):
            d = (discounts or {}).get(k) or kn_discounts(cnt[k].values())
            self.discounts[k] = tuple(float(x) for x in d)
            S, N = defaultdict(int), defaultdict(lambda: [0, 0, 0])
            for g, c in cnt[k].items():
                h = g[:-1]
                S[h] += c
                N[h][min(c, 3) - 1] += 1
            G = {h: (d[0] * N[h][0] + d[1] * N[h][1] + d[2] * N[h][2]) / s for h, s in S.items()}
            self.A[k] = {g: max(c - d[min(c, 3) - 1], 0.0) / S[g[:-1]] for g, c in cnt[k].items()}
            self.G[k] = G
            del cnt[k]
        return self

    def set_vocab(self, vocab: Iterable[str] = ()) -> Self:
        """The vocabulary of the base distribution: the tokens seen plus VOCAB (a mixture's shared one). Only p0
        depends on it, so a fitted LM's vocabulary can be widened and it stays normalised."""
        self.vocab = (self.seen | frozenset(vocab)) - {"<s>", UNK}
        self.V = len(self.vocab)
        self.p0 = 1.0 / (self.V + 1)                # + UNK
        return self

    def p(self, hist: tuple[str, ...], w: str) -> float:
        """P(w | hist), w outside the vocabulary scored as UNK."""
        n = self.n
        h = tuple(hist)[-(n - 1):] if n > 1 else ()
        A, G = self.A, self.G
        p = self.p0
        for k in range(1, n + 1):
            if k - 1 > len(h):
                break
            ctx = h[len(h) - (k - 1):] if k > 1 else ()
            g = G[k].get(ctx)
            if g is None:                           # unseen context: so is every longer one
                break
            p = A[k].get(ctx + (w,), 0.0) + g * p
        return p

    def lp(self, hist: tuple[str, ...], w: str) -> float:
        """natural-log P(w | hist)."""
        return math.log(self.p(hist, w))

    def save(self, path: str | Path) -> None:
        """Write the LM to PATH as plain data (plainstate; IDEAS I-417)."""
        PS.save(self, path, LM_CLASSES)

    @staticmethod
    def load(path: str | Path) -> Any:
        """The LM at PATH, whichever class it is (SignLM, SignLMKN or MixLM): load_lm."""
        return load_lm(path)


class MixLM:
    """A linear mixture of sign LMs sharing one vocabulary (IDEAS I-360: the MB LM with the OB and NB ones):
    P(w | h) = sum_c weights[c] P_c(w | h). Components are SignLMKN fitted with the same vocab= (so each, and the
    mixture, is normalised over it plus UNK); weights sum to 1 (fitted by EM on held-out training text, never val).
    excluded / build are set by the builder (47d20b1226:scripts/recog/build_signlm_v4.py) so the LM guard checks the mixture as
    one LM: an id counts as excluded only if every component whose source pool holds it excludes it."""

    lm_type = "mix"
    excluded: list[str]          # set by the builder (47d20b1226:scripts/recog/build_signlm_v4.py), as on SignLM
    cdli_snapshot: str
    build: dict[str, Any]

    def __init__(self, components: Sequence[SignLMKN], weights: Sequence[float], names: Iterable[str] | None = None
                 ) -> None:
        if len(components) != len(weights) or abs(sum(weights) - 1) > 1e-9 or min(weights) < 0:
            raise ValueError(f"mixture weights {weights} must be >= 0, sum to 1 and match the components")
        vs = {frozenset(c.vocab) for c in components}
        if len(vs) != 1:
            raise ValueError("mixture components must share one vocabulary (fit them with the same vocab=)")
        if len({bool(getattr(c, "cross_line", False)) for c in components}) != 1:
            raise ValueError("mixture components must all be cross-line or all not")
        self.components, self.weights = list(components), [float(x) for x in weights]
        self.names = list(names or [f"c{i}" for i in range(len(components))])
        self.n = max(c.n for c in components)
        self.cross_line = bool(getattr(components[0], "cross_line", False))
        self.vocab = components[0].vocab
        self.V = len(self.vocab)
        self.lines = sum((Counter(c.lines) for c in components), Counter())   # the near-copy study reads it

    def p(self, hist: tuple[str, ...], w: str) -> float:
        return sum(lam * c.p(hist, w) for lam, c in zip(self.weights, self.components))

    def lp(self, hist: tuple[str, ...], w: str) -> float:
        return math.log(self.p(hist, w))

    def save(self, path: str | Path) -> None:
        """Write the LM to PATH as plain data (plainstate; IDEAS I-417)."""
        PS.save(self, path, LM_CLASSES)

    @staticmethod
    def load(path: str | Path) -> Any:
        """The LM at PATH, whichever class it is (SignLM, SignLMKN or MixLM): load_lm."""
        return load_lm(path)


MARKOV_LMS = (SignLM, SignLMKN, MixLM)   # lp a pure function of (the last n-1 history entries, w): beam_lines caches it
LM_CLASSES = {c.__name__: c for c in MARKOV_LMS}   # the classes an LM file holds, by name (plainstate)


def load_lm(path: str | Path) -> Any:   # SignLM, SignLMKN or MixLM: callers read the class's own fields
    """The sign LM saved at PATH: the one reader of LM files (IDEAS I-417, cut C6). Reads the plain-data format and the
    pickles written before it (their classes looked up by name, so a moved class still reads them; the files are read
    as they are, their SHA-1s untouched)."""
    return PS.load(path, LM_CLASSES)


def lm_kind(lm: object) -> str:
    """The recorded LM type: "stupid-backoff" (SignLM, v3 and older), "kn" (SignLMKN), "mix" (MixLM)."""
    return getattr(lm, "lm_type", None) or ("stupid-backoff" if type(lm) is SignLM else type(lm).__name__)


def _lse(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def beam(logp: np.ndarray, itos: list[str], lm: LanguageModel | None, alpha: float = 0.5, beta: float = 1.0,
         width: int = 16, prune: float = -8.0, nbest: int = 5) -> list[tuple[list[str], float, list[float]]]:
    """logp: [T, V] natural-log CTC posteriors (index 0 = blank), one line (the line reader, recog_infer.py).
    Returns n-best [(signs, score, per-sign confidence)]. Each sign's confidence is that of one legal CTC path of the
    prefix (its witness, reader.ctc_witness, I-604: the most confident frame of the sign's run on that path), never
    a snapshot of another path's; an entry of score -inf (no CTC path makes it) reports confidence 0 per sign.
    Witnesses never enter the scores."""
    T, V = logp.shape
    ninf = -math.inf
    # prefix -> (p_blank, p_nonblank, their witnesses); keep LM score separately
    beams: dict[tuple[str, ...], tuple[float, float, W.Witness, W.Witness]] = {(): (0.0, ninf, None, None)}
    lmscore: dict[tuple[str, ...], float] = {(): 0.0}
    for t in range(T):
        row = logp[t]
        cand = [k for k in range(1, V) if row[k] > prune]
        nb: defaultdict[tuple[str, ...], list[Any]] = defaultdict(lambda: [ninf, ninf, None, None, ninf, ninf])
        for pre, (pb, pnb, wb, wn) in beams.items():
            tot = _lse(pb, pnb)
            wt = W.pick(wb, pb, wn, pnb)            # the witness of tot
            # blank
            e = nb[pre]; e[0] = _lse(e[0], tot + row[0])
            W.merge(e, 0, wt, tot + row[0])
            last = pre[-1] if pre else None
            for k in cand:
                s = itos[k]
                p = row[k]
                ep = math.exp(p)
                if s == last:
                    # repeat collapses unless separated by blank
                    e = nb[pre]; e[1] = _lse(e[1], pnb + p)
                    W.collapse(e, wn, ep, t, pnb + p)
                    newp = pre + (s,)
                    e2 = nb[newp]; e2[1] = _lse(e2[1], pb + p)
                    W.merge(e2, 1, W.emit(ep, t, wb, pb + p), pb + p)
                else:
                    newp = pre + (s,)
                    e2 = nb[newp]; e2[1] = _lse(e2[1], tot + p)
                    W.merge(e2, 1, W.emit(ep, t, wt, tot + p), tot + p)
                if newp not in lmscore:
                    l = lm.lp(("<s>",) + pre, s) if lm else 0.0
                    lmscore[newp] = lmscore[pre] + alpha * l + beta
        scored = sorted(nb.items(), key=lambda kv: -(_lse(kv[1][0], kv[1][1]) + lmscore.get(kv[0], 0)))[:width]
        beams = {k: (v[0], v[1], v[2], v[3]) for k, v in scored}
    final: list[tuple[list[str], float, list[float]]] = []
    for pre, (pb, pnb, wb, wn) in beams.items():
        l_end = alpha * lm.lp(("<s>",) + pre, "</s>") if lm else 0.0
        final.append((list(pre), _lse(pb, pnb) + lmscore[pre] + l_end, W.report(W.pick(wb, pb, wn, pnb), len(pre))[0]))
    final.sort(key=lambda x: -x[1])
    return final[:nbest]


class _Node:
    """One prefix of beam_lines' search: a trie node, so extending a prefix and hashing it cost O(1) instead of
    copying and hashing a tuple of every sign so far (the cost and memory of long faces, I-186).
    par/sym: parent node and last symbol; lm: the prefix's summed LM score (alpha * log P + beta per sign);
    h: the LM history of the current line (its last n-1 entries for a SignLM, which is all SignLM.lp reads);
    kids: sym -> child, every extension ever made (a re-made prefix keeps its first LM score). The confidences and
    frames are not the node's: they are a state's witness (ctc_witness, I-604)."""
    __slots__ = ("h", "kids", "lm", "par", "sym")

    def __init__(self, par: _Node | None, sym: str | None, lm: float, h: tuple[str, ...]) -> None:
        self.par, self.sym, self.lm, self.h = par, sym, lm, h
        self.kids = None


def _symbols(node: _Node) -> tuple[str, ...]:
    """The symbols of a node's prefix, root first."""
    syms: list[str] = []
    n = node
    while n.par is not None:
        syms.append(cast("str", n.sym)); n = n.par
    syms.reverse()
    return tuple(syms)


def _no_lm(_h: tuple[str, ...], _w: str) -> float:
    """beam_lines' LM lookup when it has no LM: never called (use_lm is False)."""
    raise RuntimeError("beam_lines: an LM lookup without an LM")


def _lm_lookup(lm: LanguageModel | None) -> tuple[Any, int | None]:
    """beam_lines' LM lookup and the history it keeps (None: all of it). A MARKOV_LMS LM is a pure function of (the
    last n-1 history entries, w): cached, short histories; exact types only (a subclass may read more history), the
    isinstance only narrows for the type checker. Any other LM object is called as before, with the full history."""
    if isinstance(lm, MARKOV_LMS) and type(lm) in MARKOV_LMS:
        cache: dict[tuple[tuple[str, ...], str], float] = {}
        _lp = lm.lp

        def lmlp(h: tuple[str, ...], w: str) -> float:
            key = (h, w)
            v = cache.get(key)
            if v is None:
                v = cache[key] = _lp(h, w)
            return v
        return lmlp, max(lm.n - 1, 1)
    return (lm.lp if lm else _no_lm), None


def _history(h: tuple[str, ...], s: str, nl: str, cross: bool, keep: int | None) -> tuple[str, ...]:
    """The LM history after symbol S: a line break restarts it (or, cross-line, ends the line in it); KEEP: its last
    entries kept."""
    if s == nl and not cross:                       # the next line's history starts afresh
        return ("<s>",)
    h = h + ("</s>",) if s == nl else h + (s,)      # cross-line: the line's end joins the history
    return h[-keep:] if keep is not None and len(h) > keep else h


def beam_lines(logp: np.ndarray, itos: list[str], lm: LanguageModel | None, alpha: float = 0.3, beta: float = 1.0,
               width: int = 16, prune: float = -8.0, nl: str = "<nl>", blank_skip: float = -0.001, with_t: bool = False,
               blank_penalty: float = 0.0, nbest: int = 0) -> list[Any]:
    """CTC beam search over a face-level sequence containing line-break tokens `nl`.
    The LM context is the current line only (resets after each `nl`); emitting `nl` scores the
    end-of-line probability lm.lp(line, "</s>"); the insertion bonus `beta` applies to signs only. An LM with
    cross_line set (SignLMKN fitted on joined lines, I-360) keeps its context across `nl`: the history becomes
    (line, "</s>") instead of restarting at ("<s>",), as it was fitted.
    Frames whose blank log-prob exceeds `blank_skip` (i.e. P(blank) > ~.999) take a fast path.
    `blank_penalty` (nats) is subtracted from the blank log-prob on the other frames, trading precision for recall.
    Returns the best decode as a list of lines, each a list of (sign, confidence), or with with_t=True
    (sign, confidence, t). Each sign's confidence and frame t come from one legal CTC path of the prefix (a witness,
    reader.ctc_witness, I-604: its emissions in order, a blank between repeats, the line breaks included): t is the
    most confident frame of the sign's run on that path, the confidence that frame's posterior. Witnesses never enter
    the scores.
    nbest > 0: instead a list of up to nbest (lines, score) from the final beam, best first (n-best oracle studies).
    Prefixes are trie nodes (_Node) and a SignLM's (or v4 LM's, MARKOV_LMS) lookups are cached; the arithmetic (numpy float32 scalars mixed
    with Python floats), the visiting order and the tie-breaking are those of the tuple-keyed version kept in
    tests/recog/test_decode_beam_lines_equiv.py, so the signs and scores are identical (I-186); its confidences were
    frozen snapshots of the parent prefix, which could report an order no CTC path allows (I-604 replaced them). An
    n-best entry of probability 0 (score -inf: no CTC path makes it) reports confidence 0 and frame None."""
    T = logp.shape[0]
    nl_id = itos.index(nl) if nl in itos else -1
    ninf, exp, log = -math.inf, math.exp, math.log
    cross = bool(getattr(lm, "cross_line", False))   # v4 cross-line LM (I-360): the history runs on past a line break
    lmlp, keep = _lm_lookup(lm)
    use_lm = bool(lm)
    root = _Node(None, None, 0.0, ("<s>",))
    # node -> (p_blank, p_nonblank, their witnesses)
    beams: dict[_Node, tuple[float, float, W.Witness, W.Witness]] = {root: (0.0, ninf, None, None)}
    for t in range(T):
        row = logp[t]
        if row[0] > blank_skip:                     # near-certain blank: only blank extensions matter
            beams = {pre: (_lse(pb, pnb) + row[0], ninf, W.pick(wb, pb, wn, pnb), None)
                     for pre, (pb, pnb, wb, wn) in beams.items()}
            continue
        if blank_penalty:
            row = row.copy(); row[0] -= blank_penalty
        ks = (np.flatnonzero(row[1:] > prune) + 1).tolist()
        cand = [(k, itos[k], row[k]) for k in ks]   # row[k]: numpy scalars, as before
        b0 = row[0]
        nb: dict[_Node, list[Any]] = {}             # node -> an entry (ctc_witness: scores, witnesses)
        for pre, (pb, pnb, wb, wn) in beams.items():
            tot = _lse(pb, pnb)
            wt = W.pick(wb, pb, wn, pnb)            # the witness of tot
            e: list[Any] | None = nb.get(pre)
            if e is None:                           # _lse(-inf, x) is x: the first contribution is stored as is
                e = nb[pre] = [tot + b0, ninf, W.live(wt, tot + b0), None, tot + b0, ninf]
            else:
                e[0] = _lse(e[0], tot + b0)
                W.merge(e, 0, wt, tot + b0)
            last = pre.sym
            kids = pre.kids
            if kids is None:
                kids = pre.kids = {}
            for k, s, p in cand:
                child = kids.get(s)
                ep = exp(p)
                if s == last:
                    e[1] = _lse(e[1], pnb + p)      # e is nb[pre]: the repeat collapses
                    W.collapse(e, wn, ep, t, pnb + p)   # ... into the last symbol's run
                    v, wv = pb + p, W.emit(ep, t, wb, pb + p)   # the child: after a blank
                else:
                    v, wv = tot + p, W.emit(ep, t, wt, tot + p)
                if child is None:
                    if k == nl_id:
                        l = lmlp(pre.h, "</s>") if use_lm else 0.0
                        cl = pre.lm + alpha * l
                    else:
                        l = lmlp(pre.h, s) if use_lm else 0.0
                        cl = pre.lm + alpha * l + beta
                    child = kids[s] = _Node(pre, s, cl, _history(pre.h, s, nl, cross, keep))
                    nb[child] = [ninf, v, None, wv, ninf, v]
                else:
                    e2 = nb.get(child)
                    if e2 is None:
                        nb[child] = [ninf, v, None, wv, ninf, v]
                    else:
                        e2[1] = _lse(e2[1], v)
                        W.merge(e2, 1, wv, v)

        def key(kv: tuple[_Node, list[Any]]) -> float:     # -(_lse(pb, pnb) + LM score), _lse written out
            a, b = kv[1][0], kv[1][1]
            if a == ninf:
                m = b
            elif b == ninf:
                m = a
            else:
                mx = max(a, b)
                m = mx + log(exp(a - mx) + exp(b - mx))
            return -(m + kv[0].lm)
        scored = heapq.nsmallest(width, nb.items(), key=key)   # = sorted(...)[:width], ties in insertion order
        beams = {k: (v[0], v[1], v[2], v[3]) for k, v in scored}
    final = []
    wit = {}                                        # node -> the witness of its final state
    for pre, (pb, pnb, wb, wn) in beams.items():
        l_end = alpha * lmlp(pre.h, "</s>") if (use_lm and pre.par is not None and pre.sym != nl) else 0.0
        final.append((_lse(pb, pnb) + pre.lm + l_end, pre))
        wit[pre] = W.pick(wb, pb, wn, pnb)
    best, bs = root, ninf
    for sc, pre in final:                           # first maximum, as before (ties keep beam order)
        if sc > bs:
            best, bs = pre, sc

    def to_lines(node: _Node) -> list[list[tuple[Any, ...]]]:
        seq = _symbols(node)
        cs, ts = W.report(wit.get(node), len(seq))   # the root (no beam entry scored): no symbol
        lines, cur = [], []
        for s, c, t in zip(seq, cs, ts):
            if s == nl:
                lines.append(cur); cur = []
            else:
                cur.append((s, c, t) if with_t else (s, c))
        lines.append(cur)
        return lines
    if nbest:
        return [(to_lines(pre), sc) for sc, pre in sorted(final, key=lambda x: -x[0])[:nbest]]
    return to_lines(best)
