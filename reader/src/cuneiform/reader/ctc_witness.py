"""Witnesses of decode.beam_lines and decode.beam (I-604): the confidences and frames of one legal CTC path of a
decoded prefix.

A witness is the emissions of one CTC path the search followed into a state (a prefix's blank or non-blank state at a
frame), as a linked list from the last symbol back: (c, t, the witness of the prefix before it), None for the empty
prefix. c and t are the most confident frame of the symbol's run on that path (its emission and the repeats that
collapse into it). Each state keeps one witness; when paths merge into a state, the one whose last symbol is the more
confident is kept (ties: the more probable contribution, then the first). Paths of probability 0 (a -inf contribution)
never give a witness. Witnesses never enter the scores. They replaced (I-604, adopted 2026-12-13) snapshots of the
parent prefix's confidences frozen when a child prefix was made, which could report an order no CTC path allows.

A beam entry under construction is e = [p_blank, p_nonblank, witness_blank, witness_nonblank, the kept witnesses'
contributions (blank, non-blank)]."""
from __future__ import annotations

import math
from typing import Any

Witness = tuple[float, int, Any] | None
NINF = -math.inf


def conf(w: Witness) -> float:
    """The confidence of a witness's last symbol (0 for the empty prefix)."""
    return w[0] if w is not None else 0.0


def live(w: Witness, s: float) -> Witness:
    """W, the witness of a contribution of log-prob S, unless S is -inf (no path: no witness)."""
    return w if s > NINF else None


def pick(wa: Witness, sa: float, wb: Witness, sb: float) -> Witness:
    """The witness kept when contribution A (witness wa, log-prob sa) and B merge: B only when it is the better."""
    if sb == NINF:
        return wa
    if sa == NINF:
        return wb
    ca, cb = conf(wa), conf(wb)
    return wb if cb > ca or (cb == ca and sb > sa) else wa


def merge(e: list[Any], i: int, w: Witness, s: float) -> None:
    """Merge a contribution (witness w, log-prob s) into state i (0 blank, 1 non-blank) of the entry e."""
    if s == NINF:
        return
    k, wo = e[4 + i], e[2 + i]
    if k == NINF or conf(w) > conf(wo) or (conf(w) == conf(wo) and s > k):
        e[2 + i], e[4 + i] = w, s


def collapse(e: list[Any], wn: Witness, ep: float, t: int, s: float) -> None:
    """A repeat at frame t (probability ep, contribution log-prob s) collapsing into the last symbol's run of the
    non-blank witness wn: merged into e's non-blank state, the run's peak moved to t when it is the more confident."""
    if wn is not None:
        merge(e, 1, (ep, t, wn[2]) if ep > wn[0] else wn, s)


def emit(ep: float, t: int, src: Witness, v: float) -> Witness:
    """The witness of a new symbol emitted at frame t (probability ep) after the source state's witness src, the
    contribution's log-prob v (-inf: none)."""
    return (ep, t, src) if v > NINF else None


def report(w: Witness, n: int) -> tuple[list[float], list[Any]]:
    """(confidences, frames) of the witness w of a prefix of n symbols, first symbol first. No witness (a prefix of
    probability 0, an n-best entry scored -inf): confidence 0 and frame None for each symbol."""
    if w is None:
        return [0.0] * n, [None] * n
    cs, ts = [], []
    while w is not None:
        cs.append(w[0]); ts.append(w[1]); w = w[2]
    if len(cs) != n:
        raise RuntimeError(f"decode: a witness of {len(cs)} symbols for a prefix of {n}")
    cs.reverse(); ts.reverse()
    return cs, ts
