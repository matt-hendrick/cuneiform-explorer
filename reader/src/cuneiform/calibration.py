"""Isotonic calibration of per-sign confidence to P(right) (FINDINGS §65), shared by
scripts/metrics/uncertainty_eval.py and the viewer's review flags (tools/viewer, edition.json sidecars).

Equal confidences always share one bin (IDEAS I-606): the equal-count cuts move to the nearest boundary between
distinct confidences, so no tie is split by the order of its outcomes and every bin edge is distinct (each bin is
reachable by p_right). On input without ties the bins are np.array_split's, as before."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

VERSION = "isotonic-20bins-v2"      # fit_isotonic's method; a change of fitted maps changes it (v2: ties share a bin, I-606)
V1 = "isotonic-20bins-v1"           # the maps stored before VERSION was recorded beside them (ties could split, I-606)


def _tie_safe_cuts(conf: Sequence[float], bins: int) -> list[int]:
    """Bin boundaries (start indices, 0 and len(conf) included) for the sorted confidences CONF: np.array_split's
    equal-count cuts, each moved to the nearest index between two distinct confidences (the earlier on a draw)."""
    n = len(conf)
    valid = [0] + [k for k in range(1, n) if conf[k - 1] < conf[k]] + [n]
    sizes = [len(c) for c in np.array_split(np.arange(n), bins)]
    cuts = {0, n}
    for k in np.cumsum(sizes)[:-1]:
        j = int(np.searchsorted(valid, k))            # valid[j - 1] < k <= valid[j]
        cuts.add(valid[j] if j == 0 or valid[j] - k < k - valid[j - 1] else valid[j - 1])
    return sorted(cuts)


def fit_isotonic(hits: Iterable[Sequence[Any]], bins: int = 20,
                 digits: int | None = None) -> tuple[list[float], list[float]]:
    """-> (bin upper edges, strictly increasing; P(right) per bin, non-decreasing). HITS: (confidence, right, ...).
    DIGITS: the confidences are rounded to that many decimals first, as a caller storing its edges so rounded must
    ask, so that confidences equal once rounded share a bin and the stored edges stay distinct."""
    h = sorted(((float(x[0]) if digits is None else round(float(x[0]), digits), float(x[1])) for x in hits),
               key=lambda x: x[0])                    # the order of ties is irrelevant below
    conf = [c for c, _ in h]
    cuts = _tie_safe_cuts(conf, bins)
    blocks = [[float(np.mean([ok for _, ok in h[a:b]])), b - a, conf[b - 1]]           # [mean, n, edge]
              for a, b in zip(cuts, cuts[1:]) if b > a]
    i = 0
    while i < len(blocks) - 1:                        # pool adjacent violators
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks.pop(i + 1)
            a[0] = (a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]); a[1] += b[1]; a[2] = b[2]
            i = max(0, i - 1)
        else:
            i += 1
    return [b[2] for b in blocks], [b[0] for b in blocks]


def p_right(conf: float, model: tuple[Sequence[float], Sequence[float]]) -> float:
    edges, ps = model
    for e, p in zip(edges, ps):
        if conf <= e:
            return p
    return ps[-1]


def tablet_hits(run: str) -> dict[str, list[tuple[Any, ...]]]:
    """{pid: the sign scorer's hits (confidence, right, ...)} of RUN's tablets with a prediction and gold, read as the
    run was scored (runs.RunGold): what a calibration is fitted and measured on (c9eb2d64c8:scripts/metrics/uncertainty_eval.py,
    cuneiform.edition_sidecar; IDEAS I-527)."""
    from cuneiform import runs, score as S
    out = {}
    G = runs.RunGold(run)                           # the parse and revision the run was scored under (I-314)
    for pid in runs.pred_pids(run):                 # tablets with a prediction and gold
        gp = runs.fetch_gold(pid)
        if gp:
            gold = G(pid, gp)
            pred = G.prediction(runs.pred(run, pid))
            out[pid] = S.score(gold, pred, "sign").hits
    return out
