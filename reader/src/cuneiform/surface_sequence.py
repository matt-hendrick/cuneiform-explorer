"""Line-break-insensitive scoring (IDEAS I-527; its command is `cuneiform-lab metrics surface-sequence`, until I-719
scripts/metrics/face_seq_score.py): align each
SURFACE's whole sign sequence (gold lines concatenated in order vs predicted lines concatenated in order) with the
project's weighted sign alignment (cuneiform.score.align_signs: restored gold signs creditable but not required).
Removes penalties that come only from line bookkeeping (e.g. a gold line that physically wraps onto two lines on the
clay), while still requiring the right signs in the right order. LINE-BREAK accuracy: over consecutive matched sign
pairs, does the prediction put a line break between them exactly when the gold does? (break P = correct predicted
breaks / predicted breaks; R = / gold breaks). This separates reading skill (sequence F1) from layout skill (break F1).
The viewer's runs overview (tools/viewer/overview.py) and error_breakdown.py read runs through it. The command prints,
per run, the pooled P / R / F1 beside the standard line-aligned score, the mismatched (wrong-tablet) control and the
line-break P / R / F1.
usage: cuneiform-lab metrics surface-sequence RUN [RUN ...]"""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from cuneiform.errors import MissingInputError
from cuneiform import atf as A, predstore as PS, runs as RU, score as S

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

Surfaces = dict[str, list[tuple[A.Sign, int]]]     # surface -> its signs, each with its line's index there


def surfaces(t: A.Text, gold: bool) -> Surfaces:
    """surface -> list of (sign, line_index_within_surface)."""
    out: Surfaces = {}
    li: dict[str, int] = {}
    for L in S.ordered(t):
        if gold:
            ss = [s for s in L.signs if s.status != "omitted" and s.reading != "x"]
        else:
            ss = [s for s in L.signs if s.reading != "x"]
        k = li.get(L.surface, 0); li[L.surface] = k + 1
        out.setdefault(L.surface, []).extend((s, k) for s in ss)
    return out


def score(pairs: list[tuple[Surfaces, Surfaces]], breaks: bool = False) -> tuple[float, ...]:
    """Pooled surface-sequence (P, R, F1) of PAIRS [(gold, predicted)], and with BREAKS the line-break (P, R, F1)."""
    pm = ps = gv = gm = 0
    bt = bp = bg = 0
    for g, p in pairs:
        for surf in set(g) | set(p):
            gs, pr = g.get(surf, []), p.get(surf, [])
            gv += sum(1 for s, _ in gs if s.visible); ps += len(pr)
            if gs and pr:
                m = sorted(S.align_signs([s.sign for s, _ in gs], [s.visible for s, _ in gs], [s.sign for s, _ in pr]))
                pm += len(m); gm += sum(1 for i, _ in m if gs[i][0].visible)
                for (gi, pi), (gj, pj) in zip(m, m[1:]):
                    gb, pb = gs[gi][1] != gs[gj][1], pr[pi][1] != pr[pj][1]
                    bt += gb and pb; bp += pb; bg += gb
    P, R = pm / max(1, ps), gm / max(1, gv)
    out = (P, R, 2 * P * R / max(1e-9, P + R))
    if breaks:
        BP, BR = bt / max(1, bp), bt / max(1, bg)
        out += (BP, BR, 2 * BP * BR / max(1e-9, BP + BR))
    return out


def run_scores(run: str, runs_dir: Path | str | None = "runs", gold_dir: Path | str | None = None,
               unscored_parse: str | None = None) -> tuple[list[str], tuple[float, ...], tuple[float, ...]]:
    """(tablet ids, real (P, R, F1, break P, break R, break F1), mismatched (P, R, F1)) for one run:
    every tablet with both gold and a prediction; mismatched = each prediction vs the next tablet's gold.
    gold_dir: default runs.GOLD, the data root's gold (until 2026-11-30 the working directory's data/gold), read under
    the gold parse and revision the run was scored under (runs.RunGold, IDEAS I-314; unscored_parse: the parse for a
    run with no summary.json, which otherwise stops). runs_dir: the runs root (default the working directory's runs/);
    the run is found by name wherever it is filed below it (runs.run_dir)."""
    root = RU.run_dir(run, runs_dir)
    if PS.layout(root) is None:
        raise MissingInputError(reason=f"{root} holds no prediction (rule 4)", path=str(root))
    gold = RU.RunGold(root, gold_dir=gold_dir, unscored_parse=unscored_parse)
    G: dict[str, Surfaces] = {}
    Pd: dict[str, Surfaces] = {}
    for pid in PS.pids(root):
        gp = gold.gold_dir / f"{pid}.atf"
        if gp.exists():
            G[pid] = surfaces(gold(pid, gp), True)
            Pd[pid] = surfaces(gold.prediction(PS.pred(root, pid)), False)
    ids = sorted(G)
    real = score([(G[p], Pd[p]) for p in ids], breaks=True)
    mis = score([(G[ids[(i + 1) % len(ids)]], Pd[p]) for i, p in enumerate(ids)])
    return ids, real, mis


def main(runs: Sequence[str]) -> None:
    """Print each run's surface-sequence and line-break scores beside its line-aligned F1 (summary.json)."""
    from cuneiform import ondisk_files as ODF
    for run in runs:
        ids, real, mis = run_scores(run)
        sj = RU.run_dir(run, "runs") / "summary.json"
        summ = ODF.RunSummary.read(sj).as_dict()["sign"] if sj.exists() else {}
        print(f"{run:28s} line-aligned F1 {summ.get('f1', float('nan')):.3f} | surface-sequence P {real[0]:.3f} "
              f"R {real[1]:.3f} F1 {real[2]:.3f} | mismatched F1 {mis[2]:.3f} | line-break P {real[3]:.3f} "
              f"R {real[4]:.3f} F1 {real[5]:.3f} | tablets {len(ids)}")


if __name__ == "__main__":
    main(sys.argv[1:])
