"""Reading quality split by how formulaic each gold line is (IDEAS I-527; its command is `cuneiform-lab metrics
by-formula`, until I-719 scripts/metrics/by_formula.py; the viewer's runs overview reads unseen-line F1 from it).
Bucket = number of times the gold line's exact visible sign sequence occurs as a whole line in the reference corpus (the sign LM's line table; evaluation pids are excluded from
it). Bucket 0 = a line never seen anywhere else: the model can only get it right by reading the tablet. Pred lines are
attributed to the bucket of the gold line they align to; unaligned pred lines count against overall precision only.
The command reports sign P / R per bucket.
usage: cuneiform-lab metrics by-formula RUN [LM_PATH] [--mismatch]   (--mismatch: score each tablet against another
tablet's gold)"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.errors import MissingInputError
from cuneiform import runs as RU, score as S

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

BUCKETS = [(0, 0, "0 (unseen)"), (1, 4, "1-4"), (5, 49, "5-49"), (50, 10 ** 9, "50+ (formula)")]


def bucket(seq: Sequence[str], lines: Mapping[Any, int]) -> int:
    """Index into BUCKETS of a visible sign sequence, given the LM's line table (tuple -> count)."""
    c = lines.get(tuple(seq), 0)
    return next(i for i, (lo, hi, _) in enumerate(BUCKETS) if lo <= c <= hi)


def bucket_agg(run: str, lines: Mapping[Any, int], mismatch: bool = False,
               runs_dir: Path | str | None = None, gold_dir: Path | str | None = None,
               unscored_parse: str | None = None) -> tuple[list[str], list[list[int]]]:
    """(pids, agg): agg[b] = [pred signs, matched pred, gold visible, matched visible, lines] per bucket.
    runs_dir / gold_dir: default runs.RUNS / runs.GOLD (the data root's gold, as the scorer; until 2026-11-29 the
    working directory's data/gold). A tablet folder without a prediction stops; a tablet without a gold file is left
    out, as the scorer leaves it out, and the count printed (rule 4, IDEAS I-284). MISMATCH: each tablet scored against
    the next tablet's gold (the wrong-tablet control)."""
    gold_dir = Path(gold_dir if gold_dir is not None else RU.GOLD)
    if not RU.has_preds(run, runs_dir):
        raise MissingInputError(reason=f"{RU.run_dir(run, runs_dir)} holds no prediction (rule 4)",
                                path=str(RU.run_dir(run, runs_dir)))
    unread = RU.unread_tablets(run, runs_dir)
    if unread:
        raise MissingInputError(subject=str(run), reason=f"{len(unread)} tablet folders without a prediction (e.g. "
                                                         f"{unread[:3]}): the run did not read them (rule 4: no silent "
                                                         "skip)", ids=tuple(unread))
    read = RU.pred_pids(run, runs_dir)
    pids = [p for p in read if (gold_dir / f"{p}.atf").exists()]
    if len(pids) < len(read):
        no_gold = sorted(set(read) - set(pids))
        print(f"{run}: {len(no_gold)} tablets without gold left out, as the scorer leaves them out: {no_gold[:10]}")
    # the gold parse and revision the run was scored under (IDEAS I-314); unscored_parse: for a run with no summary.json
    G = RU.RunGold(run, runs_dir, gold_dir, unscored_parse)
    gold_of = {p: p for p in pids}
    if mismatch:                                    # deterministic derangement
        gold_of = {p: pids[(i + 1) % len(pids)] for i, p in enumerate(pids)}
    agg = [[0, 0, 0, 0, 0] for _ in BUCKETS]        # pred signs, matched pred, gold visible, matched visible, lines
    for p in pids:
        g = gold_of[p]
        gold = G(g)
        pred = G.prediction(RU.pred(run, p, runs_dir))
        gl, pl = S.ordered(gold), S.ordered(pred)
        for L in gl:
            vis = [x.sign for x in L.signs if x.visible and x.reading != "x"]
            if vis:
                b = bucket(vis, lines); agg[b][2] += len(vis); agg[b][4] += 1
        for gi, pi, _ in S.align_lines(gl, pl, "sign"):
            if gi is None or pi is None:
                continue
            gs = [x for x in gl[gi].signs if x.status != "omitted" and x.reading != "x"]
            vis = [x.sign for x in gs if x.visible]
            ps = [x for x in pl[pi].signs if x.reading != "x"]
            if not vis or not ps:
                continue
            m = S.align_signs([x.sign for x in gs], [x.visible for x in gs], [x.sign for x in ps])
            b = bucket(vis, lines)
            agg[b][0] += len(ps); agg[b][1] += len(m); agg[b][3] += sum(1 for i, _ in m if gs[i].visible)
    return pids, agg


def prf(row: Sequence[int]) -> tuple[float, float, float]:
    """(P, R, F1) of one agg row."""
    ps, mp, gv, mv, _ = row
    P, R = mp / max(1, ps), mv / max(1, gv)
    return P, R, 2 * P * R / max(1e-9, P + R)


def main(argv: Sequence[str]) -> None:
    """Print RUN's sign P / R / F1 per bucket, with the sign LM at LM_PATH (default the Ur III 4-gram)."""
    from cuneiform.reader import decode as D
    args = [a for a in argv if not a.startswith("--")]
    run = args[0]
    lm = D.SignLM.load(args[1] if len(args) > 1 else "data/derived/signlm_ur3_4g.pkl")
    mismatch = "--mismatch" in argv
    pids, agg = bucket_agg(run, lm.lines, mismatch)
    tot_lines = sum(a[4] for a in agg)
    print(f"{run}{' [MISMATCHED gold]' if mismatch else ''}: {len(pids)} tablets")
    print(f"{'bucket':>14} {'lines':>6} {'share':>6} {'P':>6} {'R':>6} {'F1':>6}")
    for (_lo, _hi, name), row in zip(BUCKETS, agg):
        nl = row[4]
        P, R, F = prf(row)
        print(f"{name:>14} {nl:6d} {nl/max(1,tot_lines):6.2f} {P:6.3f} {R:6.3f} {F:6.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
