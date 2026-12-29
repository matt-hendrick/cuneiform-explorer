"""Whether runs' scores rest on the same gold (IDEAS I-260, I-270, I-367): a comparison of runs (paired_ci.py,
read_diff.py, the studies) stops when they were scored under gold parse versions, gold revisions or gold versions that
give any compared tablet another gold. Split from cuneiform.runs (2026-12-02), which scores; this module only reads
what the runs' summary.json files say they were scored under, and the gold."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from . import atf as A
from . import runs as RU
from . import score as S
from . import ondisk_files as ODF

if TYPE_CHECKING:
    from collections.abc import Iterable


def _either(*checks: tuple[bool, list[str]]) -> tuple[bool, list[str]]:
    """(stop, lines) of several (stop, lines) checks together: stop when any stops, every line."""
    return any(c[0] for c in checks), [ln for c in checks for ln in c[1]]


def gold_parse_mismatch(runs: list[str], runs_dir: Path | str | None = None, pids: list[str] | set[str] | None = None,
                        gold_dir: Path | None = None) -> tuple[bool, list[str]]:
    """(stop, lines to print) for a comparison of RUNS: whether they were scored under gold parse versions that read
    any compared tablet's gold differently (IDEAS I-260). PIDS: the compared tablets (default: every tablet any run's
    summary scored). Versions that differ only on golds none of the tablets has are reported, not stopped: the
    numbers are the same under both. A run with no summary.json is named and not checked. A compared tablet whose
    gold file is missing stops too, when the versions differ (its parse cannot be compared; rule 4). The predictions
    too (pred_parse_differs; IDEAS I-541's review): the versions stop when they read any compared tablet's prediction
    of any of the runs differently, even where every gold reads alike.
    Gold revisions likewise (IDEAS I-270): runs scored under two revisions ("gold_revision", missing = v0) stop when a
    compared tablet's gold file differs between them (revised_pids). And gold versions (IDEAS I-367): runs scored on
    different corrected texts ("gold_set", missing = the gold files) stop when a compared tablet is one they correct."""
    rd = Path(runs_dir) if runs_dir is not None else RU.RUNS
    gdir = Path(gold_dir) if gold_dir is not None else RU.GOLD
    stop_r, lines_r = _either(_gold_revision_mismatch(runs, rd, pids), _gold_set_mismatch(runs, rd, pids))
    ver = {r: RU.gold_parse_of(r, rd) for r in runs}
    known = {r: v for r, v in ver.items() if v is not None}
    if len(set(known.values())) <= 1:
        return stop_r, lines_r
    lines = [f"gold parse {r}: {v if v is not None else 'not scored (no summary.json): not checked'}"
             for r, v in ver.items()]
    if pids is None:
        pids = set()
        for r in known:
            sm = ODF.RunSummary.read(RU.run_dir(r, rd) / "summary.json").as_dict()
            pids |= set(sm.get("sign", {}).get("per_tablet", {}))
    vs = sorted(set(known.values()))
    pred_stop, pred_lines = _pred_mismatch(list(known), pids, vs, rd)
    lines += pred_lines
    differ, missing = [], []
    for p in sorted(pids):
        g = gdir / f"{p}.atf"
        if not g.exists():
            missing.append(p)
            continue
        atf = g.read_text(encoding="utf-8", errors="replace")
        if any(A.parse_differs(atf, a, b) for a in vs for b in vs if a < b):
            differ.append(p)
    if missing:
        lines.append(f"GOLD PARSE: the runs were scored under {' and '.join(vs)}, and {len(missing)} compared "
                     f"tablets have no gold file under {gdir} to check (e.g. {missing[:3]})")
        return True, lines_r + lines
    if not differ:
        same = (f"gold parse: the runs were scored under {' and '.join(vs)}, which read none of the {len(pids)} "
                "compared tablets' gold or predictions differently: the same numbers under both")
        return stop_r or pred_stop, lines_r + lines + ([] if pred_stop else [same])
    lines.append(f"GOLD PARSE MISMATCH: the runs were scored under {' and '.join(vs)}, which read {len(differ)} "
                 f"compared tablets' gold differently ({' '.join(differ[:8])}): {_rescore()}")
    return True, lines_r + lines


def _rescore() -> str:
    return f"re-score the older run(s) under {A.GOLD_PARSE} first (python -m cuneiform.gold_rescore RUN)"


def _pred_mismatch(runs: list[str], pids: Iterable[str], vs: list[str], rd: Path) -> tuple[bool, list[str]]:
    """(stop, lines) of gold_parse_mismatch for the predictions: RUNS' predictions of PIDS that gold parses VS read
    differently (pred_parse_differs)."""
    differ = {r: d for r in runs if (d := pred_parse_differs(r, pids, vs, rd))}
    if not differ:
        return False, []
    return True, [f"PREDICTION PARSE MISMATCH: the runs were scored under {' and '.join(vs)}, which read "
                  + "; ".join(f"{r}'s predictions of {len(d)} compared tablets ({' '.join(sorted(d)[:5])})"
                              for r, d in differ.items())
                  + f" differently (a prediction is read under its run's parse): {_rescore()}"]


def pred_parse_differs(run: str, pids: Iterable[str], versions: Iterable[str],
                       runs_dir: Path | str | None = None) -> dict[str, int]:
    """{pid: signs the newest of VERSIONS reads beyond the oldest} for the tablets among PIDS whose prediction in RUN
    any two gold parse VERSIONS tokenize differently (IDEAS I-524, I-541). score.load_prediction reads a prediction
    under the parse its run is scored under, so runs scored under two versions compare differently there even when
    every gold reads alike (v5 splits a predicted `35(disz)`, v6 a predicted `7,30`). A tablet with no prediction reads
    alike under every version. rescore_gold_parse.pred_changed is this for one run's move."""
    vs = sorted(set(versions))
    if len(vs) <= 1:
        return {}
    opts = {v: S.token_options(v) for v in vs}             # an unknown version stops (ValueError)
    # across numeral_v7 the signs are named: v7 renames signs whose readings agree (glyph, entry; I-549's relabel)
    named = len({o["numeral_v7"] for o in opts.values()}) > 1
    want = set(pids)
    out: dict[str, int] = {}
    for p, d in RU.preds(run, runs_dir).items():
        if p not in want:
            continue
        toks = [[[(x.sign if named else x.reading) for x in A.tokenize(L.get("atf", ""), named=named, **opts[v])
                  if isinstance(x, A.Sign)] for L in d.get("lines", [])] for v in vs]
        if any(t != toks[0] for t in toks[1:]):
            out[p] = sum(map(len, toks[-1])) - sum(map(len, toks[0]))
    return out


def _gold_revision_mismatch(runs: list[str], rd: Path, pids: list[str] | set[str] | None = None) -> tuple[bool, list[str]]:
    """(stop, lines) of gold_parse_mismatch for gold revisions: runs scored under two revisions stop when a compared
    tablet (PIDS, default every tablet a run's summary scored) is one whose gold file differs between them."""
    rev = {r: RU.gold_revision_from_summary(r, rd) for r in runs}
    known = {r: v for r, v in rev.items() if v is not None}
    vs = sorted(set(known.values()))
    if len(vs) <= 1:
        return False, []
    if pids is None:
        pids = set()
        for r in known:
            sm = ODF.RunSummary.read(RU.run_dir(r, rd) / "summary.json").as_dict()
            pids |= set(sm.get("sign", {}).get("per_tablet", {}))
    changed = sorted(set(pids) & RU.revised_pids(vs[0], vs[-1]))
    lines = [f"gold revision {r}: {v}" for r, v in known.items()]
    if not changed:
        lines.append(f"gold revision: the runs were scored under {' and '.join(vs)}, whose files differ on none of the "
                     f"{len(pids)} compared tablets: the same numbers under both")
        return False, lines
    lines.append(f"GOLD REVISION MISMATCH: the runs were scored under gold revisions {' and '.join(vs)}, whose files "
                 f"differ on {len(changed)} compared tablets ({' '.join(changed[:8])}): re-score the older run(s) on the "
                 f"current files first (python -m cuneiform.gold_rescore RUN)")
    return True, lines


def _gold_set_mismatch(runs: list[str], rd: Path, pids: list[str] | set[str] | None = None) -> tuple[bool, list[str]]:
    """(stop, lines) of gold_parse_mismatch for gold versions (IDEAS I-367): runs scored on different gold ("gold_set":
    a version's corrected texts, runs.set_gold; missing: the gold files) stop when a compared tablet (PIDS, default
    every tablet a run's summary scored) is one whose text differs between them. Pair them without those tablets
    (EXCLUDE=benchmark/sets/forward_gold_v3.txt), or compare reads of the same version."""
    sms = {r: json.loads(f.read_text(encoding="utf-8")) for r in runs
           if (f := RU.run_dir(r, rd) / "summary.json").exists()}
    by = {r: sm.get("gold_set") for r, sm in sms.items()}
    if len(set(by.values())) <= 1:
        return False, []
    pids = {p for sm in sms.values() for p in sm.get("sign", {}).get("per_tablet", {})} if pids is None else set(pids)
    fixes = {g: {p: f["sha1"] for p, f in RU.set_gold(g).items()} for g in set(by.values()) if g}
    differ = sorted(p for p in pids if len({fixes.get(g, {}).get(p) for g in set(by.values())}) > 1)
    lines = [f"gold set {r}: {g or 'the gold files'}" for r, g in by.items()]
    if not differ:
        return False, [*lines, (f"gold set: the runs were scored on different gold versions, which differ on none of "
                                f"the {len(pids)} compared tablets: the same numbers on both")]
    return True, [*lines, (f"GOLD SET MISMATCH: the runs were scored on different gold versions, whose texts differ on "
                           f"{len(differ)} compared tablets ({' '.join(differ[:8])}): compare without them (EXCLUDE= a "
                           "file naming them, e.g. benchmark/sets/forward_gold_v3.txt) or reads of the same version")]


def parse_differs_on(a: str, b: str, pids: Iterable[str], gold_dir: Path | None = None,
                     files: dict[str, Path] | None = None) -> tuple[list[str], list[str]]:
    """([tablets whose gold gold parse versions A and B read differently], [tablets with no gold file]) among PIDS
    (IDEAS I-400): ([], []) when A == B. A job or comparison written for gold parse A gives the same numbers under B
    exactly when both lists are empty; a tablet whose gold file is missing cannot be compared (rule 4: the caller
    stops), unless the gold directory records it has none (`<pid>.nogold`, runs.NO_GOLD_SUFFIX: the scorer skips it,
    as test150's P406443). FILES: {pid: the file to read instead} (a gold version's corrected texts, the ones its reads
    are scored on: runs.set_gold_files). Read from the text alone (atf.parse_differs, no sign list)."""
    if a == b:
        return [], []
    A.gold_parse_options(a), A.gold_parse_options(b)           # an unknown version stops (ValueError)
    gdir = Path(gold_dir) if gold_dir is not None else RU.GOLD
    differ, missing = list[str](), list[str]()
    for p in sorted(set(pids)):
        g = (files or {}).get(p) or gdir / f"{p}.atf"
        if not g.exists():
            if not (gdir / f"{p}{RU.NO_GOLD_SUFFIX}").exists():
                missing.append(p)
        elif A.parse_differs(g.read_text(encoding="utf-8", errors="replace"), a, b):
            differ.append(p)
    return differ, missing


def parse_holds(written_for: str | None, codes: list[str], sets: dict[str, list[str]],
                gold_dir: Path | None = None) -> tuple[bool, str]:
    """(holds, why) for a job written for gold parse WRITTEN_FOR that reads the frozen sets CODES (SETS: code -> its
    tablets), scored under atf.GOLD_PARSE (IDEAS I-400): it holds under the same version (why ""), or under one that
    reads no gold of CODES otherwise (parse_differs_on: the numbers are the same under both, why says so). A version
    that is no version, a code that is no frozen set, a tablet with no gold file (its set not yet prepared) or one the
    two versions read otherwise does not hold, and why says which. A job that reads no set (CODES empty: a training
    stage) scores no gold: it holds, said so (its training targets are not compared here)."""
    now = A.GOLD_PARSE
    if written_for == now:
        return True, ""
    head = f"written for gold parse {written_for}, the scorer's is {now}"
    unknown = [c for c in codes if c not in sets]
    if unknown:
        return False, f"{head}, and {unknown} is no frozen set to compare the two on"
    try:
        fixed = {p: f for c in codes for p, f in RU.set_gold_files(c, gold_dir).items()}   # corrected texts, as scored
        differ, missing = parse_differs_on(str(written_for), now, {p for c in codes for p in sets[c]}, gold_dir, fixed)
    except ValueError as e:
        return False, f"{head}: {e}"
    if missing or differ:
        return False, (f"{head}; {len(missing)} tablets of {', '.join(codes)} have no gold file to compare the two on "
                       f"(e.g. {missing[:3]}): run the set's prepare step first" if missing else
                       f"{head}, which reads {len(differ)} of its tablets' gold otherwise ({' '.join(differ[:8])}): "
                       f"rewrite the job for {now}")
    n = len({p for c in codes for p in sets[c]})
    return True, (f"{head}, which reads none of the {n} tablets of {', '.join(codes)} otherwise: the same numbers"
                  if codes else f"{head}; the job reads no set, so it scores no gold (training targets not compared)")
