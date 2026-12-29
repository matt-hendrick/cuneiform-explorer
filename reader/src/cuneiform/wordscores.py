"""The scores of a run's words (IDEAS I-603): runs/<run>/word_scores.json, written by python -m cuneiform.word_layer beside
words.json. A run's words.json is word-level predictions, committed for the runs of record only (.gitignore, owner
2026-12-13, like preds.parquet); every finished run commits this small file with its other small files (the nightly
archive pass stages it, archiving.moves.RUN_SMALL_FILES), so a clone without words.json can still cite the words'
scores and record. word_scores is the one reader: computed from words.json where the run has it, else read from
word_scores.json.

Rule 4: a scored tablet without words stops; a run never scored, or words the word model's guard refuses to score
(word_measure's word-eval), are recorded as not scored, with the reason, never given a number."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.errors import StaleArtifactError
from . import ondisk_reads as ORD, pooled as PO, reading as Rd, runs as RU, runwords as RW, ser as SER

if TYPE_CHECKING:
    from collections.abc import Iterable

SCORES_FILE = "word_scores.json"
SCORES_VERSION = "word_scores v1"


def line_words(lines: list[dict[str, Any]]) -> dict[str, Counter[str]]:
    """Predicted words per surface of one tablet's words.json lines: each word written from its parts (separator,
    bare value, determinative, sign index) as reading.word_spans writes it, the words word-eval scores end to end."""
    out: dict[str, Counter[str]] = {}
    for ln in lines:
        out.setdefault(ln["surface"], Counter()).update(
            "".join(sep + (f"{{{v}}}" if det else v) for sep, v, det, _k in w["parts"]) for w in ln["words"])
    return out


def _counts_block(c: tuple[int, int, int, int]) -> dict[str, float | int]:
    P, R, F = PO.prf_of_counts(*c)
    return {"p": round(P, 4), "r": round(R, 4), "f1": round(F, 4), "matched_pred": c[0], "pred": c[1],
            "matched_gold": c[2], "gold": c[3]}


def _pooled(per: dict[str, tuple[int, int, int, int]], pids: Iterable[str]) -> dict[str, float | int]:
    t = [0, 0, 0, 0]
    for p in pids:
        t = [a + b for a, b in zip(t, per[p], strict=True)]
    return _counts_block((t[0], t[1], t[2], t[3]))


def compute_scores(run_dir: Path, words: Path | None = None) -> dict[str, Any]:
    """The word_scores.json record of RUN_DIR's words (WORDS, default RUN_DIR/words.json, which must exist): the words'
    model and record, and the words scored on the tablets the sign scorer scores (runs.scored_tablets, their gold read
    as the run was scored: runs.RunGold) with word-eval's definitions: strict pooled word P / R / F1 per surface
    (pooled.word_prf: values, determinatives and both boundaries right; recall over the visible gold words), the
    wrong-tablet control (each tablet's words against the next tablet's gold, tablets in name order), the
    fragment-aware score (pooled.fragment_word_prf) and the named subsets of cuneiform.ser.SUBSETS. Not scored, with
    the reason and no number: a run never scored (no summary.json records how to read its gold: a backlog read has
    none), a scored tablet marked as having trained the word model (words.json "trained"), and a word model that may
    not be scored on these tablets (runwords.score_problem, word-eval's guard: its words would look better than
    they are). A scored tablet without words stops (rule 4), as does a word model whose record cannot be checked."""
    run_dir = Path(run_dir)
    wf = Path(words) if words is not None else run_dir / "words.json"
    saved = ORD.RunWords.read(wf)
    # The worker checks its reader before prediction and publishes config.words only after scoring succeeds.
    if wf != run_dir / "words.json.pending":
        RW.check_word_reader(run_dir, saved.record, wf.name)
    w = saved.as_dict()
    out: dict[str, Any] = {"version": SCORES_VERSION, "model": w["model"], "model_sha1": w["model_sha1"],
                           "record": w["record"], "words_sha1": hashlib.sha1(wf.read_bytes()).hexdigest()}
    if not (run_dir / "summary.json").is_file():
        return {**out, "scored": False, "not_scored": "the run was never scored (no summary.json records the gold "
                                                      "parse to read its gold with)"}
    tabs, no_gold = RU.scored_tablets(run_dir)
    G = RU.RunGold(run_dir)
    gold_t = {pid: G(pid, gp) for pid, _pr, gp in tabs}
    pids = sorted(gold_t)
    missing = [p for p in pids if p not in w["tablets"]]
    if missing:
        raise StaleArtifactError(subject=str(run_dir.name), reason=f"words.json has no words for {len(missing)} scored "
                                                                   f"tablets (e.g. {missing[:3]}): re-run {RW.SCRIPT} "
                                                                   f"{run_dir.name} (rule 4)",
                                 path=str(wf), ids=tuple(missing))
    trained = sorted(set(w.get("trained") or {}) & set(pids))
    why = (f"{len(trained)} scored tablets trained the word model (words.json \"trained\", e.g. {trained[:3]})"
           if trained else RW.score_problem(pids, w["model"]))
    if why not in (None, ""):
        return {**out, "scored": False, "not_scored": f"the word model may not be scored on these tablets: {why}"}
    pred = {p: line_words(w["tablets"][p]) for p in pids}
    gold = {p: Rd.gold_words_of(gold_t[p]) for p in pids}
    forms = {p: Rd.gold_word_forms_of(gold_t[p]) for p in pids}
    per = {p: PO.word_counts(pred[p], gold[p]) for p in pids}
    n = len(pids)
    wrong = {p: PO.word_counts(pred[p], gold[pids[(i + 1) % n]]) for i, p in enumerate(pids)}
    frag = {p: PO.fragment_word_counts(pred[p], forms[p]) for p in pids}
    subsets = {}
    for name, (what, test) in SER.SUBSETS.items():
        sub = [p for p in pids if test(gold_t[p])]
        subsets[name] = {"what": what, "tablets": len(sub), "strict": _pooled(per, sub)}
    period, _how = RW.period_of_run(run_dir)
    return {**out, "scored": True, "not_scored": None, "gold_parse": G.version, "gold_revision": G.revision,
            "gold_words": Rd.GOLD_WORDS, "period": period, "tablets": n, "no_gold": len(no_gold),
            "strict": _pooled(per, pids), "wrong_tablet": _pooled(wrong, pids), "fragment": _pooled(frag, pids),
            "subsets": subsets, "per_tablet": {p: list(per[p]) for p in pids}}


def write_scores(run_dir: Path, rec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write REC (default: compute_scores of RUN_DIR) to RUN_DIR/word_scores.json; returns it."""
    rec = compute_scores(Path(run_dir)) if rec is None else rec
    ORD.RunWordScores.write(Path(run_dir) / SCORES_FILE, rec)
    return rec


def stale(run_dir: Path) -> str | None:
    """Why RUN_DIR's word_scores.json does not hold its words' scores now, or None when it does: no file, words.json
    changed since (its SHA-1), changed reader binding, or a newer score, gold parse or revision (summary.json)."""
    run_dir = Path(run_dir)
    s = ORD.RunWordScores.read_if(run_dir / SCORES_FILE)
    if s is None:
        return f"no {SCORES_FILE}"
    try:
        RW.check_word_reader(run_dir, s.record, SCORES_FILE)
    except StaleArtifactError as e:
        return e.reason
    wf = run_dir / "words.json"
    if wf.is_file() and hashlib.sha1(wf.read_bytes()).hexdigest() != s.words_sha1:
        return f"words.json changed since {SCORES_FILE} was written"
    return _gold_stale(run_dir, s)


def _gold_stale(run_dir: Path, s: ORD.RunWordScores) -> str | None:
    """A reference change is independent of the reader that produced the word inputs."""
    if not (run_dir / "summary.json").is_file():
        return None
    G = RU.RunGold(run_dir)
    if not s.scored and s.not_scored is not None and "never scored" in s.not_scored:
        return f"{SCORES_FILE} was written before the run was scored"
    if s.scored and (s.gold_parse, s.gold_revision) != (G.version, G.revision):
        return (f"{SCORES_FILE} was scored under gold parse {s.gold_parse} revision {s.gold_revision}, the run now "
                f"under {G.version} revision {G.revision}")
    return None


def word_scores(run_dir: Path) -> dict[str, Any] | None:
    """RUN_DIR's word scores, the one reader (IDEAS I-603): computed from words.json where the run has it (the
    definition), else the run's word_scores.json (a clone of a run not of record: words.json is not committed), which
    must be current (stale: one written under another gold parse or revision, or before the run was scored, stops),
    else None (the run has no words). "source" says which file they came from."""
    run_dir = Path(run_dir)
    if (run_dir / "words.json").is_file():
        return {**compute_scores(run_dir), "source": "words.json"}
    s = ORD.RunWordScores.read_if(run_dir / SCORES_FILE)
    if s is None:
        return None
    why = stale(run_dir)
    if why is not None:
        raise StaleArtifactError(subject=run_dir.name, reason=f"{why}, and its words.json is not here to score again "
                                                             "(rule 4)", path=str(run_dir / SCORES_FILE))
    return {**s.as_dict(), "source": SCORES_FILE}
