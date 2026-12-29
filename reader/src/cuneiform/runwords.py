"""Words with every headline read (IDEAS I-306): which word model a run's words come from, and which runs must carry
them. A run's words are runs/<run>/words.json, written by python -m cuneiform.word_layer with its period's word model of
record (benchmark/word_models.json, IDEAS I-293, FINDINGS §90); the viewer shows them beside the signs
(tools/viewer/viewer_core.recorded_words). This module is shared by add_words.py (one run, or --records: every read of
record), the job library's post-read step (cuneiform.jobs.steps.words), the viewer's "no words: run X" note and the
test that every read of record carries current words. A run's word scores are cuneiform.wordscores' (IDEAS I-603).

Rule 4: a period with no word model of record raises NoWordModel (the caller stops and says so); a run whose period
cannot be told raises too. Nothing here falls back to another period's model."""
from __future__ import annotations

from pathlib import Path, PurePosixPath

from cuneiform.paths import repo_files as _BF
from .errors import ConfigError, StaleArtifactError
from . import ondisk_portable as OP, ondisk_reads as ORD, predstore as PS
from typing import TYPE_CHECKING, Any
from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    from collections.abc import Iterable

ROOT = REPO
FILE = PurePosixPath("benchmark/word_models.json")      # its stable name; repo_files finds the file (IDEAS I-287)
SCRIPT = "-m cuneiform.word_layer"


class NoWordModel(KeyError):
    """A period with no word model of record (benchmark/word_models.json)."""

    def __str__(self) -> str:                 # KeyError would print the message quoted
        return str(self.args[0])


def path(root: Path | str | None = None) -> Path:
    return _BF.benchmark_path(FILE, root or ROOT, must_exist=False)


def models_of_record(root: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """period code -> its entry (model, model_sha1, kind, finding, since); a missing file stops."""
    p = path(root)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: the word models of record (IDEAS I-293)")
    return ORD.WordModels.read(p).as_dict()["periods"]


def entry(period: str, root: Path | str | None = None) -> dict[str, Any]:
    """PERIOD's word model of record; NoWordModel when the file has none for it."""
    d = models_of_record(root)
    if period not in d:
        raise NoWordModel(f"{FILE} has no word model of record for period {period!r} (it has {', '.join(sorted(d))}):"
                          f" train one (python -m cuneiform.word_model_train), choose it on val (IDEAS I-293) and"
                          f" record it there before its reads can carry words")
    return d[period]


def sign_only_problem(period: str) -> str | None:
    """Only explicitly requested added measured periods without a word model can omit words."""
    from . import periods
    info = periods.get(period)
    if info.present or info.role != "measured":
        return f"{period}: sign-only requires an added measured period"
    try:
        entry(period)
    except NoWordModel:
        return None
    return f"{period}: sign-only would omit a word model of record"


def period_of_set(code: str, root: Path | str | None = None) -> str:
    """The recipe period of evaluation set CODE (benchmark/current_recipe.json "sets"); an unknown set raises."""
    from . import recipefile as RP     # the recipe file alone: cuneiform.recipe reaches cuneiform.runs
    return RP.period_of_set(RP.load(root), code)


def set_of_run(run_dir: Path, root: Path | str | None = None) -> tuple[str | None, str]:
    """(set code, how) of a run: its config.json set_code, else the frozen set its tablets match
    (records.infer_set_code), else the run name's set (<set>.<model>.<settings>) when the recipe lists that set
    (iclr34: rendering sides, no frozen id list), else (None, why)."""
    from . import records as RC
    from . import recipefile as RP     # the recipe file alone: cuneiform.recipe reaches cuneiform.runs
    from . import ondisk as OD
    cf = Path(run_dir) / "config.json"
    if cf.is_file():
        code = OD.RunConfig.read(cf).as_dict().get("set_code")
        if code:
            return code, "config.json set_code"
    code, how = RC.infer_set_code(RC.tablet_ids(Path(run_dir)))
    if code is not None:
        return code, how
    prefix = Path(run_dir).name.split(".")[0]
    if any(prefix in codes for codes in RP.load(root)["sets"].values()):
        return prefix, f"the run name ({how})"
    return None, how


def period_of_run(run_dir: Path, root: Path | str | None = None) -> tuple[str | None, str]:
    """(recipe period, how) of a run, from its set (set_of_run); (None, why) when neither tells it."""
    code, how = set_of_run(run_dir, root)
    if code is None:
        return None, f"no set: {how}"
    try:
        return period_of_set(code, root), f"set {code} ({how})"
    except KeyError as e:
        return None, str(e)


_SOURCES: dict[tuple[str, float], dict] = {}


def sources(model_path: str) -> dict[str, Any]:
    """The training texts of a word model (its meta.json's pairs' sidecar, wordpairs.read_sources), cached per model
    file and mtime (word_model_meta hashes the model: a second per BiLSTM)."""
    from . import evalsets as E, reading as Rd, wordpairs as W
    p = E.repo_path(model_path)
    key = (str(p), p.stat().st_mtime)
    if key not in _SOURCES:
        meta = Rd.word_model_meta(p)
        _SOURCES[key] = W.read_sources(E.repo_path(meta["pairs"]))
    return _SOURCES[key]


def guard(tablets: Iterable[str], model_path: str) -> str | None:
    """Why MODEL_PATH may not give these tablets' words, or None: a tablet whose text trained it (its words would look
    better than they are; wordpairs.tablet_problem, scoring=False). The run keeps its signs and gets no words."""
    from . import wordpairs as W
    return W.tablet_problem(tablets, sources(model_path), scoring=False)


def pairs_problem(tablets: Iterable[str], model_path: str) -> str | None:
    """Why MODEL_PATH must not give these tablets' words until its pairs are rebuilt, or None: one of them is an
    evaluation tablet (its words are scored: CER, word F1) and the model's pairs hold what today's guards refuse
    (wordpairs.rescreen_problem, IDEAS I-566). Unlike guard, a stop: the fix is a rebuild and a retrain, not a run
    without words (rule 4)."""
    from . import evalsets as E, reading as Rd, wordpairs as W
    if not {t.split("__v")[0] for t in tablets} & W.guarded_eval_ids():
        return None
    return W.rescreen_problem(E.repo_path(Rd.word_model_meta(E.repo_path(model_path))["pairs"]), "words", tablets)


def job_guard(tablets: Iterable[str], model_path: str) -> str | None:
    """A job's check of a set's word model (cuneiform.jobs.steps.check_words): guard's reason for no words, or None;
    pairs that fail today's guards (pairs_problem) raise ValueError, a stop."""
    stale = pairs_problem(tablets, model_path)
    if stale is not None:
        raise ValueError(stale)
    return guard(tablets, model_path)


def score_problem(tablets: Iterable[str], model_path: str) -> str | None:
    """Why the word model at MODEL_PATH may not be SCORED on these tablets, or None: its meta.json (a model without one
    stops: its training texts are unknown), its pairs' sidecar, the pair file the one it trained on, its pairs
    re-screened against today's guards (wordpairs.rescreen_problem: a hit stops, IDEAS I-566), and
    wordpairs.tablet_problem with scoring (a tablet that trained it, or one screened neither when its pairs were built
    nor today). One check for every scorer of a word model (cuneiform-lab metrics word-eval; reading_eval.py TAGGER=,
    IDEAS I-384)."""
    from . import evalsets as E, reading as Rd, wordpairs as W
    meta = Rd.word_model_meta(E.repo_path(model_path))
    pairs = E.repo_path(meta["pairs"])
    src = W.read_sources(pairs)
    if src["pairs_sha1"] != meta["pairs_sha1"]:
        return f"trained on pairs SHA-1 {meta['pairs_sha1'][:10]}, the pair file is {src['pairs_sha1'][:10]}"
    why = W.rescreen_problem(pairs, "score", tablets)
    if why is not None:
        return why
    return W.tablet_problem(tablets, src, scoring=True, screened=W.rescreen(pairs)["guarded"])


def command(run: str, period: str | None) -> str:
    """The command that adds RUN's words (the viewer names it when a run has none)."""
    return f"uv run python {SCRIPT} {run} --period {period or 'PERIOD'}"


def reader_args(version: str | None, pin: str | None) -> list[str]:
    """The word worker's opt-in arguments from a selected read and its combined reader pin."""
    if pin is None or not pin or version not in ("v5", "v7"):
        raise ConfigError(reason="versioned words require reader_sha1 and v5 or v7 GOLD_PARSE")
    return ["--reader-parse", version, pin]


def config_period(cfg: dict[str, Any]) -> str | None:
    """The period a read's config records: the period its edge read resolved (edges.period, from its frozen set or
    READ_PERIOD), else its READ_PERIOD. None if it records neither."""
    period = (cfg.get("edges") or {}).get("period") or (cfg.get("env") or {}).get("READ_PERIOD")
    return str(period) if period else None


def read_period(run_dir: Path) -> str | None:
    """The period of the read in RUN_DIR (config_period). None if there is no config or no period."""
    from . import ondisk as OD
    cfg = OD.RunConfig.read_if(Path(run_dir) / "config.json")
    return config_period(cfg.as_dict()) if cfg is not None else None


def reader_binding(run_dir: Path, requested: tuple[str, str] | None = None) -> ORD.ReaderParse | None:
    """Bind the requested (parser, weights + vocabulary) to the reader, or verify its saved word record."""
    from . import ondisk as OD
    cfg = OD.RunConfig.read_if(run_dir / "config.json")
    saved = ((cfg.as_dict().get("words") or {}).get("reader_parse") if cfg is not None else None)
    if requested is None and saved is None:
        return None
    if requested is None:
        stamp = ORD.ReaderParse.from_dict(saved, str(run_dir / "config.json"))
    else:
        version, pin = requested
        stamp = ORD.ReaderParse.from_dict(dict(version=version, weights_vocab_sha1=pin,
                                               model_sha1=cfg.model_sha1 if cfg else None))
    if cfg is None or (cfg.model_sha1, cfg.weights_vocab_sha1) != (stamp.model_sha1, stamp.weights_vocab_sha1):
        raise StaleArtifactError(subject=run_dir.name, reason="reader parser does not match weights or vocabulary")
    return stamp


def check_word_reader(run_dir: Path, record: ORD.WordsRecord, source: str) -> None:
    """Check the stored word inputs even when a clone retains only their scores."""
    if record.reader_parse != reader_binding(run_dir):
        raise StaleArtifactError(subject=run_dir.name, reason=f"{source} and config.json disagree on reader parser")


def checked_words(run_dir: Path) -> ORD.RunWords | None:
    """Refuse to reuse words with a missing or mismatched reader binding on either side."""
    w = ORD.RunWords.read_if(run_dir / "words.json")
    if w is not None:
        check_word_reader(run_dir, w.record, "words.json")
    return w


def words_file(run_dir: Path) -> dict[str, Any] | None:
    """RUN_DIR's words.json (checked), or None when the run has no words."""
    w = checked_words(Path(run_dir))
    return w.as_dict() if w is not None else None


def status(run_dir: Path, root: Path | str | None = None) -> dict[str, Any]:
    """What the viewer says about a run's words: {has, model, period, how, record_model, current, why, command}.
    current: the words are from the period's word model of record as recorded now (False when that model changed
    since; None when the period has none or cannot be told). why: the reason a run without words cannot get them with
    the command (no word model for the period, an unknown period, or tablets that trained the model), else None.
    A portable read (runs/<run>/portable.json, cuneiform read) took its words from its release's word model, so the
    checkout's word model of record says nothing about it (current None) and add_words.py is not its command."""
    run_dir = Path(run_dir)
    w = words_file(run_dir)
    port = run_dir / "portable.json"
    if port.is_file():          # a portable read (cuneiform read): its words come from its release, not the checkout's
        read = OP.PortableRead.read(port)
        period = read.period
        skipped = (read.words or {}).get("skipped")
        why = ("read with --no-words (signs only): read it again without it for the words"
               if not skipped or skipped.startswith("--no-words") else skipped)
        return {"has": w is not None, "model": (w or {}).get("model"), "period": period, "how": "portable.json",
                "record_model": None, "current": None, "command": None,
                "why": None if w else why}
    period, how = period_of_run(run_dir, root)
    if period is None:          # a read of no frozen set names its period (face_read READ_PERIOD: the backlog, probes)
        from . import ondisk as OD
        cf = run_dir / "config.json"
        given = (OD.RunConfig.read(cf).as_dict().get("env") or {}).get("READ_PERIOD") if cf.is_file() else None
        period, how = (given, f"config.json READ_PERIOD ({how})") if given else (None, how)
    rec, why = None, None
    if period is not None:
        try:
            rec = entry(period, root)
        except NoWordModel as e:
            why = str(e)
    else:
        why = f"the run's period is unknown ({how})"
    if rec is not None and w is None:
        tabs = sorted(PS.pids(run_dir))
        try:
            g = guard(tabs, rec["model"])
        except (FileNotFoundError, ValueError) as e:      # the model or its sidecar is not on this machine
            g = None
            why = f"the word model's training texts cannot be checked here ({e})"
        if g:
            why = f"the {period} word model of record trained on this run's texts ({g}): its words would be leaked"
    cur = None if rec is None or w is None else w.get("model_sha1") == rec["model_sha1"]
    return {"has": w is not None, "model": (w or {}).get("model"), "period": period, "how": how,
            "record_model": (rec or {}).get("model"), "current": cur, "why": why,
            "command": command(run_dir.name, period)}


def targets(root: Path | str | None = None) -> list[tuple[str, str, str]]:
    """[(run, set code, why)] of every run that must carry words: each set's read of record and its README headline
    and also_reported runs (benchmark/reads_of_record.json, the one record of a set's runs: the viewer's old list,
    benchmark/current_sets.json, was deleted by IDEAS I-418).
    A set with no run (a pending first read) is left out: it has nothing to add words to."""
    from . import records as RC
    out: dict[str, tuple[str, str]] = {}
    for code, e in RC.records(root).items():
        if e.get("run"):
            out.setdefault(e["run"], (code, f"read of record ({e.get('role')})"))
        if e.get("headline"):
            out.setdefault(e["headline"], (code, "README headline row"))
        for x in e.get("also_reported") or []:
            out.setdefault(x["run"], (code, "also reported in the README"))
    return [(r, c, w) for r, (c, w) in out.items()]
