"""Add edition-style words to an existing read (IDEAS I-293, I-306): the read path's word option, a post-read step so
the reader (face_infer.py) is not touched. For every tablet of runs/<RUN>, each predicted line's sign names go through
the period's word model (cuneiform.reading: values, determinatives, word ends) and are written as ATF words with the
indices of their signs (and the parts: separator, value, determinative, sign index) to runs/<RUN>/words.json, which
the viewer shows beside the signs (tools/viewer/viewer_core.recorded_words). words.json holds its own record (model
path and SHA-1, its pairs' SHA-1, the script, the commit, when), and config.json gets the same "words" record, which
read_diff.py does not compare (the decoded signs are unchanged). A run with no config.json (an old read, an external
system) stops unless --no-config says to keep the record in words.json alone. The words' scores and record go to
runs/<RUN>/word_scores.json (cuneiform.wordscores.write_scores, IDEAS I-603: committed for every finished run, while
words.json is committed for the runs of record only; a run never scored, such as a backlog read, is recorded as not
scored, with the reason).
--reader-parse VERSION WEIGHTS_VOCAB_SHA1 binds the word input to the selected reader and its sign parser.
The parser of the evaluation gold is independent. Unversioned calls cannot overwrite versioned words.
The model: --period CODE takes the word model of record of that period (benchmark/word_models.json, adopted on val by
IDEAS I-293; cuneiform.runwords); --model PATH any trained word model with its meta.json. A period with no word model
of record stops. Guard: a tablet whose text trained the word model stops the run (wordpairs.tablet_problem); a run
with an evaluation tablet (its words are scored) also stops when the model's pairs hold what today's guards refuse
(wordpairs.rescreen_problem, IDEAS I-566); a tablet that is no evaluation tablet (a draft of an unread tablet) needs no
more than the first.
--records: words for every run that must carry them (cuneiform.runwords.targets: each set's read of record, its README
headline and also_reported runs, and the viewer's current runs), each with its set's period's model; a run whose
words.json is already from that model is kept (--force rewrites it). A run whose tablets trained the word model gets
no words and a NO WORDS line (mb-test and mb-val2: tablets released to training by I-230 are in the MB pairs). A
missing run dir, or one with no prediction, is listed and the exit is 1.
The BiLSTM runs on the CPU (CUDA_VISIBLE_DEVICES is set to -1 before torch loads; an empty value does not hide the GPU on Windows).
Its engine is the model file's (IDEAS I-546): --model X.pt runs it in PyTorch, --model X.onnx (the tagger's ONNX export,
reading.TaggerNet.export_onnx, beside X.pt's X.meta.json and held to the SHA-1 it was exported from) in onnxruntime;
words.json's record names the ONNX engine ("engine").
The portable read (`cuneiform read`, IDEAS I-335) runs this with the release's word model: --sidecar-only (a release
ships the pairs' sidecar, the list of training texts, without the pairs; the sidecar is checked against the model's
meta.json) and --mark-trained (a tablet whose text trained the model gets its words too, and is listed with the reason
in words.json "trained", where the viewer says so: nothing in a portable read is scored, but a person judging the
words by eye should know they may be recalled rather than read). The sidecar may be the release's public copy (IDEAS
I-725, portable.word_sidecars: training ids only), taken on --sidecar-only alone; its record then has no "all_guarded".
--word-models FILE (with --records): the word models of FILE, a file of benchmark/word_models.json's form, instead of the
record: a job's proposed record (IDEAS I-596), whose words are written before the lead commits it.
usage: python -m cuneiform.word_layer RUN (--period CODE | --model PATH) [--runs DIR] [--no-config] [--sidecar-only] [--mark-trained]
       python -m cuneiform.word_layer --records [--runs DIR] [--force] [--dry-run] [--word-models FILE]"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast
import argparse
import os
import sys
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

from cuneiform.errors import ConfigError, CuneiformError, GuardError, MissingInputError, StaleArtifactError
from cuneiform.paths import repo_files as AR
from cuneiform.paths import code_state as CS
from cuneiform import edition as ED, evalsets as E, predstore as PS, reading as Rd, runwords as RW, wordpairs as W
from cuneiform import ondisk as OD, ondisk_reads as ORD
from cuneiform import wordscores as WS
from cuneiform.paths import data_root as dataroot
from cuneiform.paths.data_root import REPO as HERE
from cuneiform.rootswitch import use_data_root  # (the OGSL sign list under the data root, in a worktree)

RECORD = RW.path(HERE)


def record_entries(word_models: str | None) -> dict[str, dict[str, Any]]:
    """{period: entry} of the word models of record (benchmark/word_models.json), or of WORD_MODELS, a file of the same
    form: a job's proposed record (IDEAS I-596: the retrained models' words written before the lead commits the
    record; a job writes nothing into benchmark/)."""
    if word_models is None:
        return RW.models_of_record(HERE)
    return ORD.WordModels.read(Path(word_models)).as_dict()["periods"]


def model_of_record(code: str, entries: dict[str, dict[str, Any]] | None = None) -> str:
    """The period's word model of record (benchmark/word_models.json, or ENTRIES: record_entries); its file must be
    the recorded bytes."""
    entries = record_entries(None) if entries is None else entries
    if code not in entries:
        raise MissingInputError(reason=f"no word model of record for period {code!r} (the record has "
                                       f"{', '.join(sorted(entries))}): train one (python -m "
                                       "cuneiform.word_model_train), choose it on val (IDEAS I-293) and record it "
                                       "before its reads can carry words", ids=(code,))
    e = entries[code]
    meta = Rd.word_model_meta(E.repo_path(e["model"]))
    if meta["model_sha1"] != e["model_sha1"]:
        raise StaleArtifactError(reason=f"{e['model']} is SHA-1 {meta['model_sha1'][:10]}, {RECORD.name} records "
                                        f"{e['model_sha1'][:10]}", path=str(e["model"]))
    return cast("str", e["model"])


def tablet_words(pred: dict[str, Any], model: Any, *, reader_parse: str | None = None) -> list[dict[str, Any]]:
    out = []
    for ln in pred["lines"]:
        signs = ED.line_signs(ln["atf"], gold_parse=reader_parse)
        words = Rd.sign_words(signs, model.predict(signs)) if signs else []
        out.append({"surface": ln["surface"], "column": ln.get("column"), "label": ln.get("label"), "words": words})
    return out


def run_tablets(run_dir: Path) -> list[str]:
    """The tablets of the run folder RUN_DIR with a prediction, sorted by name."""
    return sorted(PS.pids(run_dir))


def model_sources(meta: dict[str, Any], sidecar_only: bool = False) -> dict[str, Any]:
    """The training texts of the word model whose meta.json is META (its pairs' sidecar), checked against the meta's
    SHA-1s. sidecar_only: a model release ships the sidecar without the pairs (IDEAS I-335: no transliterations are
    redistributed), so the sidecar is checked against the model's meta.json (the pairs' SHA-1 and the ids' SHA-1 it
    recorded at training) instead of against the pair file; a meta.json without the ids' SHA-1 stops. Only here, with
    sidecar_only, is the release's public copy of the sidecar taken (wordpairs.read_portable_sources, IDEAS I-725: its
    training side alone, no guarded ids); without it the research sidecar is required (wordpairs.read_sources)."""
    if sidecar_only and "sidecar" in meta:             # a release since I-753: the sidecar's install path
        f = installed_sidecar(meta["sidecar"], dataroot.data_dir())
        src = W.read_public_sidecar(f)
    else:                                               # research, or a release before I-753: next to the pairs
        pairs = E.repo_path(meta["pairs"])
        f = W.sources_path(pairs)
        src = W.read_portable_sources(pairs) if sidecar_only else W.read_sources(pairs)
    if src["pairs_sha1"] != meta["pairs_sha1"]:
        raise StaleArtifactError(reason=f"{f} belongs to pairs SHA-1 {src['pairs_sha1'][:10]}, the word model "
                                        f"trained on {meta['pairs_sha1'][:10]}", path=str(f))
    if sidecar_only and "sources_ids_sha1" not in meta:
        raise StaleArtifactError(subject=str(meta.get('model')),
                                 reason="its meta.json records no sources_ids_sha1, so a sidecar without its pairs "
                                        "cannot be checked (retrain it with python -m cuneiform.word_model_train)")
    if "sources_ids_sha1" in meta and src["ids_sha1"] != meta["sources_ids_sha1"]:
        raise StaleArtifactError(reason=f"the sidecar {f} lists other texts (ids SHA-1 "
                                        f"{src['ids_sha1'][:10]}) than the word model trained on "
                                        f"({meta['sources_ids_sha1'][:10]})")
    return src


def installed_sidecar(rel: object, root: Path) -> Path:
    """The sidecar a release's word meta.json names by REL, its install path relative to the data root ROOT. REL must
    be a relative path that stays inside ROOT: an absolute path, a drive, a '..' part or a path that resolves outside
    ROOT (a link) stops."""
    s = rel if isinstance(rel, str) else ""
    parts = PurePosixPath(s.replace("\\", "/")).parts
    if not s or s.startswith(("/", "\\")) or PureWindowsPath(s).drive or ".." in parts:
        raise ConfigError(subject="word model meta.json", setting="sidecar",
                          reason=f"sidecar {rel!r} is not a relative path inside the data root")
    f = root.joinpath(*parts)
    if not f.resolve().is_relative_to(root.resolve()):
        raise ConfigError(subject="word model meta.json", setting="sidecar",
                          reason=f"sidecar {rel!r} resolves to {f.resolve()}, outside the data root {root}")
    return f


def trained_tablets(tabs: list[str], src: dict[str, Any]) -> list[str]:
    """The tablets of TABS (view pseudo-tablets <pid>__v<k> count as their tablet) whose text trained the model."""
    ids = set(src["ids"])
    return [t for t in tabs if t.split("__v")[0] in ids]


@dataclass(frozen=True)
class WordOptions:
    config: bool = True
    sidecar_only: bool = False
    mark_trained: bool = False
    reader_parse: tuple[str, str] | None = None


def add_words(run_dir: Path, model_path: str, config: bool = True, sidecar_only: bool = False,
              mark_trained: bool = False) -> dict[str, Any]:
    """Write RUN_DIR/words.json with MODEL_PATH and record it (in words.json, and in config.json). config=False: the
    run has no config.json and the record stays in words.json (stated by the caller); a run without one stops
    otherwise. A tablet whose text trained the model stops the run (its words would look better than they are), unless
    mark_trained: then it gets its words too, and words.json lists it under "trained" with the reason (the portable
    read, which scores nothing: a collaborator may read a published tablet on purpose, and wants its words; the mark
    tells whoever judges them by eye that they may be recalled rather than read). sidecar_only: see model_sources."""
    return write_words(run_dir, model_path, WordOptions(config, sidecar_only, mark_trained))


def _requested_reader(run_dir: Path, requested: tuple[str, str] | None) -> ORD.ReaderParse | None:
    if requested is None:
        old = RW.checked_words(run_dir)
        if (old is not None and old.record.reader_parse is not None) or RW.reader_binding(run_dir) is not None:
            raise StaleArtifactError(subject=run_dir.name, reason="versioned words require --reader-parse to rewrite")
        return None
    return RW.reader_binding(run_dir, requested)


def write_words(run_dir: Path, model_path: str, options: WordOptions) -> dict[str, Any]:
    """Apply the requested reader parser before predicting any words."""
    has_cfg = (run_dir / "config.json").exists()
    if options.config and not has_cfg:
        raise MissingInputError(reason=f"{run_dir / 'config.json'} missing: a run without its reader's config cannot "
                                       "record its words there (--no-config keeps the record in words.json alone)",
                                path=str(run_dir / 'config.json'))
    binding = _requested_reader(run_dir, options.reader_parse)
    meta = Rd.word_model_meta(E.repo_path(model_path))
    src = model_sources(meta, options.sidecar_only)
    tabs = run_tablets(run_dir)
    trained = trained_tablets(tabs, src)
    if trained and not options.mark_trained:
        raise CuneiformError(subject=run_dir.name, reason=f"{W.tablet_problem(tabs, src, scoring=False)}",
                             ids=tuple(sorted(trained)))
    if not options.sidecar_only and {t.split("__v")[0] for t in tabs} & W.guarded_eval_ids():   # scored words (I-566)
        why = W.rescreen_problem(E.repo_path(meta["pairs"]), "words", tabs)
        if why is not None:
            raise GuardError(subject=run_dir.name, reason=why, guard="evaluation-text")
    why = (f"its transliteration trained the word model ({src['pairs']}): its words may be recalled rather than read, "
           "so they look better than the model reads an unseen tablet")
    if "form" in src:
        why = "This text was used to train or select the word model. Its words may be recalled from that text."
    marked = dict.fromkeys(trained, why)
    model = Rd.load_word_model(E.repo_path(model_path))
    preds = PS.preds(run_dir, only=tabs)
    words = {p: tablet_words(preds[p], model, reader_parse=binding.version if binding else None) for p in tabs}
    commit = CS.commit(HERE)      # stops with git's reason when there is none (I-446)
    # a release's public sidecar (I-725) has no guarded ids: no all_guarded, which would test membership of the
    # evaluation side; its record says which sidecar was checked (ondisk_reads.WordsRecord holds the two together)
    public = src.get("form") == W.PUBLIC_SOURCES_FORM
    guarded = {} if public else {"all_guarded": not ({t.split("__v")[0] for t in tabs} - set(src["guarded"]))}
    checked = ORD.PUBLIC_SIDECAR_CHECK if public else "sidecar against meta.json" if options.sidecar_only else "pair file"
    rec = {"model": model_path, "model_sha1": meta["model_sha1"], "kind": meta["kind"], "code": meta["code"],
           "pairs_sha1": meta["pairs_sha1"], "file": "words.json", "tablets": len(tabs), **guarded,
           "trained": sorted(marked), "pairs_checked": checked,
           **({"reader_parse": binding.as_dict()} if binding is not None else {}),
           "script": "scripts/recog/add_words.py", "commit": commit,
           "written": time.strftime("%Y-%m-%d %H:%M"),
           **({"engine": model.info} if isinstance(model, Rd.OnnxTagger) else {})}   # I-546: the ONNX engine ran
    # the words are scored before anything is kept (IDEAS I-603): a scoring that stops leaves the run as it was
    pending = run_dir / "words.json.pending"
    try:
        ORD.RunWords.write(pending, {"model": model_path, "model_sha1": meta["model_sha1"], "record": rec,
                                     "tablets": words, "trained": marked})
        scores = WS.compute_scores(run_dir, pending)
        pending.replace(run_dir / "words.json")
    finally:
        pending.unlink(missing_ok=True)
    if has_cfg:
        OD.RunConfig.set_post_read(run_dir / "config.json", "words", rec)    # only the words record changes
    WS.write_scores(run_dir, scores)      # word_scores.json: committed where words.json is not
    return rec


def records(runs: Path, force: bool, dry: bool, word_models: str | None = None) -> int:
    """Words for every target run (cuneiform.runwords.targets); returns the exit code (1 when a run is missing, its
    period's word model's pairs fail today's guards, runwords.pairs_problem, or its words cannot be scored:
    wordscores.compute_scores stopped, and the run is left as it was)."""
    missing, stopped = [], []
    entries = record_entries(word_models)
    for run, code, why in RW.targets(HERE):
        d = AR.run_dir(run, runs=runs)
        if PS.layout(d) is None:       # no run dir, or no prediction in it
            missing.append(f"{run} ({code}, {why})")
            continue
        period = RW.period_of_set(code, HERE)
        model = model_of_record(period, entries)
        w = RW.words_file(d)
        sha = entries[period]["model_sha1"]
        if w is not None and w.get("model_sha1") == sha and not force:
            print(f"{run}: words current ({model}): kept")
            continue
        cfg = (d / "config.json").exists()
        note = "" if cfg else " (no config.json: the record stays in words.json)"
        why_not = RW.guard(run_tablets(d), model)
        if why_not not in (None, ""):                    # words from a model that trained on these texts would look better than they are
            print(f"NO WORDS: {run} ({code}, {why}): {why_not}: the viewer says so")
            continue
        stale = RW.pairs_problem(run_tablets(d), model)  # the model's pairs fail today's guards (I-566): a stop
        if stale is not None:
            stopped.append(f"{run} ({code}, {why}): {stale}")
            continue
        if dry:
            print(f"{run}: would add words from {model} ({code}, {period}; {why}){note}")
            continue
        try:
            rec = add_words(d, model, config=cfg)
        except SystemExit as e:                          # its words cannot be scored (I-603): the run is left as it was
            stopped.append(f"{run} ({code}, {why}): {e}")
            continue
        print(f"{run}: words for {rec['tablets']} tablets from {model} ({code}, {period}; {why}){note}")
    for m in missing:
        print(f"MISSING run dir: {m}")
    for m in stopped:
        print(f"STOPPED (rebuild the pairs and retrain): {m}")
    return 1 if missing or stopped else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--period", choices=sorted(W.PERIODS)); g.add_argument("--model")
    g.add_argument("--records", action="store_true", help="every read of record, headline and current run")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--no-config", action="store_true", help="the run has no config.json: record in words.json only")
    ap.add_argument("--reader-parse", nargs=2, metavar=("VERSION", "WEIGHTS_VOCAB_SHA1"),
                    help="tokenize this run with its verified reader's parser (requires config.json)")
    ap.add_argument("--force", action="store_true", help="--records: rewrite current words too")
    ap.add_argument("--dry-run", action="store_true", help="--records: list and guard-check, write nothing")
    ap.add_argument("--word-models", default=None,
                    help="--records: the models from this file (benchmark/word_models.json's form: a job's proposed "
                         "record, I-596) instead of the record")
    ap.add_argument("--sidecar-only", action="store_true",
                    help="a model from a release: its pairs' sidecar is there without the pairs, so it is checked "
                         "against the model's meta.json (cuneiform read)")
    ap.add_argument("--mark-trained", action="store_true",
                    help="a tablet whose text trained the model gets its words and is listed in words.json 'trained' "
                         "instead of stopping the run (cuneiform read, which scores nothing)")
    a = ap.parse_args()
    use_data_root()
    runs = Path(a.runs) if a.runs else AR.runs_root(HERE)
    if a.reader_parse and (a.records or a.no_config):
        ap.error("--reader-parse needs one run with config.json")
    if a.records:
        if a.run:
            ap.error("--records takes no RUN")
        sys.exit(records(runs, a.force, a.dry_run, a.word_models))
    if a.word_models:
        ap.error("--word-models goes with --records")
    if not a.run or not (a.period or a.model):
        ap.error("RUN and one of --period / --model (or --records)")
    run_dir = AR.run_dir(a.run, runs=runs)
    if PS.layout(run_dir) is None:
        raise MissingInputError(reason=f"{run_dir} has no prediction", path=str(run_dir))
    requested = tuple(a.reader_parse) if a.reader_parse else None
    opts = WordOptions(not a.no_config, a.sidecar_only, a.mark_trained, requested)
    rec = write_words(run_dir, a.model or model_of_record(a.period), opts)
    print(f"{a.run}: words for {rec['tablets']} tablets from {rec['model']} -> {run_dir / 'words.json'}"
          + (" (no config.json: the record is in words.json)" if a.no_config else "")
          + (f"; marked: {len(rec['trained'])} texts in the word model source list ({', '.join(rec['trained'])})"
             if rec["trained"] else ""))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # a CPU step: never a CUDA context beside a GPU job
    main()
