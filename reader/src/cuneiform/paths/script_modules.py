"""The scripts/ commands that now run as package modules (IDEAS I-665): each old path and the module that runs in its
place (`python -m <module>`, the same arguments). Records written before keep the old path, and the writers keep
writing it as their label (config.json and meta.json "script", a crop set's builder), so an old record and a new one
read alike; a command issued since names the module. Code that classifies a recorded or issued command reads it
through script_of or command, which give the old path for either form.

The moves ledger (IDEAS I-719): BY_PATH holds every scripts/ path whose logic moved into the package, and RETIRED_AT
the last commit that holds each such file that is gone (`6af02440c6:scripts/recog/add_words.py`). A record that cites
an old path bare stays as it is: repo_files.resolve gives the module's file, and the docs check accepts it
(tests/repo/test_docs.py). A scripts/ file that moved but runs as no package command is in BY_FILE (old path -> the
repo path of the file that holds its code now) and RETIRED_AT the same way: a library a moved command imports (now a
package module that is no command), or a file moved out of scripts/ as it is (a third-party model's runner in its own
venv, a setup helper run by hand: tools/ext/; an open-card study: studies/). face_infer.py and build_signlm.py are kept while an off-limits study runs them by path, so they have no
RETIRED_AT entry."""
from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

BY_PATH: dict[str, str] = {
    "scripts/recog/add_words.py": "cuneiform.word_layer",
    "scripts/recog/build_signlm.py": "cuneiform.sign_lm_fit",
    "scripts/recog/column_detect.py": "cuneiform.column_files",
    "scripts/recog/edition_atf.py": "cuneiform.edition_write",
    "scripts/recog/encoder_shape_probe.py": "cuneiform.encoder_shape_probe",
    "scripts/recog/epoch_gate.py": "cuneiform.epoch_gate",
    "scripts/recog/face_infer.py": "cuneiform.face_read",
    "scripts/recog/lm_sources.py": "cuneiform.lm_source_sidecars",
    "scripts/recog/recog_infer.py": "cuneiform.line_read",
    "scripts/recog/train_coldet.py": "cuneiform.column_detector_train",
    "scripts/recog/train_reading_tagger.py": "cuneiform.word_model_train",
    "scripts/recog/train_recog.py": "cuneiform.line_model_train",
    "scripts/data/build_crops.py": "cuneiform.crop_set_build",
    "scripts/data/view_select.py": "cuneiform.view_select",
    "scripts/release/build_release.py": "cuneiform.portable.release_build",
    # I-719 B4: the hand-run metric reports
    "scripts/metrics/by_formula.py": "cuneiform.formula_buckets",
    "scripts/metrics/face_seq_score.py": "cuneiform.surface_sequence",
    "scripts/metrics/formula_free.py": "cuneiform.formulafree_report",
    "scripts/metrics/iclr_bench_score.py": "cuneiform.iclr_bench",
    "scripts/metrics/edition_atf_eval.py": "cuneiform.edition_eval",
    "scripts/metrics/edition_sidecar.py": "cuneiform.edition_sidecar",
    "scripts/metrics/word_eval.py": "cuneiform.word_measure",
    # I-719 B5-B7: the corpus producers, the hand-run studies kept as tools, their libraries and the nightly timing check
    "scripts/data/build_ur3_stats.py": "cuneiform.ur3_stats",
    "scripts/data/crawl_atf_events.py": "cuneiform.atf_events",
    "scripts/studies/unread_markers.py": "cuneiform.unread_markers",
    "scripts/studies/mb_gold_census.py": "cuneiform.mb_gold_census",
    "scripts/studies/worst_tablets_census.py": "cuneiform.worst_tablets_census",
    "scripts/studies/backlog_census.py": "cuneiform.backlog_census",
    "scripts/studies/fragment_photos.py": "cuneiform.fragment_photos",
    "scripts/studies/detr_leakage.py": "cuneiform.detr_leakage",
    "scripts/studies/error_budget.py": "cuneiform.error_budget",
    "scripts/studies/precision_budget.py": "cuneiform.precision_budget",
    "scripts/studies/publication_risk.py": "cuneiform.publication_risk",
    "scripts/dev/timing_report.py": "cuneiform.timing_report",
    # I-719 B8, B9: the generated documents' builders and the layout tools of the strict checks
    "scripts/docs/build_all.py": "cuneiform.build_all",
    "scripts/docs/build_benchmark_index.py": "cuneiform.build_benchmark_index",
    "scripts/docs/build_featureflags.py": "cuneiform.build_featureflags",
    "scripts/docs/build_literature.py": "cuneiform.build_literature",
    "scripts/docs/build_progress.py": "cuneiform.build_progress",
    "scripts/docs/build_readme_scores.py": "cuneiform.build_readme_scores",
    "scripts/docs/build_runs_index.py": "cuneiform.build_runs_index",
    "scripts/dev/layout_checks.py": "cuneiform.layout_checks",
    "scripts/dev/relayout.py": "cuneiform.relayout",
    "scripts/dev/relayout_check.py": "cuneiform.relayout_check",
    # I-719 B10: the test-selection, timing and merge-driver tools of scripts/dev/
    "scripts/dev/testmap.py": "cuneiform.testmap",
    "scripts/dev/pytest_workers.py": "cuneiform.pytest_workers",
    "scripts/dev/timed.py": "cuneiform.timed",
    "scripts/dev/merge_docs.py": "cuneiform.merge_docs",
    "scripts/dev/merge_baseline.py": "cuneiform.merge_baseline",
}
_B12: dict[str, str] = {   # I-719 B12: a moved study -> the last commit that changed it at its old path
    "scripts/studies/i422_swaps.py": "6021264dc2",
    "scripts/studies/i592_frames.py": "9fe3724e37",
    # I-719 B13: the leaf studies held for the evalsets/latesets review in B12
    "scripts/studies/i061_passages.py": "b4d4eaebb9",
    "scripts/studies/i264_photos.py": "c9eb2d64c8",
    "scripts/studies/i264_texture.py": "eb248c2682",
    "scripts/studies/i294_cache.py": "f7fe653b7a",
    "scripts/studies/i294_geometry.py": "cd1aeedf7f",
    "scripts/studies/i294_score.py": "cd1aeedf7f",
    "scripts/studies/i344_agreement.py": "0791babb80",
    "scripts/studies/i344_boxes.py": "0791babb80",
    "scripts/studies/i344_counts.py": "c9eb2d64c8",
    "scripts/studies/i344_detector.py": "0791babb80",
    "scripts/studies/i344_local.py": "0791babb80",
    "scripts/studies/i344_records.py": "0791babb80",
    "scripts/studies/i344_report.py": "377310f4be",
    "scripts/studies/i356_compare.py": "6dcb7ccb17",
    "scripts/studies/i356_inventory.py": "6981251171",
    "scripts/studies/i356_labels.py": "6dcb7ccb17",
    "scripts/studies/i385_layout.py": "8941dbad4e",
    "scripts/studies/i385_photos.py": "dff33bbec1",
    "scripts/studies/i385_ruling.py": "c9eb2d64c8",
    "scripts/studies/i385_safe.py": "dff33bbec1",
    "scripts/studies/i427_bounds.py": "62fc1b6e78",
    "scripts/studies/i427_mix.py": "62fc1b6e78",
    "scripts/studies/i427_report.py": "62fc1b6e78",
    "scripts/studies/i427_source.py": "62fc1b6e78",
    "scripts/studies/i429_gap.py": "0791babb80",
    "scripts/studies/i429_score.py": "0791babb80",
    "scripts/studies/i465_sources.py": "d837da822b",
    "scripts/studies/i471_columns.py": "ccf3d5d702",
    "scripts/studies/i471_pair.py": "6b31c6c74f",
    "scripts/studies/i471_review.py": "aaad3cafc3",
    "scripts/studies/i541_numeral_design.py": "02010e3a4d",
    "scripts/studies/i541h_lmcompat.py": "f43c275ad8",
    "scripts/studies/i549_converter_v2.py": "d1c9b15f82",
    "scripts/studies/i549_relabel.py": "ee5a6c7cb8",
    "scripts/studies/i556_map.py": "f7fe653b7a",
    "scripts/studies/i556_map_blur.py": "f7fe653b7a",
    "scripts/studies/i556_map_stats.py": "f7fe653b7a",
    "scripts/studies/i556_occlusion.py": "f7fe653b7a",
    "scripts/studies/i556_summary.py": "f7fe653b7a",
    "scripts/studies/i557_decode.py": "1c29a57729",
    "scripts/studies/i557_internal.py": "f7fe653b7a",
    "scripts/studies/i557_lexicon_coverage.py": "f2184385d2",
    "scripts/studies/i557_record.py": "0791babb80",
    "scripts/studies/i583_exposure.py": "077a342d56",
    "scripts/studies/i583_swaps.py": "077a342d56",
    "scripts/studies/i637_manual.py": "42faf41c2a",
    "scripts/studies/i637_rows.py": "42faf41c2a",
    "scripts/studies/i637_sample.py": "42faf41c2a",
    "scripts/studies/i637_score.py": "42faf41c2a",
}
BY_FILE: dict[str, str] = {
    # I-719 B5, B6: the libraries of the moved studies (no command of their own)
    "scripts/studies/unread_detector.py": "src/cuneiform/unread_detector.py",
    "scripts/studies/mb_gold_remote.py": "src/cuneiform/mb_gold_remote.py",
    "scripts/studies/mb_gold_report.py": "src/cuneiform/mb_gold_report.py",
    "scripts/studies/sign_classes.py": "src/cuneiform/sign_classes.py",
    # I-719 B7: a third-party reader run in its own venv (and its converter, kept beside it) and the eBL DETR setup
    # helpers, run by hand (owner decision 4: keep NabuOCR in tools/ext/)
    "scripts/ext/nabuocr_infer.py": "tools/ext/nabuocr/nabuocr_infer.py",
    "scripts/ext/nabuocr_to_run.py": "tools/ext/nabuocr/nabuocr_to_run.py",
    "scripts/ext/ebl_detr_tools/abz_map.py": "tools/ext/ebl_detr/abz_map.py",
    "scripts/ext/ebl_detr_tools/eval_gt.py": "tools/ext/ebl_detr/eval_gt.py",
    "scripts/ext/ebl_detr_tools/slim_ckpt.py": "tools/ext/ebl_detr/slim_ckpt.py",
    # I-719 B8, B9: the progress page's template, beside its builder; the libraries of the strict checks and relayout
    "scripts/docs/progress_page.html": "src/cuneiform/progress_page.html",
    "scripts/dev/astwalk.py": "src/cuneiform/astwalk.py",
    "scripts/dev/reachability.py": "src/cuneiform/reachability.py",
    "scripts/dev/record_checks.py": "src/cuneiform/record_checks.py",
    "scripts/dev/relayout_rewrite.py": "src/cuneiform/relayout_rewrite.py",
    "scripts/dev/relayout_split.py": "src/cuneiform/relayout_split.py",
    "scripts/dev/structure_checks.py": "src/cuneiform/structure_checks.py",
    # I-719 B10: run_tests.py's libraries
    "scripts/dev/testoutput.py": "src/cuneiform/testoutput.py",
    "scripts/dev/testtiers.py": "src/cuneiform/testtiers.py",
    # I-719 B12, B13: open-card one-off studies imported by nothing outside their own group, moved as they are to the root
    # studies/ folder (owner decision 1, 2026-12-18)
    **{p: "studies/" + p.removeprefix("scripts/studies/") for p in _B12},
}
_I665 = "6af02440c6"                # I-665 part 2: the last commit with its wrappers
RETIRED_AT: dict[str, str] = {      # a gone path of BY_PATH or BY_FILE -> the last commit that holds it
    **{p: _I665 for p in BY_PATH if p.startswith(("scripts/recog/", "scripts/data/", "scripts/release/"))
       and p not in ("scripts/recog/face_infer.py", "scripts/recog/build_signlm.py")},
    "scripts/metrics/by_formula.py": "bf513752c0",
    "scripts/metrics/face_seq_score.py": "bf513752c0",
    "scripts/metrics/formula_free.py": "d0842c299f",
    "scripts/metrics/iclr_bench_score.py": "d1c9b15f82",
    "scripts/metrics/edition_atf_eval.py": "8144820a2b",
    "scripts/metrics/edition_sidecar.py": "c9eb2d64c8",
    "scripts/metrics/word_eval.py": "d1c9b15f82",
    "scripts/data/build_ur3_stats.py": "91e4ac07b4",
    "scripts/data/crawl_atf_events.py": "fd8f51b7f1",
    "scripts/studies/unread_markers.py": "8941dbad4e",
    "scripts/studies/unread_detector.py": "fe6a7197b5",
    "scripts/studies/mb_gold_census.py": "2166afec43",
    "scripts/studies/mb_gold_remote.py": "2166afec43",
    "scripts/studies/mb_gold_report.py": "2166afec43",
    "scripts/studies/worst_tablets_census.py": "d1c9b15f82",
    "scripts/studies/backlog_census.py": "8144820a2b",
    "scripts/studies/fragment_photos.py": "a0eaf67f78",
    "scripts/studies/detr_leakage.py": "6981251171",
    "scripts/studies/error_budget.py": "eb5ae18960",
    "scripts/studies/sign_classes.py": "d1c9b15f82",
    "scripts/studies/precision_budget.py": "b40e92db69",
    "scripts/studies/publication_risk.py": "b40e92db69",
    "scripts/dev/timing_report.py": "de64943abb",
    "scripts/ext/nabuocr_infer.py": "2d891dd36b",
    "scripts/ext/nabuocr_to_run.py": "b40e92db69",
    "scripts/ext/ebl_detr_tools/abz_map.py": "91e4ac07b4",
    "scripts/ext/ebl_detr_tools/eval_gt.py": "91e4ac07b4",
    "scripts/ext/ebl_detr_tools/slim_ckpt.py": "91e4ac07b4",
    "scripts/docs/build_all.py": "d0842c299f",
    "scripts/docs/build_benchmark_index.py": "91e4ac07b4",
    "scripts/docs/build_featureflags.py": "91e4ac07b4",
    "scripts/docs/build_literature.py": "91e4ac07b4",
    "scripts/docs/build_progress.py": "d4666414c7",
    "scripts/docs/build_readme_scores.py": "91e4ac07b4",
    "scripts/docs/build_runs_index.py": "5f7f37957c",
    "scripts/docs/progress_page.html": "53b0e5c1c7",
    "scripts/dev/layout_checks.py": "b4867bb468",
    "scripts/dev/relayout.py": "ae766c2fb7",
    "scripts/dev/relayout_check.py": "24d3f25253",
    "scripts/dev/astwalk.py": "18a6786428",
    "scripts/dev/reachability.py": "7187f758f3",
    "scripts/dev/record_checks.py": "7187f758f3",
    "scripts/dev/relayout_rewrite.py": "7187f758f3",
    "scripts/dev/relayout_split.py": "a8141e269a",
    "scripts/dev/structure_checks.py": "6981251171",
    "scripts/dev/testmap.py": "9483f4a60b",
    "scripts/dev/pytest_workers.py": "7187f758f3",
    "scripts/dev/timed.py": "7187f758f3",
    "scripts/dev/merge_docs.py": "f9f1498ab3",
    "scripts/dev/merge_baseline.py": "4113d16303",
    "scripts/dev/testoutput.py": "23ab342347",
    "scripts/dev/testtiers.py": "2da34d4cd7",
    **_B12,
}
BY_MODULE: dict[str, str] = {m: p for p, m in BY_PATH.items()}
_M_FORM = re.compile(r"^(?:\S*python[\d.]*(?:\.exe)?\s+)?-m\s+(\S+)")


def _dotted(path: str) -> str:
    return path.removesuffix(".py").replace("/", ".")


# a moved study's old `-m` module -> the module it runs as now (scripts.studies.i264_photos -> studies.i264_photos):
# a report's replay command `python -m scripts.studies.x ...` names the module, not the path BY_FILE maps; script_of
# gives its old path, which repo_files.resolve maps to the file now (I-719 B12, B13)
MOVED_MODULES: dict[str, str] = {_dotted(p): _dotted(f) for p, f in BY_FILE.items()
                                 if p.startswith("scripts/studies/") and f.startswith("studies/") and f.endswith(".py")}


def module_of(script: str) -> str | None:
    """The module that runs as SCRIPT: an old path of BY_PATH, whole or by its tail (`recog/face_infer.py`,
    `face_infer.py`); None for any other script."""
    s = script.replace("\\", "/").lstrip("./")
    if s in BY_PATH:
        return BY_PATH[s]
    hits = [m for p, m in BY_PATH.items() if p.endswith("/" + s)]
    return hits[0] if len(hits) == 1 else None


def module_file(script: str) -> str | None:
    """The repo path of the module that runs in place of SCRIPT, an old path of BY_PATH (`scripts/metrics/by_formula.py`
    -> `src/cuneiform/formula_buckets.py`), or the file that holds its code now, an old path of BY_FILE
    (`scripts/ext/nabuocr_to_run.py` -> `tools/ext/nabuocr/nabuocr_to_run.py`); None for any other path."""
    s = script.replace("\\", "/").removeprefix("./")
    if s in BY_FILE:
        return BY_FILE[s]
    mod = BY_PATH.get(s)
    return None if mod is None else "src/" + mod.replace(".", "/") + ".py"


def script_of(ref: str) -> str:
    """The script a recorded or issued REF names, as its old path: `-m M`, `python -m M ...` or the bare module M of
    BY_MODULE gives M's old path, and so does a moved study's old module (MOVED_MODULES: `-m scripts.studies.x` gives
    scripts/studies/x.py, which repo_files.resolve maps to studies/x.py); anything else is returned unchanged (an old
    record's path, another script, a module that never had a wrapper), so an old record classifies exactly as before."""
    s = ref.strip()
    m = _M_FORM.match(s.replace("\\", "/"))
    mod = str(m.group(1)) if m else s
    if mod in MOVED_MODULES:
        return mod.replace(".", "/") + ".py"
    return BY_MODULE.get(mod, ref)


def own_code_env(env: Mapping[str, str], root: Path) -> dict[str, str]:
    """ENV with ROOT's src first on PYTHONPATH: a module run as `python -m` from another working folder (a data root's
    checkout) imports the package of the checkout ROOT, as its wrapper there did (it put its own src first)."""
    return {**env, "PYTHONPATH": os.pathsep.join(filter(None, [str(root / "src"), env.get("PYTHONPATH")]))}


def command(argv: Sequence[str]) -> tuple[str, list[str]]:
    """(script, its arguments) of an issued command's ARGV, the words after the interpreter: `-m M ARG ...` names
    script_of(M), `PATH ARG ...` its PATH (backslashes as slashes); an empty ARGV names ""."""
    if len(argv) >= 2 and argv[0] == "-m":
        return script_of(argv[1]), list(argv[2:])
    return (str(argv[0]).replace("\\", "/"), list(argv[1:])) if argv else ("", [])
