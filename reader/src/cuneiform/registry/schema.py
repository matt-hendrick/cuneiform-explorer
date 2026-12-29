"""The registry's schema (IDEAS I-217): the tables and their columns, what each cached table is built
from and keyed by (DEPENDS, CODE_DEPS, COMMON_CODE, CODE_OF; registry.code_keys), the cache's settings,
and the small helpers every module of the registry shares."""
from __future__ import annotations

from pathlib import Path

import duckdb

from cuneiform import evalsets as E
from cuneiform import predstore as PRED
from cuneiform.paths.data_root import REPO


ROOT = REPO
CACHE_VERSION = "1"
CACHE_ENV = "CUNEIFORM_REGISTRY_CACHE"     # another cache dir (a scratch copy for a benchmark, a test); default <data>/registry/cache
# Cache versions side by side (IDEAS I-333): a part lives in <cache>/<table>/<code key[:16]>/, so two checkouts (or a job
# pinned to an older commit) whose code differs for a table each keep their own parts instead of overwriting each
# other's on every switch. At most VERSIONS_KEPT code versions per table are kept: when a new one is first written, the
# least recently used others beyond the bound are deleted (each version dir's .used file is touched once per process
# that reads it). A dir another process holds open is left for a later pass. Parts of the flat layout before I-333
# (<cache>/<table>/<part>.parquet, still read by older checkouts) are never touched.
# One cache serves every checkout reading its data root (the main checkout, a worktree with CUNEIFORM_DATA set, a job's
# worktree), whose logs/, runs/ and jobs/ differ: a prune deletes a part only when no checkout has its sources
# (Registry._prune), and a part deleted under a reader anyway rebuilds its table once (PartsGone; IDEAS I-397).
# In the code key of the cheap tables a checkout without the I-397 prune emptied for the others (traces and
# comparisons: a worktree has no logs/; runs: its runs/ is its own): their parts moved to a version dir that such code
# never writes or prunes. The costly ones built from runs/ (scores, line_align: ~20 min to rebuild) keep theirs, and a
# part deleted under a reader rebuilds its table once (PartsGone).
PRUNE_SHARED = "I-397"
VERSIONS_ENV = "CUNEIFORM_REGISTRY_VERSIONS"

TABLES: dict[str, list[tuple[str, str]]] = {
    "sets": [("set_code", "VARCHAR"), ("role", "VARCHAR"), ("pid", "VARCHAR"), ("source", "VARCHAR")],
    "faces": [("face_set", "VARCHAR"), ("pid", "VARCHAR"), ("face", "VARCHAR"), ("col", "VARCHAR"), ("band", "VARCHAR"),
              ("n_lines", "INTEGER"), ("n_signs", "INTEGER"), ("h", "INTEGER"), ("w", "INTEGER")],
    "tablets": [("pid", "VARCHAR"), ("gold_signs", "INTEGER"), ("n_lines", "INTEGER"), ("max_face_lines", "INTEGER"),
                ("n_columns_max", "INTEGER"), ("long_face_signs", "INTEGER"), ("multicol_signs", "INTEGER"),
                ("other_surface_signs", "INTEGER"), ("object", "VARCHAR")],
    "labels": [("pid", "VARCHAR"), ("key", "VARCHAR"), ("value", "VARCHAR"), ("source", "VARCHAR")],
    "issues": [("pid", "VARCHAR"), ("kind", "VARCHAR"), ("note", "VARCHAR"), ("source", "VARCHAR")],
    "scores": [("run", "VARCHAR"), ("pid", "VARCHAR"), ("pred_signs", "INTEGER"), ("matched_pred", "INTEGER"),
               ("gold_visible", "INTEGER"), ("matched_visible", "INTEGER"), ("kind", "VARCHAR")],
    "unscored": [("run", "VARCHAR"), ("kind", "VARCHAR"), ("reason", "VARCHAR")],
    "unbuildable": [("table_name", "VARCHAR"), ("run", "VARCHAR"), ("kind", "VARCHAR"), ("reason", "VARCHAR")],
    "record_scores": [("run", "VARCHAR"), ("pid", "VARCHAR"), ("pred_signs", "INTEGER"), ("matched_pred", "INTEGER"),
                      ("gold_visible", "INTEGER"), ("matched_visible", "INTEGER"), ("kind", "VARCHAR")],
    "runs": [("run", "VARCHAR"), ("script", "VARCHAR"), ("model", "VARCHAR"), ("source_run", "VARCHAR"),
             ("lm_path", "VARCHAR"), ("lm_alpha", "DOUBLE"), ("lm_beta", "DOUBLE"), ("commit", "VARCHAR"),
             ("written", "VARCHAR"), ("scored_at", "VARCHAR"), ("n_tablets", "INTEGER"), ("sign_p", "DOUBLE"),
             ("sign_r", "DOUBLE"), ("sign_f1", "DOUBLE"), ("recall_readable", "DOUBLE"), ("frozen_set", "VARCHAR"),
             ("n_missing", "INTEGER"), ("n_extra", "INTEGER"), ("config", "VARCHAR"), ("kind", "VARCHAR"),
             ("set_code", "VARCHAR"), ("set_code_how", "VARCHAR"), ("gold_parse", "VARCHAR"),
             # the sign error rate and transliteration CER of runs/<run>/ser.json (cuneiform.ser, IDEAS I-343)
             ("ser", "DOUBLE"), ("ser_lo", "DOUBLE"), ("ser_hi", "DOUBLE"), ("ser_control", "DOUBLE"),
             ("cer", "DOUBLE"), ("cer_lo", "DOUBLE"), ("cer_hi", "DOUBLE"), ("cer_control", "DOUBLE")],
    "records": [("set_code", "VARCHAR"), ("role", "VARCHAR"), ("set_role", "VARCHAR"), ("run", "VARCHAR"),
                ("model", "VARCHAR"), ("lm", "VARCHAR"), ("decode", "VARCHAR"), ("since", "VARCHAR"),
                ("finding", "VARCHAR"), ("readme_row", "VARCHAR"), ("note", "VARCHAR"),
                ("n_all", "INTEGER"), ("f1_all", "DOUBLE"), ("n_clean", "INTEGER"), ("f1_clean", "DOUBLE"),
                ("clean_how", "VARCHAR")],
    "recipe": [("period", "VARCHAR"), ("side", "VARCHAR"), ("key", "VARCHAR"), ("value", "VARCHAR"),
               ("per_job", "VARCHAR"), ("finding", "VARCHAR"), ("since", "VARCHAR"), ("scope", "VARCHAR"),
               ("note", "VARCHAR")],
    "record_recipe": [("set_code", "VARCHAR"), ("period", "VARCHAR"), ("run", "VARCHAR"), ("made", "VARCHAR"),
                      ("status", "VARCHAR"), ("deviations", "VARCHAR"), ("predates", "VARCHAR"),
                      ("same_day", "VARCHAR"), ("after", "VARCHAR"), ("unknown", "VARCHAR")],
    "models": [("model", "VARCHAR"), ("kind", "VARCHAR"), ("encoder", "VARCHAR"), ("arch", "VARCHAR"),
               ("data_dirs", "VARCHAR"),
               ("data_fingerprints", "VARCHAR"), ("data_rows", "INTEGER"), ("n_train", "INTEGER"),
               ("val_pids_n", "INTEGER"), ("val_pids_sha1", "VARCHAR"), ("init", "VARCHAR"), ("init_kind", "VARCHAR"),
               ("encoder_init", "VARCHAR"), ("init_carries", "VARCHAR"), ("exclude_pids", "VARCHAR"),
               ("seed", "INTEGER"), ("epochs", "INTEGER"),
               ("lr_scale", "DOUBLE"), ("keep", "VARCHAR"), ("keep_epochs", "INTEGER"), ("val_from", "VARCHAR"),
               ("max_cells", "INTEGER"), ("train_frac", "DOUBLE"), ("exclude_faces", "VARCHAR"),
               ("cr_ctc", "DOUBLE"), ("scale_blank", "VARCHAR"), ("channels_last", "BOOLEAN"),
               ("blank_init", "VARCHAR"), ("ctc_prior", "DOUBLE"), ("dctc", "VARCHAR"), ("production", "VARCHAR"),
               ("masking", "VARCHAR"), ("ctc_shortcut", "DOUBLE"), ("wildcard_ctc", "VARCHAR"),
               ("env_other", "VARCHAR"),
               ("best_ser", "DOUBLE"), ("kept_epoch", "INTEGER"), ("averaged_epochs", "VARCHAR"), ("kept_ser", "DOUBLE"), ("train_s", "DOUBLE"),
               ("steps_per_epoch", "INTEGER"), ("vocab_size", "INTEGER"), ("vocab_sha1", "VARCHAR"),
               ("junk_tokens", "INTEGER"), ("lineage_source", "VARCHAR"), ("unfinished", "VARCHAR"),
               ("recipe_source", "VARCHAR"),
               ("job", "VARCHAR"), ("job_how", "VARCHAR"), ("commit", "VARCHAR"), ("log", "VARCHAR"),
               ("trained", "VARCHAR")],
    "epochs": [("model", "VARCHAR"), ("epoch", "INTEGER"), ("loss", "DOUBLE"), ("val_ser", "DOUBLE"),
               ("train_s", "DOUBLE"), ("steps", "INTEGER"), ("s_per_step", "DOUBLE"), ("source", "VARCHAR"),
               ("val_by_period", "VARCHAR")],
    "vocab": [("model", "VARCHAR"), ("idx", "INTEGER"), ("token", "VARCHAR"), ("junk", "BOOLEAN")],
    "lineage": [("model", "VARCHAR"), ("ancestor", "VARCHAR"), ("depth", "INTEGER"), ("via", "VARCHAR"),
                ("ancestor_source", "VARCHAR"), ("data_dirs", "VARCHAR")],
    "traces": [("model", "VARCHAR"), ("log", "VARCHAR"), ("line", "INTEGER"), ("script", "VARCHAR"),
               ("env", "VARCHAR"), ("argv", "VARCHAR"), ("job", "VARCHAR"), ("env_why", "VARCHAR")],
    "comparisons": [("control", "VARCHAR"), ("arm", "VARCHAR"), ("allow", "VARCHAR"), ("log", "VARCHAR"),
                    ("line", "INTEGER"), ("job", "VARCHAR"), ("kind", "VARCHAR"), ("detail", "VARCHAR")],
    "catalogue": [("snapshot", "VARCHAR"), ("pid", "VARCHAR"), ("designation", "VARCHAR"), ("period", "VARCHAR"),
                  ("genre", "VARCHAR"), ("subgenre", "VARCHAR"), ("language", "VARCHAR"), ("provenience", "VARCHAR"),
                  ("museum_no", "VARCHAR"), ("photo_up", "VARCHAR"), ("lineart_up", "VARCHAR"),
                  ("date_entered", "VARCHAR"), ("date_updated", "VARCHAR"), ("primary_publication", "VARCHAR"),
                  ("dates_referenced", "VARCHAR"), ("object_preservation", "VARCHAR"),
                  ("translation_source", "VARCHAR"), ("collection", "VARCHAR"), ("object_type", "VARCHAR")],
    "copies": [("list", "VARCHAR"), ("eval_id", "VARCHAR"), ("copy_id", "VARCHAR"), ("source", "VARCHAR")],
    "pool": [("pid", "VARCHAR"), ("kind", "VARCHAR"), ("source", "VARCHAR")],
    # the findings (IDEAS I-304): live from notebook/findings/F-NNNN.md, never cached
    "findings": [("id", "VARCHAR"), ("date", "VARCHAR"), ("status", "VARCHAR"), ("superseded_by", "VARCHAR"),
                 ("title", "VARCHAR"), ("decision", "VARCHAR"), ("replaces", "VARCHAR"), ("periods", "VARCHAR"),
                 ("cards", "VARCHAR"), ("sets", "VARCHAR"), ("models", "VARCHAR"), ("runs", "VARCHAR"),
                 ("sources", "VARCHAR"), ("file", "VARCHAR"), ("bytes", "INTEGER")],
    "finding_links": [("finding", "VARCHAR"), ("kind", "VARCHAR"), ("target", "VARCHAR")],
    # line-level and photo tables (IDEAS I-224)
    "gold_lines": [("pid", "VARCHAR"), ("idx", "INTEGER"), ("surface", "VARCHAR"), ("column", "VARCHAR"),
                   ("label", "VARCHAR"), ("span", "INTEGER"), ("n_signs", "INTEGER"), ("n_visible", "INTEGER"),
                   ("unknown_position", "BOOLEAN"), ("face", "VARCHAR")],
    "gold_faces": [("pid", "VARCHAR"), ("face", "VARCHAR"), ("gold_lines", "INTEGER"), ("rows", "INTEGER"),
                   ("cols", "INTEGER"), ("space", "INTEGER")],
    "pred_lines": [("run", "VARCHAR"), ("pid", "VARCHAR"), ("idx", "INTEGER"), ("surface", "VARCHAR"),
                   ("column", "VARCHAR"), ("label", "VARCHAR"), ("n_signs", "INTEGER"), ("conf", "DOUBLE"),
                   ("mean_conf", "DOUBLE"), ("min_conf", "DOUBLE"), ("y_min", "DOUBLE"), ("y_max", "DOUBLE"),
                   ("n_xy", "INTEGER")],
    "line_align": [("run", "VARCHAR"), ("pid", "VARCHAR"), ("gold_idx", "INTEGER"), ("gold_key", "VARCHAR"),
                   ("pred_idx", "INTEGER"), ("sim", "DOUBLE"), ("gold_signs", "INTEGER"), ("matched_signs", "INTEGER"),
                   ("pred_signs", "INTEGER"), ("face", "VARCHAR"), ("shown", "BOOLEAN"), ("lost", "BOOLEAN"),
                   ("merged_into", "INTEGER"), ("edge", "VARCHAR")],
    "face_scale": [("faces_dir", "VARCHAR"), ("detr_dir", "VARCHAR"), ("detr_k", "DOUBLE"), ("pid", "VARCHAR"),
                   ("face", "VARCHAR"), ("crop_w", "INTEGER"), ("crop_h", "INTEGER"), ("crop_ox", "INTEGER"),
                   ("crop_oy", "INTEGER"), ("n_boxes", "INTEGER"), ("detr_n", "INTEGER"), ("est_n", "INTEGER"),
                   ("note", "VARCHAR")],
    "scale": [("run", "VARCHAR"), ("pid", "VARCHAR"), ("face", "VARCHAR"), ("scale_kind", "VARCHAR"),
              ("n_used", "INTEGER"), ("detr_line_estimate", "INTEGER"), ("n_boxes", "INTEGER"),
              ("gold_lines", "INTEGER"), ("gold_rows", "INTEGER"), ("gold_cols", "INTEGER"), ("gold_space", "INTEGER"),
              ("crop_h", "INTEGER"), ("crop_oy", "INTEGER"), ("nscale_mult", "DOUBLE")],
    "jobs": [("run", "VARCHAR"), ("name", "VARCHAR"), ("job", "VARCHAR"), ("card", "VARCHAR"), ("card_how", "VARCHAR"),
             ("log", "VARCHAR"), ("started", "VARCHAR"), ("ended", "VARCHAR"), ("started_ts", "DOUBLE"),
             ("ended_ts", "DOUBLE"), ("duration_s", "DOUBLE"), ("gpu_hours", "DOUBLE"), ("exit", "INTEGER"),
             ("job_done", "BOOLEAN"), ("how", "VARCHAR"), ("status", "VARCHAR")],
    "photos": [("pid", "VARCHAR"), ("path", "VARCHAR"), ("kind", "VARCHAR"), ("px_w", "INTEGER"), ("px_h", "INTEGER"),
               ("kb", "DOUBLE"), ("dpi", "INTEGER"), ("q0", "DOUBLE"), ("software", "VARCHAR"), ("camera", "VARCHAR"),
               ("exif_year", "VARCHAR"), ("source", "VARCHAR"), ("n_views", "INTEGER"), ("bg_grey", "DOUBLE"),
               ("view", "VARCHAR"), ("view_w", "INTEGER"), ("view_h", "INTEGER"), ("obverse_lines", "INTEGER"),
               ("px_per_line", "DOUBLE"), ("scale", "DOUBLE"), ("mask_frac", "DOUBLE"), ("exp_mean", "DOUBLE"),
               ("exp_std", "DOUBLE"), ("p2", "DOUBLE"), ("p98", "DOUBLE"), ("clip_hi", "DOUBLE"),
               ("clip_lo", "DOUBLE"), ("saturation", "DOUBLE"), ("relief", "DOUBLE"), ("fine_ratio", "DOUBLE"),
               ("coherence", "DOUBLE"), ("macro", "DOUBLE"), ("museum_no", "VARCHAR"), ("collection", "VARCHAR")],
    # the corpus coverage view (IDEAS I-238): cached parts, then the live view over them
    "corpus_atf": [("snapshot", "VARCHAR"), ("pid", "VARCHAR"), ("lines", "INTEGER"), ("signs", "INTEGER"),
                   ("visible", "INTEGER"), ("atf_lang", "VARCHAR"), ("words", "INTEGER"), ("sux_words", "INTEGER"),
                   ("akk_words", "INTEGER"), ("other_words", "INTEGER"), ("error", "VARCHAR")],
    "ebl_fragments": [("ebl_id", "VARCHAR"), ("cdli", "VARCHAR"), ("museum_no", "VARCHAR"), ("script_period", "VARCHAR"),
                      ("genre", "VARCHAR"), ("has_photo", "BOOLEAN"), ("lines", "INTEGER"), ("signs", "INTEGER"),
                      ("visible", "INTEGER"), ("atf_lang", "VARCHAR"), ("words", "INTEGER"), ("sux_words", "INTEGER"),
                      ("akk_words", "INTEGER"), ("other_words", "INTEGER"), ("error", "VARCHAR"), ("source", "VARCHAR")],
    "photo_evidence": [("id", "VARCHAR"), ("kind", "VARCHAR"), ("outcome", "VARCHAR"), ("local", "BOOLEAN"),
                       ("source", "VARCHAR"), ("note", "VARCHAR")],
    "line_sets": [("line_set", "VARCHAR"), ("pid", "VARCHAR"), ("rows", "INTEGER")],
    "face_drops": [("face_set", "VARCHAR"), ("pid", "VARCHAR"), ("samples", "INTEGER"), ("reasons", "VARCHAR"),
                   ("source", "VARCHAR")],
    # every run's predictions as written (IDEAS I-312): live views over runs/*/preds.parquet
    "predictions": [("run", "VARCHAR"), ("pid", "VARCHAR"), ("line", "INTEGER"), ("surface", "VARCHAR"),
                    ("column", "VARCHAR"), ("label", "VARCHAR"), ("atf", "VARCHAR"), ("sign_conf", "DOUBLE[]"),
                    ("conf", "DOUBLE"), ("sign_xy", "DOUBLE[][]"), ("xy_frame", "VARCHAR"), ("extra", "VARCHAR")],
    "prediction_tablets": [("run", "VARCHAR"), ("pid", "VARCHAR"), ("reader", "VARCHAR"), ("faces_read", "VARCHAR[]"),
                           ("n_lines", "INTEGER"), ("extra", "VARCHAR")],
    "object_keys": [("snapshot", "VARCHAR"), ("rid", "VARCHAR"), ("key", "VARCHAR")],
    # every read's per-stratum diagnostics (IDEAS I-519): live over runs/*/strata.parquet (cuneiform.strata)
    "strata": [("run", "VARCHAR"), ("pid", "VARCHAR"), ("control", "BOOLEAN"), ("kind", "VARCHAR"),
               ("value", "VARCHAR"), ("g", "BIGINT"), ("m", "BIGINT"), ("d", "BIGINT"), ("s", "BIGINT"),
               ("p", "BIGINT"), ("mp", "BIGINT"), ("num", "BIGINT"), ("den", "BIGINT")],
    # every read's transcription scorecard counts (IDEAS I-627): live over runs/*/scorecard.parquet (cuneiform.scorecard)
    "scorecard": [("run", "VARCHAR"), ("pid", "VARCHAR"), ("arm", "VARCHAR"), ("grp", "VARCHAR"), ("metric", "VARCHAR"),
                  ("value", "BIGINT")],
    "corpus": [("id", "VARCHAR"), ("id_kind", "VARCHAR"), ("snapshot", "VARCHAR"), ("in_2022", "BOOLEAN"),
               ("in_2026", "BOOLEAN"), ("designation", "VARCHAR"), ("period", "VARCHAR"), ("genre", "VARCHAR"),
               ("subgenre", "VARCHAR"), ("language", "VARCHAR"), ("provenience", "VARCHAR"), ("museum_no", "VARCHAR"),
               ("collection", "VARCHAR"), ("collection_from", "VARCHAR"), ("object_type", "VARCHAR"),
               ("atf_snapshot", "VARCHAR"), ("atf_lines", "INTEGER"), ("atf_signs", "INTEGER"),
               ("atf_visible", "INTEGER"), ("atf_signs_2022", "INTEGER"), ("atf_signs_2026", "INTEGER"),
               ("atf_lang", "VARCHAR"), ("atf_error", "VARCHAR"), ("lang_from", "VARCHAR"), ("words", "INTEGER"),
               ("sux_share", "DOUBLE"), ("akk_share", "DOUBLE"), ("tagged_share", "DOUBLE"),
               ("photo_asset", "BOOLEAN"), ("lineart_asset", "BOOLEAN"), ("main_photo", "VARCHAR"),
               ("detail_photo", "VARCHAR"), ("lineart", "VARCHAR"), ("photo_kind", "VARCHAR"), ("photo_by", "VARCHAR"),
               ("ebl_ids", "VARCHAR"), ("ebl_n", "INTEGER"), ("ebl_cdli", "VARCHAR"), ("ebl_period", "VARCHAR"),
               ("linked_ebl_period", "VARCHAR"),
               ("ebl_genre", "VARCHAR"), ("ebl_photo", "VARCHAR"), ("ebl_lines", "INTEGER"), ("ebl_signs", "INTEGER"),
               ("translit", "VARCHAR"), ("usable_photo", "BOOLEAN"), ("downloaded", "BOOLEAN"),
               ("local_photos", "VARCHAR"), ("face_sets", "VARCHAR"), ("pseudo_face_sets", "VARCHAR"),
               ("line_sets", "VARCHAR"), ("held_out", "VARCHAR"), ("exclusion", "VARCHAR"), ("dropped", "VARCHAR"),
               ("status", "VARCHAR"), ("backlog_status", "VARCHAR"), ("photo_state", "VARCHAR"),
               ("reader_period", "VARCHAR"), ("same_object_used", "VARCHAR"), ("new_trainable", "BOOLEAN"),
               ("new_photo_only", "BOOLEAN"), ("ocr_period", "VARCHAR"), ("edition_source", "VARCHAR"),
               ("oracc_projects", "VARCHAR"), ("bdtns_id", "VARCHAR"), ("edition_reference", "VARCHAR"),
               ("edition_status", "VARCHAR")],
}
# The tables built per run (IDEAS I-368, I-382): each run's rows are built on their own, so a run whose input is missing
# or unreadable (UNBUILT_ERRORS) never stops the table for every other run. It is left out of the table and listed in
# unbuildable (table_name, run, kind, reason; Registry.unbuilt), ensure says so on stderr, and a query of that run calls
# Registry.require_built(table, run), which stops with the reason. A table built from another one's rows lists the
# runs left out of that one too (face_scale and scale: a detr read whose scores or runs row could not be built).
# record_scores is built from the scores parts: its runs are listed under scores (the unscored table).
RUN_TABLES = ("scores", "runs", "line_align", "pred_lines", "face_scale", "scale", "predictions", "prediction_tablets")
# a missing or unreadable input of one run (a file gone or half-written, a DETR_DIR deleted, predictions in both layouts,
# a Parquet file DuckDB cannot read); anything else is a bug and stops the table
UNBUILT_ERRORS = (SystemExit, OSError, ValueError, KeyError, PRED.PredStoreError, duckdb.IOException,
                  duckdb.InvalidInputException)
# tables a table is built from (registered first)
DEPENDS = {"sets": ("faces",), "pool": ("sets",), "models": ("traces",), "epochs": ("models",), "vocab": ("models",),
           "lineage": ("models",), "scale": ("runs", "scores", "face_scale", "gold_faces"), "photos": ("catalogue",),
           "face_scale": ("runs", "scores"), "record_recipe": ("records", "runs"),
           "unscored": ("scores",), "record_scores": ("records",),
           "unbuildable": RUN_TABLES,
           "object_keys": ("catalogue", "ebl_fragments"),
           "corpus": ("catalogue", "corpus_atf", "ebl_fragments", "photo_evidence", "faces", "line_sets", "object_keys",
                      "face_drops")}
# The code each cached table is computed by (IDEAS I-241): a table's parts are rebuilt when its own code changes, not
# on any edit of this file. Its code key hashes, with docstrings left out (ast.dump: comments, docstrings and layout do
# not count), the definitions in this file that CODE_DEPS lists for it, those of COMMON_CODE (every table), the
# schema (TABLES) of the tables the part holds, and CODE_OF's modules (the whole module); ast.dump differs between
# Python minor versions, so the key names the version (another Python rebuilds once). tests/registry/test_registry_codekey.py
# checks the lists against the code: it follows the calls of the listed code, here and through the modules they call,
# and fails on a name of this file in neither the list, COMMON_CODE nor CACHE_PLUMBING, on a module reached that is in
# neither CODE_OF nor CODE_OF_WAIVED, and on getattr / Registry.<x> in listed code; code_defs stops on a definition it
# cannot index (inside an `if`, a tuple assignment). Not followed: a method called on an object (x.method()), whose
# module is reached when its class or the function returning it is.
CODE_DEPS = {
    "faces": ("_t_faces", "_per_set", "face_rows"),
    "tablets": ("_t_tablets", "tablet_row", "gold_text", "_ogsl_file", "OGSL"),
    "scores": ("_t_scores", "_score_parts", "run_kind"),
    "runs": ("_t_runs", "run_row", "run_kind", "_rates", "PRUNE_SHARED"),
    "catalogue": ("_t_catalogue",),
    "traces": ("_t_traces", "trace_rows", "parse_trace", "trace_model", "job_of_log", "job_script", "TRAIN_SCRIPTS",
               "TRAIN_MODULES", "names_trainer", "_ENV_TOK",
               "trace_env", "_trace_assignment", "assignment_forms", "_exported", "_xdepth", "_XTRACE", "_EXPORTS",
               "_SH_VAL", "RECIPE_ENV", "PRUNE_SHARED"),
    "comparisons": ("_t_comparisons", "comparison_rows", "job_of_log", "_cols", "PRUNE_SHARED"),
    "models": ("_t_models", "model_tables", "grep_jobs", "junk_token", "parse_train_log", "_num", "face_arch",
               "blank_init_rule", "ARCH_KEYS", "RECIPE_ENV", "NOT_RECIPE_ENV", "_STEP", "_EPOCH", "_EPOCH_RECOG",
               "_EPOCH_PERIOD", "train_log", "_BACKFILL_LOG", "RENAMES"),
    "gold_lines": ("_t_gold_lines", "gold_tables", "_cols", "_ogsl_file", "OGSL"),
    "line_align": ("_t_line_align", "line_tables", "run_kind", "_cols", "_ogsl_file", "OGSL"),
    "face_scale": ("_t_face_scale", "_detr_reads", "face_scale_rows", "under", "_cols"),
    "photos": ("_t_photos", "photo_rows_many", "photo_rows", "PHOTO_BUCKETS", "PHOTO_SNAPSHOT", "_cols", "_ogsl_file",
               "OGSL"),
    "jobs": ("_t_jobs", "job_rows", "job_card", "_JOB_CARD", "_cols"),
    # the corpus coverage view (IDEAS I-238); the live corpus table itself is not cached
    "corpus_atf": ("_t_corpus_atf", "ATF_BUCKETS", "_ogsl_file", "OGSL"),
    "ebl_fragments": ("_t_ebl_fragments", "EBL_EXPORT", "EBL_DELTA", "_ogsl_file", "OGSL"),
    "photo_evidence": ("_t_photo_evidence",),
    "line_sets": ("_t_line_sets", "_per_set", "line_set_rows", "_cols"),
    "face_drops": ("_t_face_drops", "_cols"),
    "object_keys": ("_t_object_keys", "object_key_rows", "record_keys", "EBL_EXPORT", "EBL_DELTA"),
}
# in every table's key: the cache writer (the casts and the recorded sources), the paths it records, the roots and the
# sign list a registry reads with (__init__, _ogsl: atf.REF), the workers' setup
COMMON_CODE = ("_write", "rel", "__init__", "_ogsl", "_worker_init", "_atf_ref")
# names the listed code uses that compute nothing that is cached: when a part is computed and how it is stored or
# found (the recorded file lists are compared on every query anyway), the schema (hashed per table), constants of paths
CACHE_PLUMBING = frozenset({
    "cached", "cached_many", "_fresh", "_prune", "_view_parts", "_register", "ensure", "note", "rows", "df",
    "execute", "tables_in", "_abs", "_stat", "_code_key", "_replace", "_CODE_KEYS", "Registry", "TABLES", "WORKERS",
    "ROOT", "UNIT", "CACHE_VERSION", "CODE_DEPS", "CODE_OF", "COMMON_CODE", "CACHE_PLUMBING", "CODE_OF_WAIVED",
    "DEPENDS", "CACHE_ENV", "VERSIONS_ENV", "VERSIONS_KEPT", "TABLE_PART", "_vdir", "_vpath", "_USED",
    # which runs a table could not build and why (I-382): their rows are not written, so nothing cached depends on it
    "per_run", "cannot_build", "unbuilt", "UNBUILT_ERRORS", "RUN_TABLES",
    # where a part's file is, which parts a prune may delete, and the check that a view's parts exist (I-397)
    "RC", "_own", "_source_exists"})
# the modules of the package each table's code calls, hashed whole (a change rebuilds the table)
CODE_OF = {"tablets": ("src/cuneiform/atf.py", "src/cuneiform/tokenoptions.py", "src/cuneiform/oslentries.py", "src/cuneiform/textkinds.py"),
           # the typed records (IDEAS I-418): the readers of summary.json, config.json and meta.json check their shape
           # scores: scorecache.cache_matches checks a cache's stamp against its summary's gold revision (evalsets, I-524)
           "scores": ("src/cuneiform/runs.py", "src/cuneiform/predstore.py", "src/cuneiform/ondisk_base.py",
                      "src/cuneiform/ondisk_files.py", "src/cuneiform/evalsets.py", "src/cuneiform/scorecache.py",
                      "src/cuneiform/scorestamp.py"),
           "runs": ("src/cuneiform/records.py", "src/cuneiform/predstore.py", "src/cuneiform/ondisk.py",
                    "src/cuneiform/ondisk_base.py", "src/cuneiform/ondisk_files.py", "src/cuneiform/edges.py",
                    "src/cuneiform/settings/edge_versions.py", "src/cuneiform/nearcopyflip.py",
                    "src/cuneiform/ondisk_reads.py",
                    "src/cuneiform/paths/script_modules.py"),   # run_row: a recorded script in either form (I-665)
           # parse_trace and trace_env: a trainer traced by its retired path or as python -m (I-665)
           "traces": ("src/cuneiform/paths/script_modules.py",),
           "models": ("src/cuneiform/evalsets.py", "src/cuneiform/registry/model_state.py", "src/cuneiform/statept.py",
                      "src/cuneiform/ondisk.py", "src/cuneiform/ondisk_base.py", "src/cuneiform/plannedlineage.py",
                      "src/cuneiform/facefilter.py", "src/cuneiform/ondisk_files.py",
                      "src/cuneiform/ondisk_vocab.py"),   # a model's vocab.json (VocabFile, I-418)
           "catalogue": ("src/cuneiform/corpus.py",),
           "faces": ("src/cuneiform/facetarget.py",),   # face_rows: a target's signs less <x> (I-537's two retired sets)
           # the comparison line forms (modelstate.comparison: reg.py diff, epoch gate, curve_vs)
           "comparisons": ("src/cuneiform/registry/model_state.py",),
           # runs.parsed_gold and score.ordered: the gold parse and line order (missing before I-241's check)
           "gold_lines": ("src/cuneiform/atf.py", "src/cuneiform/tokenoptions.py", "src/cuneiform/oslentries.py", "src/cuneiform/lineloss.py", "src/cuneiform/runs.py",
                          "src/cuneiform/score.py"),
           # evalsets: runs.faces_dir resolves FACES_DIR (repo_path), which sets the shown surfaces; records (with the
           # ondisk and edges it reaches): a gold version's corrected gold files, named by a run's config.json (I-367)
           "line_align": ("src/cuneiform/atf.py", "src/cuneiform/tokenoptions.py", "src/cuneiform/oslentries.py", "src/cuneiform/score.py", "src/cuneiform/lineloss.py",
                          "src/cuneiform/runs.py", "src/cuneiform/evalsets.py", "src/cuneiform/predstore.py",
                          "src/cuneiform/records.py", "src/cuneiform/ondisk.py", "src/cuneiform/edges.py",
                          "src/cuneiform/ondisk_base.py", "src/cuneiform/ondisk_files.py",
                          "src/cuneiform/settings/edge_versions.py", "src/cuneiform/nearcopyflip.py"),
           "face_scale": ("src/cuneiform/lineloss.py", "src/cuneiform/reader/face_arrays.py", "src/cuneiform/lineseg.py",
                          "src/cuneiform/imaging.py", "src/cuneiform/facecrops.py"),
           "photos": ("src/cuneiform/registry/photo_measures.py", "src/cuneiform/imaging.py",
                      "src/cuneiform/atf.py", "src/cuneiform/tokenoptions.py", "src/cuneiform/oslentries.py"),
           # read_state / load / parse: the runner's records and QUEUE.md's lines are read by its parsers; each
           # run's own log by runlogs (I-444)
           "jobs": ("src/cuneiform/notebook/work_queue.py", "src/cuneiform/runner/run_logs.py"),
           # I-238: the parse and the language count (corpusview); SNAPSHOTS and the ATF file name (corpus)
           "corpus_atf": ("src/cuneiform/registry/corpus_texts.py", "src/cuneiform/atf.py", "src/cuneiform/tokenoptions.py", "src/cuneiform/oslentries.py", "src/cuneiform/corpus.py"),
           "ebl_fragments": ("src/cuneiform/registry/corpus_texts.py", "src/cuneiform/atf.py", "src/cuneiform/eblnumbers.py",
                             "src/cuneiform/tokenoptions.py", "src/cuneiform/oslentries.py"),
           "photo_evidence": ("src/cuneiform/registry/photo_evidence.py",),
           # I-402: the tablet_drops.jsonl reader (its row check)
           "face_drops": ("src/cuneiform/tabletdrops.py",),
           # I-297: the same-object keys (museumkeys, through evalsets: museum_keys_v2, object_keys_v3) of the catalogue's
           # rows and the eBL fragments', which corpus.py and corpusview.py read (a change to a reader changes the rows keyed)
           "object_keys": ("src/cuneiform/evalsets.py", "src/cuneiform/museumkeys.py", "src/cuneiform/corpus.py",
                           "src/cuneiform/registry/corpus_texts.py")}
# modules a table's code reaches (directly or through the modules it calls; tests/registry/test_registry_codekey.py follows the
# calls) only to find its inputs, never to compute rows: what they return is in the part's recorded file list or its
# `extra`, so a change that matters is seen as changed sources
DATAROOT_WHY = ("data_dir, REPO: where the data root and the checkout are (IDEAS I-326, I-417); the files found under "
                "them are the part's file list")
ARCHIVE_WHY = ("where an archived job, log or card lives (cuneiform.paths.repo_files, I-352): the files found are the part's "
               "file list")
BENCH_WHY = "where a benchmark file lives (I-287): the files found are the part's file list"
_CODE_STAMP = {
    "src/cuneiform/paths/code_state.py": "Record.write's code stamp (I-393): the tables only read records",
    "src/cuneiform/paths/portable_source.py": "Portable code identity (I-688) used only to stamp writes",
}
RUNS_WHY = ("where a run lives (cuneiform.paths.repo_files: runs/record/, active/, archive/<yyyy-mm>/, I-369): the "
            "runs found are the part's file list")
ERRORS_WHY = ("the refusal kinds (cuneiform.errors, I-588): raised on a missing or stale input, they stop the build "
              "and never compute a row")
# the eBL fragments fetched since the export (ondisk_sources.EblDeltaSource's not_in_export, I-418): the list read
# names the files of the part, which are its recorded file list (with SOURCE.json itself)
_EBL_DELTA_WHY = "the eBL delta's SOURCE.json (I-418): its not_in_export names the part's files, its recorded file list"
EBL_DELTA_WAIVED = {"src/cuneiform/ondisk_sources.py": _EBL_DELTA_WHY, "src/cuneiform/ondisk_typed.py": _EBL_DELTA_WHY,
                    "src/cuneiform/ondisk_base.py": _EBL_DELTA_WHY, "src/cuneiform/errors.py": ERRORS_WHY,
                    **_CODE_STAMP,
                    "src/cuneiform/paths/job_output.py": "Record.write's guard on a job's outputs (I-488): the tables "
                                                         "only read"}
# the moves ledger (IDEAS I-719), reached through repo_files: resolve maps a moved scripts/ path to its module, and no
# table but runs and traces (which list it in CODE_OF: they read recorded scripts through it) resolves a scripts/ path
LEDGER_WAIVED = {"src/cuneiform/paths/script_modules.py": "repo_files.resolve's moves ledger (I-719): no table "
                                                         "resolves a scripts/ path"}
CODE_OF_WAIVED = {
    "tablets": {"src/cuneiform/evalsets.py": "frozen_sets: the tablets and set files are the part's file list",
                "src/cuneiform/setcatalogue.py": "the set catalogue (I-441): which sets frozen_sets lists and their files, the part's file list",
                "src/cuneiform/paths/repo_files.py": "where a benchmark file lives (I-287): the files found are the part's file list",
                "src/cuneiform/paths/data_root.py": DATAROOT_WHY},
    "runs": {"src/cuneiform/evalsets.py": "frozen_sets: their fingerprint is the part's extra",
             "src/cuneiform/setcatalogue.py": "the set catalogue (I-441): which sets frozen_sets lists, their "
                                              "fingerprint the part's extra",
             "src/cuneiform/paths/data_root.py": DATAROOT_WHY, "src/cuneiform/paths/repo_files.py": BENCH_WHY + "; " + RUNS_WHY,
             **_CODE_STAMP,
             "src/cuneiform/paths/job_output.py": "Record.write's guard on a job's outputs (I-488): the tables only read"},
    "face_scale": {"src/cuneiform/evalsets.py": "repo_path (under): the resolved files are the part's file list",
                   "src/cuneiform/paths/data_root.py": DATAROOT_WHY, **LEDGER_WAIVED, "src/cuneiform/paths/repo_files.py": BENCH_WHY + "; " + RUNS_WHY},
    "models": {"src/cuneiform/paths/data_root.py": DATAROOT_WHY, **LEDGER_WAIVED, "src/cuneiform/paths/repo_files.py": BENCH_WHY + "; " + ARCHIVE_WHY,
               "src/cuneiform/errors.py": ERRORS_WHY,
               **_CODE_STAMP,
               "src/cuneiform/paths/job_output.py": "Record.write's guard on a job's outputs (I-488): the tables only read"},
    "traces": {"src/cuneiform/paths/repo_files.py": BENCH_WHY + "; " + ARCHIVE_WHY,
               "src/cuneiform/paths/data_root.py": DATAROOT_WHY},
    "comparisons": {**LEDGER_WAIVED, "src/cuneiform/paths/repo_files.py": BENCH_WHY + "; " + ARCHIVE_WHY,
                    "src/cuneiform/paths/data_root.py": DATAROOT_WHY},
    "jobs": {"src/cuneiform/paths/repo_files.py": ARCHIVE_WHY + "; a queue line's job name (job_name, I-525: a rule on "
                                                  "the line's text, no file read)"},
    "scores": {"src/cuneiform/errors.py": ERRORS_WHY, "src/cuneiform/paths/data_root.py": DATAROOT_WHY, "src/cuneiform/http.py": "ROOT: runs.RUNS, the default runs dir (the registry passes its own)",
               "src/cuneiform/paths/repo_files.py": RUNS_WHY, **_CODE_STAMP,
               "src/cuneiform/paths/job_output.py": "Record.write's guard on a job's outputs (I-488): the tables only read"},
    "line_align": {"src/cuneiform/errors.py": ERRORS_WHY, "src/cuneiform/http.py": "ROOT: runs.RUNS, the default runs dir (the registry passes its own)",
                   "src/cuneiform/setcatalogue.py": "the set catalogue (I-441): which sets frozen_sets lists and their files, the part's file list",
                   "src/cuneiform/paths/data_root.py": DATAROOT_WHY, **LEDGER_WAIVED, "src/cuneiform/paths/repo_files.py": BENCH_WHY + "; " + RUNS_WHY,
                   **_CODE_STAMP,
                   "src/cuneiform/paths/job_output.py": "Record.write's guard on a job's outputs (I-488): the tables only read"},
    "catalogue": {"src/cuneiform/paths/data_root.py": DATAROOT_WHY},
    "corpus_atf": {"src/cuneiform/paths/data_root.py": DATAROOT_WHY},
    "object_keys": {"src/cuneiform/paths/data_root.py": DATAROOT_WHY, **EBL_DELTA_WAIVED},
    # atf, runs and corpusview reach dataroot for atf.REF and runs.GOLD / IMG: where the sign list and gold are
    "gold_lines": {"src/cuneiform/paths/data_root.py": DATAROOT_WHY},
    "photos": {"src/cuneiform/paths/data_root.py": DATAROOT_WHY},
    "ebl_fragments": {"src/cuneiform/paths/data_root.py": DATAROOT_WHY, **EBL_DELTA_WAIVED},
}
# the tables one cached part holds, by its first table (what cached / cached_many are called with)
PART_TABLES = {t: (t,) for t in CODE_DEPS} | {"models": ("models", "epochs", "vocab", "lineage"),
                                              "gold_lines": ("gold_lines", "gold_faces"),
                                              "line_align": ("line_align", "pred_lines")}
TABLE_PART = {t: tables for tables in PART_TABLES.values() for t in tables}     # a cached table -> the part holding it
OGSL = Path("ogsl") / "ogsl" / "ogsl-sl.json"


def kind_of(gold: int | None, long_s: int | None, multi_s: int | None) -> str:
    """Kind of text, the 4fd99a9e0e:scripts/metrics/by_kind.py rule: long | multicol | other ("?" without gold counts)."""
    if gold is None:
        return "?"
    return "long" if (long_s or 0) * 2 > gold else "multicol" if (multi_s or 0) * 2 > gold else "other"


def _atf_ref() -> Path:
    from cuneiform import atf as A
    return Path(A.REF)


def _worker_init(ref: str) -> None:
    """A cached_many worker: one OpenCV thread, and the parent's sign list (atf.REF: the parse names signs with it)."""
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass
    from cuneiform import atf as A
    if Path(A.REF) != Path(ref):
        A.REF = Path(ref)
        A._osl_index.cache_clear(); A._osl_signs.cache_clear()


def _cols(t: str) -> list[str]:
    return [c for c, _ in TABLES[t]]


def under(data: Path, p: str) -> Path:
    """A run config's path ("data/ext/detr_out/ob_val") under the registry's data root, anything else as
    evalsets.repo_path resolves it (never against the working directory)."""
    parts = [x for x in str(p).replace("\\", "/").split("/") if x not in ("", ".")]
    return Path(data).joinpath(*parts[1:]) if parts and parts[0] == "data" else E.repo_path(p)
