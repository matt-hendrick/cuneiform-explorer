"""The registry (IDEAS I-217): one live query layer over the repository's source files, in an in-process DuckDB.

Nothing here is a source of truth. Every table is either read from its source files when it is queried (frozen sets,
labels, issues, copy lists, backlog ids) or computed from them by the existing functions (evalsets, atf,
textkinds, runs, corpus) and cached as Parquet under <data>/registry/cache/<table>/<code>/<part>.parquet (<code>: the
part's code key, so checkouts whose code differs keep their versions side by side, at most VERSIONS_KEPT per table;
$CUNEIFORM_REGISTRY_CACHE moves the cache). Each cached
part records the size and mtime of every file it was computed from (<part>.key.json) and is rebuilt, with a message
on stderr, the first time it is queried after one of them changed. So there is nothing to rebuild by hand and no
snapshot to go stale; deleting the cache only costs the time to recompute it (the gold counts of ~3,000 tablets and
the 367k face rows: a few minutes; everything else seconds).

Tables (registered when a query names them; `TABLES` lists the columns):
  sets       (set_code, role, pid, source)  frozen evaluation lists (evalsets.frozen_sets: role test / val / probe /
             dev) and every training face set (role train_face, one row per tablet)
  faces      (face_set, pid, face, col, band, n_lines, n_signs, h, w)   every row of data/faces_*/index.jsonl
  tablets    (pid, gold_signs, n_lines, max_face_lines, n_columns_max, long_face_signs, multicol_signs,
             other_surface_signs, object)   gold counts of every evaluation tablet (textkinds.kinds rule)
  labels     (pid, key, value, source)      catalogue-style labels of the benchmark label files
  issues     (pid, kind, note, source)      benchmark/tablet_issues.jsonl plus the issue lists (swaps, seals, twins)
  scores     (run, pid, pred_signs, matched_pred, gold_visible, matched_visible, kind)   every scored run
             (scorecache.cached_tablet_scores: the run's score cache, never re-scored here): kind 'run', or 'diag' for a
             diagnostic read (runs/_diag_*); the other runs whose name starts with "_" are inputs, not scored reads.
             Queries about the reported runs filter kind = 'run'. A run whose per-tablet scores cannot be read is not
             in it: it is in unscored, with the reason (IDEAS I-368)
  unscored   (run, kind, reason)   each run with a summary.json whose per-tablet scores could not be read (the cache
             is derived and not in git: a run made in a worktree and merged, a fresh clone), the reason naming the
             command that regenerates them. One such run no longer stops the scores of every other run; a query of
             one run's scores calls Registry.require_scored(run), which stops with the reason
  unbuildable (table_name, run, kind, reason)   the same for every table built per run (RUN_TABLES: scores, runs,
             line_align / pred_lines, face_scale, scale, predictions / prediction_tablets; IDEAS I-382): a run whose
             input is missing or unreadable (a deleted DETR_DIR, a half-written summary.json, an unreadable
             preds.parquet) is left out of that table and listed here with the reason, ensure says so on stderr,
             and Registry.require_built(table, run) stops a query of that run with the reason. Querying it builds
             every table of RUN_TABLES (reg.py status lists them)
  record_scores  the scores rows of the reads of record only (the records table's runs with a summary.json, from the
             same cached parts): the Results page needs these runs alone; a record run that cannot be read is in
             Registry.score_errors (and in unscored)
  runs       one row per runs/<run> with a summary.json or config.json: script, model, LM, beta, commit, sign
             P / R / F1, coverage; kind ('run', 'diag' for _diag_*, 'input' for the other _*); set_code and
             set_code_how: the frozen set it reads, as config.json records it ("recorded") or inferred from its
             tablet ids (records.infer_set_code: exact, or the only set holding them all; else NULL and why);
             gold_parse: the gold parse its summary.json was scored under (atf.GOLD_PARSES; "v0" for a summary
             written before the field, NULL without a summary; IDEAS I-260)
  records    (set_code, role, set_role, run, model, lm, decode, since, finding, readme_row, note, n_all, f1_all, n_clean,
             f1_clean, clean_how)   the reads of record, each on all its tablets and its clean subset (I-474:
             benchmark/records/clean_subsets_i474.json; n_clean null: unknown, clean_how says why)
             (this checkout's benchmark/reads_of_record.json, as the frozen sets; cuneiform.records): role record |
             headline | also_reported
  recipe     (period, side, key, value, per_job, finding, since, scope, note)   the current recipe per period
             (benchmark/current_recipe.json, cuneiform.recipe; IDEAS I-265): one row per setting (scope "period"),
             per set's own value ("set <code>") and per exception key ("exception <id>")
  record_recipe (set_code, period, run, made, status, deviations, predates, same_day, after, unknown)   each read of
             record against the current recipe (recipe.record_rows over the records and runs tables): on recipe |
             predates adoptions | off recipe (a deviation on a setting adopted before the read) | settings unknown |
             pending first read. Both are live (read when queried, never cached: no code key, nothing to rebuild)
  models     one row per data/models/<m>: recipe (data dirs and fingerprints, init, seed, epochs, LR_SCALE, KEEP and
             the options), kept / best val SER, training time, vocabulary size and hash, lineage source, the
             producing job and how it was found (see model_rows); init_carries, what its init gave it (all, heads,
             widened, trunk); unfinished, NULL once meta.json is written, else where it stands (state.pt's epoch, a
             gate's STOP_AFTER stop)
  epochs     (model, epoch, loss, val_ser, train_s, steps, s_per_step, source, val_by_period)   meta.json epoch_ser /
             epoch_train_s / period_ser and the epoch lines of the training log (train_log: logs/train_<m>.log, else
             logs/train_<its name before 2026-11-23>.log (ob-face-00: train_face_ob0.log), else the one log its
             lineage backfill entry names (ur3-crnn-05b: train_v5b.log)); val_by_period:
             a multi-period model's val SER per period (JSON {period: SER}; I-079's PERIODS), else NULL
  vocab      (model, idx, token, junk)      every vocabulary entry; junk = cp1252-garbled UTF-8 ("Ã—" for "×")
  lineage    (model, ancestor, depth, via, ancestor_source)   evalsets.model_lineage walked to the root (an
             unfinished model: its state.pt's lineage record); what each init carried over is the child's models
             "init_carries" (all, heads, widened, trunk: init_carries)
  traces     (model, log, line, script, env, argv, job, env_why)   every traced training command (`set -x`) in
             logs/*.log; env holds the `+ VAR=v` lines xtrace prints just before it, NULL (env_why) when unclear
  comparisons (control, arm, allow, log, line, job, kind, detail)   what a job compared a model with, in log and
             line order (comparison_rows): kind diff, every traced `reg.py diff CONTROL ARM [--allow ...]` (the job's
             paired controls, variables resolved by the trace; IDEAS I-305); gate, a traced epoch_gate.py CONTROL
             ARM (detail: its verdict JSON); curve_vs, the job library's plan line for a spec's curve_vs
  catalogue  (snapshot, pid, designation, period, ...)   both CDLI snapshots (corpus.SNAPSHOTS), corpus's reader
  copies     (list, eval_id, copy_id, source)   near-copy lists v0-v3, museum-number twins, the near-twin lists
  pool       (pid, kind, source)   every tablet known: kind eval (a frozen set), train (a face set) or backlog
             (data/backlog_*/ids.txt)
  findings   (id, date, status, superseded_by, title, decision, replaces, periods, cards, sets, models, runs, sources,
             file, bytes)   one row per finding, notebook/findings/F-NNNN.md (cuneiform.notebook.findings, IDEAS I-304; the
             list fields comma-joined); finding_links (finding, kind, target) one row per name a finding links:
             kind card | period | set | model | run | source | replaces | superseded_by, to join with the runs,
             models, sets and jobs tables (reg.py findings). Both live: read when queried, never cached
Line-level and photo tables (IDEAS I-224), built only when a query names them (a cold build takes minutes: the slow
parts run in WORKERS processes):
  gold_lines (pid, idx, surface, column, label, span, n_signs, n_visible, unknown_position, face)   every gold line of
             data/gold/*.atf through the scorer's parse, in its line order; gold_faces (pid, face, gold_lines, rows,
             cols, space) per reader face (lineloss.gold_faces)
  predictions (run, pid, line, surface, column, label, atf, sign_conf, conf, sign_xy, xy_frame, extra)   every
             predicted line, as written (IDEAS I-312): live over runs/*/preds.parquet (cuneiform.predstore; line = its
             index in the tablet's lines, extra = the JSON of its other keys). prediction_tablets (run, pid, reader,
             faces_read, n_lines, extra): one row per tablet read, extra = the JSON of the prediction's other keys
             (faces_absent, notes, orient, ...). A run still in the old layout (tablets/<pid>/pred.json) is not in
             them: python -m cuneiform.predictions_convert moves it
  strata     (run, pid, control, kind, value, g, m, d, s, p, mp, num, den)   every read's per-stratum diagnostics
             (IDEAS I-519): live over runs/*/strata.parquet, the file score_run writes beside the scores
             (cuneiform.strata: the kinds, metrics and counts; control: the wrong-tablet control's rows).
             `reg.py q strata RUN-OR-SET` pools them; reg.py compare pairs them
  scorecard  (run, pid, arm, grp, metric, value)   every counted read's transcription scorecard (IDEAS I-627): live
             over runs/*/scorecard.parquet, written by python -m cuneiform.scorecard_report (cuneiform.scorecard: arms all,
             60 and the wrong-tablet controls; grp all or a line group; I-612's counts). `reg.py q scorecard
             RUN-OR-SET` pools them; scorecard.py compare pairs them
  pred_lines (run, pid, idx, ...)  every predicted line of every scored run, in score order: scored signs, confidences,
             the vertical extent of its sign_xy; cached per run with
  line_align (run, pid, gold_idx, gold_key, pred_idx, sim, gold_signs, matched_signs, ...)   per gold line the line
             score() paired it with and its visible / matched visible signs (they sum to score_sign.json's), with I-221's
             facts (face, shown, lost, merged_into, edge; cuneiform.lineloss)
  face_scale per (FACES_DIR, DETR_DIR, DETR_K) of the NSCALE=detr reads: each crop's size and offset, DETR boxes,
             detr_n and the heuristic's n (face_infer's rule); scale (run, pid, face, scale_kind, n_used, ...) joins it
             to each such run's scored tablets with the face's gold lines, rows, columns and blank space
  photos     every data/img photo (cached per photo): size, dpi, JPEG q0, EXIF, kind main | detail | fatcross, views,
             museum_no and collection (CDLI 2022), exposure / contrast / shading of the obverse at the reader's scale
             (cuneiform.registry.photo_measures)
lost_lines / collection_table answer reg.py lostlines (I-221) and collections (I-222) from them.
The GPU runner's jobs (IDEAS I-225):
  jobs       (run, name, job, card, card_how, log, started, ended, started_ts, ended_ts, duration_s, gpu_hours, exit,
             job_done, how, status)   one row per run the runner started (logs/runner_state.jsonl; the exit code from
             its end record, else logs/runner_runs/<run>.exit); log: the run's own log (runlogs.run_logs:
             logs/<name>.log for its job's latest run, logs/runner_runs/<run>.log for an earlier attempt, NULL for one
             whose log a later attempt overwrote before 2026-12-03, IDEAS I-444); card: the IDEAS id of its QUEUE.md line, else the
             i<NNN> in the job's name (card_how says which; NULL when neither); status done | failed | exited (an exit
             file the runner has not closed yet) | running (neither: duration NULL, reg.py jobs counts it to now)
The corpus coverage view (IDEAS I-238; reg.py coverage), built when a query names it:
  corpus     one row per text (a CDLI P-number of either snapshot, or an eBL fragment with no CDLI record there): its
             catalogue fields (with collection: the catalogue's, else the museum-number prefix), transliteration extent and language shares, photo kind, eBL record and local status
             (downloaded, face / line sets, held out, excluded; corpus_view says how each is read). Live, from:
  corpus_atf (snapshot, pid, lines, signs, visible, atf_lang, words, sux_words, akk_words, other_words, error)   both
             snapshots' ATF through atf.parse (corpusview), cached per snapshot in ATF_BUCKETS parts: the expensive part
             (about a minute cold in 6 workers)
  ebl_fragments  every eBL export fragment (and the ones fetched since): CDLI number, script period, genre, photo flag,
             its ATF's counts (cached per export page)
  photo_evidence (id, kind, outcome, local, source, note)   every URL check and download we hold (photoevidence.
             PHOTO_SOURCES, one part each) and CDLI's 2026 asset records (kind asset_*, not checks)
  line_sets  (line_set, pid, rows)   every data/lines_*/index.jsonl (line-strip training sets)
  face_drops (face_set, pid, samples, reasons, source)   every data/faces_*/tablet_drops.jsonl (IDEAS I-402): each
             tablet a face build was offered and left out (samples 0) or lost a face of, with the builder's reasons
             (" | "); source builder (written by the build) | backfill (tablet_drops.meta.json: reconstructed); and
             every data/train_*/merge.json "left_out" (I-412): each tablet merge_ur3_sources.py refused to the merged
             list a build reads (face_set: the list's dir, train_ur3_d; samples 0; source merge)
  object_keys (snapshot, rid, key)   the same-object keys of every record (IDEAS I-297; record_keys: museum-number
             keys v2 and v3 of each CDLI snapshot's catalogue records and of the eBL fragments), cached per snapshot
             and for eBL: what the corpus table's same_object_used joins on
Usage: `Registry().df("SELECT ...")` (pandas) or `.rows(...)`; scripts/docs/reg.py is the command line."""
from __future__ import annotations

from cuneiform.registry.line_tables import RegistryLineTables


class Registry(RegistryLineTables):
    """An in-process DuckDB over the sources. root: the checkout whose runs/, logs/, jobs/ and benchmark/ are read
    (default this one; the frozen sets come from evalsets, i.e. this checkout's benchmark/); data: the data root
    (default evalsets': $CUNEIFORM_DATA, else this checkout's data/); cache: where
    the Parquet caches live (default $CUNEIFORM_REGISTRY_CACHE, else <data>/registry/cache). quiet: no rebuild messages."""
