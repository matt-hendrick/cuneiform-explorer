"""Inference with the segmentation-free face recogniser (FINDINGS §35) -> runs/<DST>/preds.parquet (the predictions).
Each face is scaled to line pitch ~64 px using a line-count estimate n (the model was trained with +-25%
scale jitter, so n need only be approximate):
  NSCALE=oracle  the face's gold rows, the most lines in one column (lineloss.face_rows; scale only, no segmentation
                 is used); with NSCALE_MULT = the set's clean median n_detr / rows, the scale the reader is used to (I-473)
  NSCALE=nsel    line model's model-selected count (cuneiform.reader.line_crnn.select_n with LINE_MODEL)
  NSCALE=est     heuristic autocorrelation estimate
  NSCALE=detr    n = face height / (DETR_K * median eBL-DETR sign-box height), boxes >= .3 from
                 DETR_DIR/<pid>_<o|r>.json (crops from segment_faces; rule chosen on OB val faces, FINDINGS §43).
                 A face whose detector file holds < 3 boxes falls back to est; a MISSING file stops the run (the
                 detector did not run; reading on another scale would be silent, §86). What DETR_DIR holds (plain
                 detector output, or sparse faces re-detected: scripts/ext/sparse_redetect.py run, I-118) is read
                 from its box files and recorded in config.json as "detr_inputs"; a hand-merged directory stops,
                 and so does plain output (the re-detection always runs since I-338: below)
  (NSCALE=self, the face model picking its own scale among n_nsel x {.8 .. 1.25}, was removed by I-632: no recipe,
  job or open card used it; 3246b3182c:scripts/recog/face_infer.py has it)
Decoding: greedy CTC by default; with LM_ALPHA set, line-aware beam search with the sign LM
(decode.beam_lines; LM_PATH, LM_ALPHA, LM_BETA, LM_BLANK; weights chosen on val faces, FINDINGS §41, §61). With
LM_ALPHA, LM_PATH and LM_BLANK have no default (a missing one stops). The LM guard (evalsets.lm_read_problem) checks
the LM against the tablets read with its recorded source texts (its <stem>.sources.json; LM_SOURCES_FROM_SNAPSHOT=1
rebuilds them from the CDLI snapshot instead, IDEAS I-269), near-copies $NEAR_COPIES and $LM_SAME_OBJECT.
Lines are split at <nl>.
COLUMNS=width (with DETR_DIR): split each face into k = face width / (5 x median DETR sign-box width) equal-width
columns (columns.width_columns) and read each at the face's scale; reverse-face columns are read right to left.
Lines carry column 1..k.
NSCALE_MULT=m: multiply the chosen n by m in every mode (fallbacks included), for scale-sensitivity sweeps.
COLUMNS=oracle: upper bound, the gold column count per face split into equal widths (evaluation only).
COLUMNS=oracle-prop / oracle-gap (IDEAS I-023; evaluation only, upper bounds that know the gold column count): the gold
count with boundaries in proportion to the gold columns' line lengths (columns.gold_column_lengths; the reverse's
column 1 stands on the right), or cut at the k-1 lowest valleys of the DETR boxes' horizontal coverage
(columns.valley_columns; needs DETR_DIR; a face with < 3 boxes is cut in equal widths and counted at the end).
COLUMNS=detector (IDEAS I-349; needs COLUMN_DIR): the trained column detector (cuneiform.coldet): COLUMN_DIR holds
python -m cuneiform.column_files's file per face (<pid>_<o|r>.json, made on these same crops: a missing file or one made
for a face of another size stops) and its record coldet.json; the face is cut at the midpoints between the detector's
kept boxes (coldet.columns_from_detections at the file's threshold; when coldet.json records a confidence gate,
IDEAS I-385, only a face the gate passes is cut, coldet.gated_columns); fewer than two kept boxes read it whole. The run
records the detector (coldet.json) and counts the faces it split. COLUMN_DIR is read only with COLUMNS=detector.
The detector reads the tablets too, so its lineage is checked like the model's (IDEAS I-384; a detector holds no
frozen val set out, so on every frozen set: evalsets.without_frozen_val_held_out); the detector named in coldet.json
must still be there with the weights the files were made with, or the read stops.
The edge read (IDEAS I-071, I-340, F-0145; always on since I-340, stamped "edges": "v0"; cuneiform.edges): each tablet's
edges in its period's row of cuneiform.edges.TABLE (v0: Ur III left; OB left, bottom, top; MB, NB and NA not measured,
so none, and the run says so) are read as surfaces of their own. The period is the recipe period of the frozen set the
tablets read make up; a read of tablets outside every frozen set names it with READ_PERIOD (a contradiction stops).
The strips are the fatcross views around the view filter's obverse (imaging.edge_strips, rotated into reading
orientation; left and right are the views beside the obverse). Cut live, they are cut at read time from the same views
as the faces (LIVE_CROP's round trip applied); with FACES_DIR they are read from EDGES_DIR, the edge set built with the
crops (python -m cuneiform.crop_set_build writes <name>_edges beside every face set <name>): its builder must name EDGES=v0
and the view filter, it must have been cut beside FACES_DIR, and it must list every tablet's edges, as a strip or as
absent with its reason; a missing or other edge set stops the run. Scale (edges.SCALE, detr_face): n = strip height /
(DETR_K x median height of the eBL-DETR boxes of the tablet's obverse crop, DETR_DIR/<pid>_o.json; DETR_DIR is required
where edges are read), the same photo pixels, since crops are not resized; the obverse's size is checked against the
box file. An obverse with < 3 boxes leaves the tablet's edges unread, recorded in the prediction's "edges_unread" and
counted at the end. Each strip is read whole (no columns or bands, also under COLUMNS), at that one scale, with the
faces' contrast and decoding; NSCALE_MULT does not apply. Its lines carry the edge's ATF surface (left, bottom, top,
right), column 0 and no sign_xy. "faces_read" stays obverse/reverse, so readable recall (runs.readable_recall) keeps
its obverse/reverse denominator; the edges read are in the prediction's "edges_read", the absent ones in
"edges_absent". Recorded in config.json as "edges" (version, period
and how it was told, the table row, route, edge set); RESUME refuses another setting. EDGES and EDGE_SCALE are
retired flags: EDGES is accepted only at the read's period's surfaces, EDGE_SCALE at detr_face; only a declared
legacy override turns the edge read off. (EDGE_MEASURE, which measured an unmeasured row, was removed when every
period's row had been measured, I-419: notebook/REMOVED.md.)
The view filter (IDEAS I-330 / I-332, F-0138; always on since I-338, stamped "view_filter": "v0" in config.json's
"pipeline" block): the live cut takes its faces from cuneiform.viewfilter.faces: photographic artefacts (colour chart,
printed label or logo, the BM logo, a flat bar) are never faces; on a photo of two objects whose catalogue object_type
names an envelope, the smaller object (the tablet) is read; a side-by-side pair gives way to a stacked pair of >= .8
its area. With FACES_DIR the crops decide: their faces.json builder must name VIEW_FILTER=v0 (build_crops.py /
view_select.py apply it), else the run stops. Each prediction carries its "view_filter" record when the filter changed
or took something out; recorded in config.json "crop_route"; a CDLI tablet missing from the 2026 catalogue stops
(OBJECT_TYPES=<file> gives the object types instead, cuneiform.objecttypes.provided_types: the portable read's, I-335). The
detector files (DETR_DIR) must be those of the filtered crops (sizes are checked).
The envelope read (IDEAS I-329, F-0139; always on since I-338, stamped "envelope": "v0"): every tablet that may have a
CDLI envelope photo (/dl/photo/<P>_e.jpg; cuneiform.envelope.candidates: a CDLI 2026 envelope asset record, or a HEAD
that answered with a photo) is read with two more surfaces, from the envelope crop set ENVELOPE_DIR (scripts/data/
envelope_photos.py crops: every tablet listed, each envelope face a crop or absent with its reason; its builder must
name ENVELOPE=v0; a tablet it does not list stops the run). A run with such a tablet and no ENVELOPE_DIR stops; a run
with none needs no input. With NSCALE=detr each envelope face is scaled by its own detector boxes,
ENVELOPE_DETR_DIR/<pid>_<o|r>.json (required). Read with the faces' model, LM and decode, whole (COLUMNS splits only the
tablet's faces); lines named "envelope obverse" / "envelope reverse" (cuneiform.envelope.SURFACES), after the tablet's
lines, column 0, no sign_xy; the envelope faces read join "faces_read" (readable recall counts their gold) and the
prediction's "envelope" record lists what was read and what was absent. Recorded in config.json as "envelope"; RESUME
refuses another setting.
What was not read (IDEAS I-240, cuneiform.unread): each prediction's "unread" record (its "version"): "rows_empty", the
rows the decoder found and left empty on an obverse or reverse read in one column and one band (the cases the val study
measured), by the number of read lines above them, "edges_not_read", the edge strips photographed that the period's
edge read does not take (None when no strip was looked at), "period", and "model", the reader (its name and
unread.reader_sha1, always: I-584; the edition marks rows only for the reader they were measured for). The ATF edition
marks them as `$` lines;
no score reads them.
The sparse re-detection (IDEAS I-118, FINDINGS §86 items 24, 45; always on since I-338, stamped "sparse_redetect": "v0"):
with NSCALE=detr, DETR_DIR must hold the boxes with the sparse faces re-detected at 2x (scripts/ext/sparse_redetect.py
run: <plain>_up2 and its redetect.json); a DETR_DIR without the record stops. The envelope's boxes (ENVELOPE_DETR_DIR)
stay plain detector output. Under a legacy override that turns it off, DETR_DIR must be the plain output (a
re-detected one stops), so the stamp says what was read.
Every box file of DETR_DIR and ENVELOPE_DETR_DIR must be of the pinned detector checkpoint (IDEAS I-389,
cuneiform.detr_inputs.CKPT_SHA1, recorded in each file or by the folder's checkpoint stamp); another or none stops. A
folder stamped "checkpoint unknown" is read with that printed and recorded (detr_inputs.UNKNOWN_RULE: regenerate it
before its set's next read). config.json records it ("detr_inputs", "envelope").
Retired flags (I-338): VIEW_FILTER and ENVELOPE are accepted at v0 (an older config replays) and stop at any other
value (SPARSE_REDETECT was a recipe key, deleted); only a declared legacy override (PIPELINE_LEGACY=<id>,
cuneiform.settings.feature_flags.LEGACY: its card and reason) turns a behaviour off, for a paired comparison with a read made
before it. Every flag is read through
cuneiform.settings.feature_flags.get; config.json "pipeline" records the behaviour versions, the experiment flags set and the
legacy overrides in force.
FACE_CLAHE=c: the CLAHE clip limit of the input (default facectc.CLIP, the training clip; 0 = raw grey; FINDINGS §77).
Removed options (IDEAS I-259, notebook/REMOVED.md: the finding that closed each and the last commit that had it):
FACE_PRIOR (I-194), DETR_FILL_PEN / DETR_FILL_SCORE (I-166), FACE_PAD_L / FACE_PAD_R (I-196), ORIENT (I-253), LINE_RECOVER (I-247's re-scale arm), DETR_FALLBACK=nsel (I-095), several
FACE_CLAHE clips averaged (§77), BAND_LINES > 0 (§86 item 25), FACE_PREP (I-041(c), F-0148), RESCORE_* (I-386,
F-0168) and COLUMN_FINDER with COLUMNS=finder (I-349, F-0152; COLUMNS=finder stops as an unknown value). Each stops the run when set to anything but the
value the old code read as off (cuneiform.settings.removed_options), so a replayed config.json env still reads the one path left. A
model trained with CTC_PRIOR (meta.json ctc_prior) stops (facectc.load_model).
Runs on CPU when no GPU is visible (tests/e2e/test_face_infer_snapshot.py); paths are relative to the working directory.
The engine (IDEAS I-546): PyTorch on face.pt by default; READER_ONNX=<file> runs that ONNX export of face.pt
(cuneiform.reader.face_onnx) with onnxruntime on the cpu (OMP_NUM_THREADS threads, which must be set), the same
sampling, cell flattening and decoding around it (cuneiform.reader.face_arrays, numpy, for both engines). The ONNX
engine imports no PyTorch: the read runs on the cpu whatever GPU is there; a missing file, an export of other weights,
LOGP_CACHE or a line model (NSCALE=nsel) stops; config.json records the file ("engine") and env READER_ONNX, so
a RESUME never mixes the engines.
Writes runs/<DST>/config.json with every setting used (model, scale, LM path and SHA-1, weights, env, commit).
INPUTS_ONLY=1 (IDEAS I-338, a job's check before its GPU time): every input gate of the read runs, then the script
exits 0 before the model loads and writes nothing: the view filter of saved crops, every tablet's faces or photo, the
edge set and the envelope inputs the read needs, the detector output, and every face's detector file present and made
at that face's size: a saved crop's and an envelope crop's (checked in every read, before the model loads), and here
also every face the live cut reads, cut as the read cuts it (the view filter's views: boxes made over other views
stop). The model's lineage guard is left to the job (the model may not be trained yet); SRC_RUN must exist. A job runs it for each read set with the set's read env (cuneiform.jobs.setinputs).
Faces: FACES_DIR=<crop set> reads its saved crops (faces.json); unset, each face is cut live from data/img/<pid>.jpg,
and the prediction records that photo as "image": {sha256 of the file's bytes as read and decoded, width, height of the
decoded image} (imaging.load_photo, I-705: what the viewer and the release check before placing positions on a photo).
LIVE_CROP=v0|v1 chooses the live cut (facecrops.LIVE_CROP_VERSIONS): v0 (unset) as decoded from the photo, v1 through
the q95 JPEG round trip of a saved crop (build_crops.py QUALITY=95), the same pixels. The round trip alone changes about
a quarter of the lines (IDEAS I-269), so config.json "crop_route" records the route: saved (dir, manifest SHA-1,
builder, quality) or live (version, round-trip quality); a RESUME of another route stops.
A read of a single-use set (evalsets.LINEAGE_GUARDED) stops when the model's lineage, or the line model's, trained on
the tablets read, their twins or their near-copies, or is not known (evalsets.lineage_problem, IDEAS I-208;
LINEAGE_UNKNOWN_OK=1 lets unknown lineage through and is recorded in config.json. LINEAGE_APART=<frozen report-apart
file> lets through a twin, near-copy or other record in the lineage whose every linked tablet read is in that file
(evalsets.lineage_apart_override, IDEAS I-308); config.json "lineage_apart" records the file, its SHA-1 and each hit
it passed. The job reports those tablets apart.
PORTABLE_READ=1 (IDEAS I-586; only `cuneiform read` sets it, cuneiform.portable.guards): a portable read, nothing of it
scored, runs none of the research guards: no lineage or LM guard, no frozen set code (config.json set_code null), the
edge read's period from READ_PERIOD alone, no set-apart record. Honoured only in a portable home (its data root holds a
release's installed.json), else it stops; config.json records it ("portable_read") and the scoring tools refuse the run.
READER_SHA1=<face.pt SHA-1> (with READER_ONNX, IDEAS I-586): an ONNX-only portable release ships the model folder without
face.pt; the ONNX file must be an export of the weights of that SHA-1 (with face.pt present they must agree).
RESUME=1 continues a stopped run: tablets with a prediction are skipped, and only if the existing config.json has the
same model (path and face.pt SHA-1), device, source, scale, decoding, LM and env (else it exits); the config keeps
the first part's commit, and the end-of-run DETR coverage check covers only the resumed part. The predictions are
written through cuneiform.runs.pred_writer: the run's file is rewritten whole and atomically every 30 s and at the end
(also when the run stops), so a kill loses at most the last 30 s of tablets and never leaves a truncated file. Without
RESUME the run's predictions start empty (a previous preds.parquet is replaced at the first write). A resumed read
says at its start how many tablets an earlier attempt read, and its end-of-read summary (faces not read, banded or too
large, edge strips, envelope tablets, DETR-scaled faces and heuristic fallbacks) is the whole read's,
counted from its predictions (cuneiform.readcounts, IDEAS I-444; until 2026-12-03 it was the resumed process's own
counters: "0 strips read"); each prediction records its faces read at the heuristic scale in place of the read's own
("scale_fallback": {face: why}, {} when none). The few counters the predictions do not hold (oracle-gap equal cuts,
column splits, rescoring, LOGP_CACHE) say "this attempt's N tablets only". A DST holding
old-layout predictions (tablets/<pid>/pred.json, before 2026-11-30) stops: convert it first
(python -m cuneiform.predictions_convert).
LOGP_CACHE=<dir> (evaluation only, IDEAS I-360): each region's model output is stored there by the first read and read
back by later ones (keyed by region and line count, checked against the SHA-1 of the model's face.pt and vocab.json,
of the input sample, and the device; a mismatch stops; a read that fills it decodes the stored float32 copy), so LM settings are compared on the same posteriors without running the model again; recorded in
config.json env, and the end of the run prints how many regions came from it. A GPU read's bfloat16 output is stored
as its 16 bits (exact, half the disk; cuneiform.reader.logp_cache).
LOGP_CACHE_DEVICE=<device> (evaluation only, IDEAS I-453; with LOGP_CACHE): decode on this process's device (the CPU)
the posteriors another device computed and stored (a GPU read that filled the cache): every entry must carry that
device, and a region missing from the cache stops the run (nothing is computed here, so no cache mixes posteriors of
two devices); recorded in config.json env. A decode grid then runs on CPU workers beside the GPU, from one GPU read.
usage: face_infer.py FACE_MODEL_DIR SRC_RUN DST_RUN   [env NSCALE, LINE_MODEL]"""
from typing import Any
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cuneiform.errors import ConfigError, MissingInputError, StaleArtifactError
from cuneiform import atf as A, columns as K, detr_inputs as DI, facecrops as FC, imaging as I, lineseg as L
from cuneiform.reader import decode as D
from cuneiform.reader import face_arrays as F  # (no PyTorch: the ONNX engine runs without it, I-546)
from cuneiform.reader import face_onnx as FO
from cuneiform import envelope as EV, objecttypes as OT, viewfilter as VF
from cuneiform.settings import feature_flags as FF
from cuneiform import coldet as CDET, edges as ED, evalsets as E, records as RC, runs as RU
from cuneiform.settings import edge_versions as EDV
from cuneiform import ondisk as OD, photo_identity as PI, writing as WR
from cuneiform.paths import code_state as CS
from cuneiform.reader import logp_cache as LC  # (LOGP_CACHE entries: I-360, I-453)
from cuneiform import readcounts as CNT, unread as UR  # (the end-of-read summary, from the predictions: I-444;
#                                                        what was not read, recorded for the edition: I-240)
from cuneiform import lineloss as LLS  # (NSCALE=oracle: the face's gold rows, I-473)
from cuneiform import setapart_read as SR  # (what the sets' report-apart lists pass, IDEAS I-392)
from cuneiform.portable import guards as PG  # (PORTABLE_READ: the research guards off, I-586)
from cuneiform import face_read_inputs as FI
from cuneiform.face_read_inputs import ENV_SURFACES, FaceRead, cut_live, photo


def n_for(fr: FaceRead, pid: str, nm: str, face: np.ndarray, prep: L.Prepared | None = None) -> int:
    n = _n_for(fr, pid, nm, face, prep)
    return n if fr.NSCALE_MULT == 1 else max(1, round(n * fr.NSCALE_MULT))


def _n_for(fr: FaceRead, pid: str, nm: str, face: np.ndarray, prep: L.Prepared | None = None) -> int:
    if fr.mode == "oracle":
        g = RU.GOLD / f"{pid}.atf"            # the data root's gold (was ./data/gold: a job worktree's copy)
        if not g.exists():                      # an oracle without gold is not an oracle (I-097)
            raise MissingInputError(subject="NSCALE=oracle", reason=f"{g} missing; prepare the gold first",
                                    path=str(g), ids=(pid,))
        # the face's rows: the most physical lines in one column (a range label "1-3." is 3; single-surface gold is the
        # obverse), not its lines added up over the columns, which scaled a two-column face to twice its pitch (I-473)
        k = LLS.face_rows(A.parse(g.read_text(encoding="utf-8"), pid), nm)
        if k:
            return k
        fr.SCALE_FALLBACK.setdefault(pid, {})[nm] = CNT.ORACLE_NO_LINES   # recorded in the prediction, counted at the end
    if fr.mode == "nsel" and fr.line_net is not None:
        from cuneiform.reader import line_crnn as R
        n, _ = R.select_n(fr.line_net, face, prep=prep, device=fr.DEV)   # the line model is on DEV (CPU reads, I-259)
        if n not in (None, 0):
            return n
        fr.SCALE_FALLBACK.setdefault(pid, {})[nm] = CNT.NO_LINE_COUNT
    if fr.mode == "detr":
        jf = fr.SURFACE_DETR.get((pid, nm)) or Path(os.environ["DETR_DIR"]) / f"{pid}_{nm[0]}.json"   # required (above)
        if not jf.exists():
            # A missing file means the detector did not run on this crop: a pipeline error, never a reason to read on
            # another scale. On 2026-11-24 the detector had died for lack of VRAM and MB val2 was read entirely on
            # the heuristic scale (F1 .105, discarded; §86). Faces the detector ran on but found < 3 signs still fall back
            # below (the prediction's scale_fallback): they cannot be scaled from boxes.
            raise MissingInputError(reason=f"{jf} missing: the detector did not run on this crop. Run the detector "
                                           f"(sparse_redetect.py full) on {os.environ.get('FACES_DIR') or 'the crops'} "
                                           "first, or choose another NSCALE", path=str(jf), ids=(pid,))
        dj = FI.read_detector(fr, pid, nm, jf)
        if (dj["width"], dj["height"]) != (face.shape[1], face.shape[0]):
            raise StaleArtifactError(subject=str(jf), reason=f"DETR saw a {dj['width']}x{dj['height']} image but this "
                                                             f"face is {face.shape[1]}x{face.shape[0]}: DETR_DIR does "
                                                             "not match these face crops", path=str(jf), ids=(pid,))
        n = F.detr_n(dj["boxes"], face.shape[0],
                     FF.get("DETR_K"))
        if n is not None:
            return n
        fr.SCALE_FALLBACK.setdefault(pid, {})[nm] = CNT.FEW_BOXES
    _, _, _, prof = L.segment(face, prep=prep)
    return max(1, L.estimate_n(prof))


def tok(name: str) -> str:
    return WR.class_token(name)        # read back as the class (IDEAS I-532: KUₓ(DU) was the pseudo-sign KUX(DU))


def write_config(fr: FaceRead) -> None:
    """runs/<DST>/config.json: every setting this run used, so a run documents itself (an unrecorded LM path once
    made a headline hard to reproduce). Environment settings as given, the LM by path and SHA-1, and the commit of the
    command's checkout (FaceRead.code_dir)."""
    lm_path = FF.get("LM_PATH") if fr.LM_ALPHA is not None else None
    sha = hashlib.sha1(Path(lm_path).read_bytes()).hexdigest() if lm_path else None   # an LM gone missing stops
    commit = CS.commit(fr.code_dir)      # stops with git's reason when there is none (I-446)
    # removed options are not recorded (removed_options.check accepts only their off values); DETR_FALLBACK and
    # VIEW_FILTER stay: the registry and recipebehaviour read them from configs
    keys = ("NSCALE", "DETR_DIR", "DETR_K", "DETR_FALLBACK", "LM_PATH", "LM_ALPHA", "LM_BETA", "LM_BLANK", "LINE_MODEL",
            "FACES_DIR", "COLUMNS", "NSCALE_MULT", "FACE_CLAHE", "LINEAGE_UNKNOWN_OK", "EDGES", "EDGES_DIR",
            "EDGE_SCALE", "LM_UNRECORDED", "NEAR_COPIES", "LM_SAME_OBJECT", "LIVE_CROP", "LM_SOURCES_FROM_SNAPSHOT",
            "LINEAGE_APART", "VIEW_FILTER", "COLUMN_DIR", "LOGP_CACHE", "LOGP_CACHE_DEVICE", "READER_ONNX",
            "READER_SHA1", "PORTABLE_READ", EV.ENV, EV.DIR_ENV, EV.DETR_ENV, FF.LEGACY_ENV, ED.PERIOD_ENV,
            OT.TYPES_ENV)
    mdir, src, dst = fr.mdir, fr.src, fr.dst
    script = "scripts/studies/i472_read.py" if fr.I472_NEIGHBOUR is not None else "scripts/recog/face_infer.py"
    cfg = {"script": script, "model": mdir.as_posix(), "model_sha1": FO.reader_sha1(mdir, fr.READER_ONNX),
           # the digest of the weights and the vocabulary the posteriors index (unread.read_identity, FaceRead.MODEL_SHA1):
           # exact vocabulary identity for calibration (I-705); reads before it lack the key
           "weights_vocab_sha1": fr.MODEL_SHA1, "device": fr.DEV,
           **FO.engine_record(fr.net),            # I-546: the ONNX engine, recorded only when it ran (else PyTorch)
           "source_run": src,                   # the frozen set it reads (IDEAS I-223); none looked up in a portable read
           **(RC.config_set_code(RU.run_dir(src, "runs"), run=dst) if fr.GUARDS
              else {"set_code": None, "set_code_how": "a portable read: no frozen set looked up (PORTABLE_READ)",
                    PG.CONFIG_KEY: PG.REASON}),
           "scale": fr.mode, "decoding": "beam + sign LM" if fr.LM_ALPHA is not None else "greedy",
           "lm": {"path": lm_path, "sha1": sha, "alpha": fr.LM_ALPHA, "beta": fr.LM_BETA, "blank": fr.LM_BLANK,
                  # a v4 LM's type (I-360: "kn", "mix"; "cross_line" when it carries context across lines);
                  # a stupid-backoff LM records none, as every config before it
                  **({"type": D.lm_kind(fr.lm), "cross_line": bool(getattr(fr.lm, "cross_line", False))}
                     if D.lm_kind(fr.lm) != "stupid-backoff" else {})} if lm_path else None,
           "env": {k: os.environ[k] for k in keys if k in os.environ},
           "faces_manifest_sha1": hashlib.sha1((Path(str(fr.FACES_DIR)) / FC.MANIFEST).read_bytes()).hexdigest() if fr.FACES_DIR not in (None, "") else None,
           "detr_inputs": fr.DETR_INPUTS, "crop_route": crop_route(fr),
           "pipeline": fr.PIPELINE,             # behaviour versions, experiment flags, legacy overrides (I-338)
           "commit": commit, "written": time.strftime("%Y-%m-%d %H:%M"),
           # the near-copy hits the sets' frozen report-apart pairs passed (I-392): information, no measurement reads it
           **(SR.config(mdir, fr.pids()) if fr.GUARDS else {})}
    if RC.superseded_warning(cfg) not in (None, ""):           # a superseded set (next_version, IDEAS I-325): never a read of record
        print(RC.superseded_warning(cfg), flush=True)
    if FF.get("LINEAGE_APART"):       # the lineage guard's report-apart override (IDEAS I-308): what it passed
        cfg["lineage_apart"] = E.lineage_apart_record(mdir, fr.pids(), FF.get("LINEAGE_APART"))
    RU.run_dir(dst, "runs").mkdir(parents=True, exist_ok=True)
    old = (RU.run_dir(dst, "runs") / "config.json")
    if fr.COLUMNS == "detector":                 # the detector whose column files the read cut at (I-349)
        cfg["column_detector"] = {"dir": os.environ["COLUMN_DIR"], **{k: fr.DETECTOR_REC.get(k) for k in (
            "model", "weights_sha1", "threshold", "labels", "faces", "gate", "commit")}}
    if fr.EDGE_VERSION not in (None, "") and fr.EDGE_PERIOD is not None:   # the edge read (I-340; pipeline block "edges")
        cfg["edges"] = edges_record(fr)
    if fr.ENVELOPE not in (None, ""):                              # the envelope read (I-329; pipeline block)
        cfg["envelope"] = envelope_record(fr)
    if fr.RESUME and old.exists():
        if not OD.resumes(OD.RunConfig.read(old).as_dict(), cfg):
            raise StaleArtifactError(subject="RESUME", reason=f"runs/{dst}/config.json differs from these settings; "
                                                              "not mixing two configurations", path=f"runs/{dst}/config.json")
    elif fr.RESUME and RU.pred_pids(dst, "runs"):
        raise StaleArtifactError(subject="RESUME", reason="existing predictions lack their original config.json",
                                 path=old.as_posix())
    else:
        OD.RunConfig.write(old, cfg)


def edges_record(fr: FaceRead) -> dict[str, Any]:
    """config.json "edges": the version, its table row, how the period was told, the scale, the route, the edge set."""
    if fr.I472_NEIGHBOUR is not None:
        row = {"period": fr.EDGE_PERIOD, "surfaces": fr.EDGES, "measured": False, "finding": "I-472",
               "why": "Unmeasured D6 validation pilot. Borrow the neighbour's v2 surfaces.",
               "i472_neighbour": fr.I472_NEIGHBOUR}
    else:
        row = ED.record(fr.EDGE_PERIOD, fr.EDGE_VERSION)
    rec = {"version": fr.EDGE_VERSION, **row, "period_how": fr.EDGE_PERIOD_HOW,
           "scale": ED.SCALE, "rule": ED.SCALE_RULE, "strips": EDV.STRIP_RULE[fr.EDGE_VERSION],
           "route": ("saved" if fr.EDGE_MANIFEST is not None else "live") if fr.EDGES else None}
    if fr.EDGE_MANIFEST is not None:
        edir = Path(os.environ["EDGES_DIR"])
        rec.update({"dir": edir.as_posix(), "builder": fr.EDGE_MANIFEST.get("builder"),
                    "manifest_sha1": hashlib.sha1((edir / FC.EDGE_MANIFEST).read_bytes()
                                                  ).hexdigest()})
    return rec


def envelope_record(fr: FaceRead) -> dict[str, Any]:
    """config.json "envelope": the version, its rule, the candidates and, with ENVELOPE_DIR, the crop set and boxes."""
    return {"version": fr.ENVELOPE, "rule": EV.RULE[fr.ENVELOPE], "candidates": len(fr.ENVELOPE_CANDIDATES),
            "candidate_rule": "a CDLI 2026 envelope asset record, or a HEAD that answered with a photo",
            **({"dir": Path(os.environ[EV.DIR_ENV]).as_posix(),
                "manifest_sha1": hashlib.sha1((Path(os.environ[EV.DIR_ENV]) / FC.MANIFEST).read_bytes()
                                              ).hexdigest(),
                "builder": fr.ENVELOPE_MANIFEST.get("builder"),
                "detr_dir": Path(fr.ENVELOPE_DETR_DIR).as_posix() if fr.ENVELOPE_DETR_DIR not in (None, "") else None,
                **DI.config_record(fr.DETR_CKPT[EV.DETR_ENV]),
                "surfaces": list(EV.SURFACES.values())} if fr.ENVELOPE_MANIFEST is not None else {})}


def crop_route(fr: FaceRead) -> dict[str, Any]:
    """config.json "crop_route": how the faces were obtained (IDEAS I-269). saved: the FACES_DIR crops, with their
    manifest's SHA-1, builder and JPEG quality, and the SHA-1 of the edge set's edges.json beside them when there is
    one (edges_sha1, I-705: its photo_sha1 proves the photo the crops were cut from, photo_identity.cut_from); live: cut from the recorded photo folder by segment_faces, LIVE_CROP version
    and the quality of its JPEG round trip (None for v0: no round trip). facecrops.crop_route_of reads it (and infers it
    for a config written before)."""
    if fr.FACE_MANIFEST is not None:                # FACES_DIR's
        mf = Path(os.environ["FACES_DIR"]) / FC.MANIFEST
        return {"route": "saved", "faces_dir": Path(os.environ["FACES_DIR"]).as_posix(),
                "manifest_sha1": hashlib.sha1(mf.read_bytes()).hexdigest(),
                "builder": fr.FACE_MANIFEST.get("builder"), "jpeg_quality": fr.FACE_MANIFEST.get("jpeg_quality"),
                **PI.edges_sha1(os.environ["FACES_DIR"]), PI.INPUTS_KEY: PI.INPUTS_VERSION}
    return {"route": "live", "photos": fr.photos.as_posix(), "live_crop": fr.LIVE_CROP, PI.INPUTS_KEY: PI.INPUTS_VERSION,
            "jpeg_quality": FC.LIVE_CROP_VERSIONS[fr.LIVE_CROP],
            **({"view_filter": {"version": fr.VIEW_FILTER, "rule": VF.RULE[fr.VIEW_FILTER],
                                "catalogue": OT.types_source()}}
               if fr.VIEW_FILTER not in (None, "") else {})}


def load_faces(fr: FaceRead, pid: str) -> tuple[dict[str, Any], str, dict[str, str]]:
    """{surface: (face_bgr, (ox, oy) offset of the face in the frame its positions refer to)}, the frame, and
    {surface: why it is not read} for obverse/reverse faces with no input (recorded in the prediction, counted at the end)."""
    if fr.FACES_DIR not in (None, ""):
        present, absent = FC.faces_of(fr.FACE_MANIFEST, fr.FACES_DIR, pid)
        return {nm: (FI.load_crop(fr, pid, nm, f), (0, 0)) for nm, f in present.items()}, "face", absent
    im, fr.IMAGES[pid] = I.load_photo(photo(pid, fr))
    out = {}
    found, ch = cut_live(fr, im, pid)
    if ch is not None and (ch.artefacts or ch.rule):
        fr.VF_RECORDS[pid] = ch.record()
    H, W = im.shape[:2]
    for fc in found:
        if fc.name in ("obverse", "reverse"):
            out[fc.name] = (FC.live_face(im, fc.box, fr.LIVE_CROP),             # crop() pads 10 px
                            (max(0, fc.box[0] - 10), max(0, fc.box[1] - 10)))
            x, y, w, h = (int(v) for v in fc.box)
            fr.CROPS.setdefault(pid, {"photo": [int(W), int(H)], "frame": "photo", "faces": {}})["faces"][fc.name] = [
                max(0, x - 10), max(0, y - 10), min(W, x + w + 10), min(H, y + h + 10)]
    whole = any(fc.name == "whole" for fc in found)
    absent = {nm: ("segment_faces found no separate view (the photo is read as one undivided view)" if whole
                   else f"segment_faces found no {nm} view in the photo") for nm in FC.SURFACES if nm not in out}
    if fr.EDGES:                                     # the strips, cut now from the same views (I-340: the live route)
        strips, ab = I.edge_strips(im, found)
        size = out["obverse"][0].shape[1::-1] if "obverse" in out else None
        fr.LIVE_STRIPS[pid] = (strips, ab, size)
    return out, "photo", absent


def add_envelope(fr: FaceRead, pid: str, faces: dict[str, Any], order: list[str]
                 ) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """ENVELOPE: the tablet's faces with its envelope crops added as EV.SURFACES (no offset: their lines carry no
    sign_xy), the reading order with them last, and the prediction's "envelope" record ({read, absent})."""
    present, absent = FC.faces_of(fr.ENVELOPE_MANIFEST, fr.ENVELOPE_DIR, pid)
    faces, order, read = dict(faces), list(order), []
    for k in FC.SURFACES:
        if k not in present:
            continue
        s = EV.SURFACES[k]
        faces[s] = (FI.load_crop(fr, pid, s, present[k]), None)
        if fr.mode == "detr":                            # scaled by the envelope crop's own detector boxes
            fr.SURFACE_DETR[(pid, s)] = Path(os.environ[EV.DETR_ENV]) / f"{pid}_{k[0]}.json"
        order.append(s)
        read.append(s)
    return faces, order, {"read": read, **({"absent": {EV.SURFACES[k]: w for k, w in absent.items()}} if absent else {})}


def edge_n(fr: FaceRead, pid: str, strip: np.ndarray, entry: dict[str, Any]) -> int | None:
    """The strip's line count from its tablet's obverse DETR boxes (edges.SCALE, detr_face), or None (< 3 boxes)."""
    jf = Path(os.environ["DETR_DIR"]) / f"{pid}_o.json"
    if not jf.exists():
        raise MissingInputError(subject=f"edges ({ED.SCALE})", reason=f"{jf} missing; run the detector on the obverse "
                                                                      "crops first", path=str(jf), ids=(pid,))
    dj = FI.read_detector(fr, pid, "obverse", jf)
    if entry.get("obverse_size") != [dj["width"], dj["height"]]:
        raise StaleArtifactError(subject=str(jf), reason=f"DETR saw a {dj['width']}x{dj['height']} obverse but the edge "
                                                         f"strips of {pid} were cut beside a "
                                                         f"{entry.get('obverse_size')} one: the strips and DETR_DIR "
                                                         "are not from the same segmentation", path=str(jf), ids=(pid,))
    return F.detr_n(dj["boxes"], strip.shape[0], FF.get("DETR_K"))


def edge_strips(fr: FaceRead, pid: str, faces_read: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """(strips {surface: (image, entry)}, absent {surface: why}, the strips listed) of a tablet's edges: the edge set's
    (saved crops; a saved strip meets the face-view guard here, edges v2, I-366: edges.guard_saved against FACES_READ,
    {name: crop} of the obverse and reverse read) or those cut at read time from the live cut's views (LIVE_STRIPS)."""
    if fr.EDGE_MANIFEST is not None:
        present, absent = FC.edges_of(fr.EDGE_MANIFEST, fr.EDGES_DIR, pid, fr.EDGES)
        strips, absent = {}, dict(absent)
        for s, (f, e) in present.items():
            img = I.load(f)
            why = ED.guard_saved(s, e, img, faces_read)
            if why not in (None, ""):
                absent[s] = f"{e['view']}: {why}"
            else:
                strips[s] = (img, e)
        others = [s for s, e in (fr.EDGE_MANIFEST["tablets"].get(pid) or {}).items() if s in ED.ORDER and "file" in (e or {})]
        return strips, absent, others
    cut, absent, size = fr.LIVE_STRIPS.pop(pid)
    strips = {s: (FC.live_strip(st.image, fr.LIVE_CROP), {"view": st.view, "rot": st.rot,
                                                         "obverse_size": list(size) if size else None})
              for s, st in cut.items() if s in fr.EDGES}
    return strips, {s: w for s, w in absent.items() if s in fr.EDGES}, list(cut)


def read_edges(fr: FaceRead, pid: str, faces_read: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any],
                                                                             dict[str, Any], dict[str, Any], Any]:
    """(lines, edges_read, edges_unread, edges_absent, edges not taken) for one tablet's edge strips (EDGES). The strips
    of the other edges are only listed (unread.not_taken): the live cut's (past its guard), or the strips a saved set
    lists (build_crops.py lists all four; not loaded, so not guarded)."""
    strips, absent, others = edge_strips(fr, pid, faces_read)
    out, done, unread = [], {}, {}
    for surf in [s for s in fr.EDGES if s in strips]:
        strip, entry = strips[surf]
        n = edge_n(fr, pid, strip, entry)
        if n is None:
            unread[surf] = CNT.EDGE_NO_SCALE; continue
        if too_large(fr, strip, n, None):
            unread[surf] = CNT.EDGE_TOO_LARGE; continue
        best = read_region(fr, strip, [n], None, f"{pid}_edge_{surf}")
        done[surf] = {"view": entry["view"], "rot": entry["rot"], "n": n}
        label = 0
        for ln in (best[1] if best is not None else []):
            if not ln:
                continue
            label += 1
            confs = [round(c, 3) for _, c, _ in ln]
            out.append({"surface": surf, "column": "0", "label": str(label), "atf": " ".join(tok(s) for s, _, _ in ln),
                        "sign_conf": confs, "conf": round(sum(confs) / len(confs), 3)})
    return out, done, unread, absent, UR.not_taken(others, fr.EDGES)


def sample(fr: FaceRead, part: np.ndarray, n: int, pprep: L.Prepared | None) -> tuple[np.ndarray, F.Geom]:
    """face_sample() of one region at line count n: (sample, geom)."""
    return F.face_sample_geom(part, n, prep=pprep, clip=fr.FACE_CLAHE)


def too_large(fr: FaceRead, part: np.ndarray, n: int, pprep: L.Prepared | None) -> bool:
    g = sample(fr, part, n, pprep)[0]
    return bool(g.shape[0] * g.shape[1] > fr.MAX_CELLS)


def forward(fr: FaceRead, part: np.ndarray, n: int, pprep: L.Prepared | None) -> tuple[Any, Any, Any, int] | None:
    """The model's log-posteriors of one region at line count n: (y, lens, geom, grid width), or None when the sample
    is larger than MAX_CELLS."""
    g, geom = sample(fr, part, n, pprep)
    if g.shape[0] * g.shape[1] > fr.MAX_CELLS:
        return None
    x, sizes = F.batch([g])
    y, lens = fr.net(x, sizes)                          # float32 numpy from either engine (bfloat16 values on cuda)
    return y, lens, geom, sizes[0][1] // 4


def lm_decode(fr: FaceRead, y: Any, lens: Any) -> tuple[Any, np.ndarray]:
    """The LM beam re-decode of one region's log-posteriors: (lines, log-posteriors as numpy)."""
    lp = F.log_softmax(y[0, :lens[0]])
    return D.beam_lines(lp, fr.vocab.itos, fr.lm, alpha=fr.LM_ALPHA, beta=fr.LM_BETA, with_t=True,
                        blank_penalty=fr.LM_BLANK), lp


def model_output(fr: FaceRead, part: np.ndarray, n: int, pprep: L.Prepared | None, key: str
                 ) -> tuple[Any, Any, Any, int] | None:
    """forward(), through LOGP_CACHE when set (evaluation only, IDEAS I-360: re-decoding a read with other LM settings
    without running the model again). An entry holds the model's output for one region at line count n with the
    SHA-1 of the model and of the exact input sample; a stored entry is used only when both match (else the run
    stops), so a cached read decodes the same posteriors the first read computed."""
    sha1, cache = fr.MODEL_SHA1, fr.LOGP_CACHE
    if cache in (None, ""):
        return forward(fr, part, n, pprep)
    g, geom = sample(fr, part, n, pprep)
    if g.shape[0] * g.shape[1] > fr.MAX_CELLS:
        return None
    gsha = hashlib.sha1(np.ascontiguousarray(g).tobytes() + repr(g.shape).encode()).hexdigest()
    f = Path(str(cache)) / f"{key}_n{n}.npz"
    if f.exists():                                  # the entry's device: LOGP_CACHE_DEVICE's, else this process's
        y, ln, wq = LC.read(f, sha1, gsha, fr.LOGP_CACHE_DEVICE or fr.DEV)
        fr.LOGP_HITS.setdefault(cache, [0, 0])[0] += 1
        return y, [ln], geom, wq
    LC.refuse_miss(f, fr.LOGP_CACHE_DEVICE)            # read-only with LOGP_CACHE_DEVICE (I-453)
    r = forward(fr, part, n, pprep)
    if r is None:
        return None
    y, lens, geom, wq = r
    yc = LC.write(f, y, {"len": int(lens[0]), "wq": int(wq), "model_sha1": sha1, "sample_sha1": gsha,
                         "device": fr.DEV}, fr.net.bf16)  # the copy this read decodes too
    fr.LOGP_HITS.setdefault(cache, [0, 0])[1] += 1
    return yc, [int(lens[0])], geom, wq


def read_region(fr: FaceRead, part: np.ndarray, cands: list[int], pprep: L.Prepared | None, dump_name: str
                ) -> tuple[Any, ...] | None:
    """Read one face, column or band at each candidate line count; keep the most confident; LM re-decode.
    Returns best = (confidence, lines, geom, grid width, n, log-posteriors, lengths), or None (too large)."""
    best = None
    for n in cands:
        r = model_output(fr, part, n, pprep, dump_name)
        if r is None:
            continue
        y, lens, geom, wq = r
        dec = F.decode_lines(y[0], lens[0], fr.vocab.itos, with_t=True)
        cs = [c for ln in dec for _, c, _ in ln]
        sc = sum(cs) / len(cs) if cs else 0.0
        if best is None or sc > best[0]:
            best = (sc, dec, geom, wq, n, y, lens)
    if best is not None and fr.lm is not None:                 # re-decode the chosen scale with the LM, reusing its greedy-pass logits
        dec, lp = lm_decode(fr, best[5], best[6])
        best = (best[0], dec) + best[2:]
        if fr.NBEST_DUMP not in (None, ""):
            nb = D.beam_lines(lp, fr.vocab.itos, fr.lm, alpha=fr.LM_ALPHA, beta=fr.LM_BETA, blank_penalty=fr.LM_BLANK, nbest=16)
            Path(str(fr.NBEST_DUMP)).mkdir(parents=True, exist_ok=True)
            Path(str(fr.NBEST_DUMP), f"{dump_name}.json").write_text(json.dumps(
                [{"score": float(sc), "lines": [[x for x, _ in ln] for ln in lines_]} for lines_, sc in nb]), encoding="utf-8")
    return best


@dataclass
class TabletRead:
    """One tablet's read in progress: its lines and what was not read (the prediction's records)."""
    pid: str
    frame: str
    lines: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)          # faces_too_large
    banded: list[str] = field(default_factory=list)           # faces_banded
    rows_empty: dict[str, Any] = field(default_factory=dict)  # rows decoded empty, for the edition's markers (I-240)


@dataclass
class Column:
    """One column of a face: its surface, label, pixels, preparation and place in the face's frame."""
    nm: str
    col: str
    part: np.ndarray
    prep: L.Prepared | None
    x0: int
    bx: Any                                      # the face's offset in the frame, None for an envelope crop


def width_parts(fr: FaceRead, pid: str, nm: str, face: np.ndarray) -> list[tuple[int, int]]:
    """COLUMNS=width: k = face width / (5 x median DETR sign-box width) equal columns (columns.width_columns)."""
    if not os.environ.get("DETR_DIR", ""):     # no default directory (IDEAS I-229)
        raise ConfigError(reason="COLUMNS=width needs DETR_DIR set explicitly (the eBL-DETR boxes of these crops)",
                          setting="DETR_DIR")
    jf = Path(os.environ["DETR_DIR"]) / f"{pid}_{nm[0]}.json"
    if not jf.exists():                     # no silent one-column read (I-097)
        raise MissingInputError(subject="COLUMNS=width", reason=f"{jf} missing; run the detector on these crops first",
                                path=str(jf), ids=(pid,))
    return K.width_columns(FI.read_detector(fr, pid, nm, jf)["boxes"], face.shape[1])


def placed_parts(fr: FaceRead, pid: str, nm: str, face: np.ndarray) -> list[tuple[int, int]]:
    """COLUMNS=oracle-prop / oracle-gap (upper bounds, I-023): the gold column count, boundaries in proportion to the
    gold columns' line lengths, or at the DETR boxes' coverage valleys (a face with < 3 boxes cut in equal widths)."""
    parts: list[tuple[int, int]] = [(0, face.shape[1])]
    gt = A.parse((RU.GOLD / f"{pid}.atf").read_text(encoding="utf-8"), pid)   # as K.gold_columns
    k = A.face_columns(gt).get(nm, 1)
    if k >= 2 and fr.COLUMNS == "oracle-prop":
        shares = K.gold_column_lengths(gt, nm, k)
        parts = K.proportional_columns(shares[::-1] if nm == "reverse" else shares, face.shape[1])
    elif k >= 2:
        if not os.environ.get("DETR_DIR", ""):
            raise ConfigError(reason="COLUMNS=oracle-gap needs DETR_DIR set explicitly (the eBL-DETR boxes of these "
                                     "crops)", setting="DETR_DIR")
        jf = Path(os.environ["DETR_DIR"]) / f"{pid}_{nm[0]}.json"
        if not jf.exists():
            raise MissingInputError(subject="COLUMNS=oracle-gap", reason=f"{jf} missing; run the detector on these "
                                                                         "crops first", path=str(jf), ids=(pid,))
        parts, placed = K.valley_columns(FI.read_detector(fr, pid, nm, jf)["boxes"], face.shape[1], k)
        if not placed:
            fr.GAP_EQUAL.append(f"{pid}_{nm[0]}")
    return parts


def detector_parts(fr: FaceRead, pid: str, nm: str, face: np.ndarray) -> list[tuple[int, int]]:
    """COLUMNS=detector (I-349): cut at the column detector's kept boxes (its confidence gate, I-385, as recorded)."""
    jf = Path(os.environ["COLUMN_DIR"]) / f"{pid}_{nm[0]}.json"
    if not jf.exists():                     # no silent one-column read
        raise MissingInputError(subject="COLUMNS=detector", reason=f"{jf} missing; run python -m "
                                                                   "cuneiform.column_files on these crops",
                                path=str(jf), ids=(pid,))
    cj = json.loads(Path(jf).read_text(encoding="utf-8"))
    if (cj["width"], cj["height"]) != (face.shape[1], face.shape[0]):
        raise StaleArtifactError(subject="COLUMNS=detector", reason=f"{jf} was made for a {cj['width']}x{cj['height']} "
                                                                    f"face, this one is {face.shape[1]}x{face.shape[0]}: "
                                                                    "other crops", path=str(jf), ids=(pid,))
    parts = (CDET.columns_from_detections(cj["boxes"], face.shape[1], cj["threshold"])
             if fr.DETECTOR_REC.get("gate") is None else      # the confidence gate (I-385), as recorded
             CDET.gated_columns(cj["boxes"], face.shape[1], cj["threshold"], fr.DETECTOR_REC["gate"]["gate"]))
    if len(parts) > 1:
        fr.DETECTOR_SPLIT.append(f"{pid}_{nm[0]}:{len(parts)}")
    return parts


def face_parts(fr: FaceRead, pid: str, nm: str, face: np.ndarray) -> list[tuple[int, int]]:
    """The face's columns (x0, x1) under COLUMNS, in reading order (reverse-face columns right to left)."""
    parts: list[tuple[int, int]] = [(0, face.shape[1])]
    if fr.COLUMNS and nm in ENV_SURFACES:              # an envelope face is read whole (I-338: no column rule
        pass                                           # was measured for envelopes)
    elif fr.COLUMNS == "width":
        parts = width_parts(fr, pid, nm, face)
    elif fr.COLUMNS == "oracle":                       # upper bound: gold column count, equal widths
        k = K.gold_columns((RU.GOLD / f"{pid}.atf").read_text(encoding="utf-8")).get(nm, 1)
        parts = [(face.shape[1] * i // k, face.shape[1] * (i + 1) // k) for i in range(k)]
    elif fr.COLUMNS in ("oracle-prop", "oracle-gap"):  # upper bounds (I-023): gold count, placed boundaries
        parts = placed_parts(fr, pid, nm, face)
    elif fr.COLUMNS == "detector":                     # the trained column detector (I-349)
        parts = detector_parts(fr, pid, nm, face)
    if nm == "reverse":
        parts = parts[::-1]                         # reverse columns are read right to left
    return parts


def sign_xy(ln: list[Any], best: tuple[Any, ...], shape: tuple[int, ...], at: tuple[int, int, Any]) -> list[Any] | None:
    """Each sign's position in the frame: emission cell -> sample px -> face-crop px -> photo px; None for LM beam
    output or a crop with no photo offset. AT: the column's x0, the band's y0, the face's offset."""
    x0, y0, bx = at
    geom, wq = best[2], best[3]
    xy = []
    for _, _, t in ln:
        if t is None or bx is None:     # LM beam output, or a crop with no photo offset
            return None
        fx, fy = F.sample_to_face_xy((t % wq + 0.5) * 4, (t // wq + 0.5) * 16, geom, shape)
        xy.append([round(fx + x0 + bx[0], 1), round(fy + y0 + bx[1], 1)])
    return xy


def band_lines(tr: TabletRead, c: Column, best: tuple[Any, ...] | None, band: tuple[int, np.ndarray], label: int) -> int:
    """The lines of one band's best read added to the tablet's; an empty row is recorded where it stands (I-240).
    Returns the column's last line label."""
    y0, part = band
    for ln in (best[1] if best is not None else []):
        if not ln:                      # a row decoded empty: where it stands (I-240)
            tr.rows_empty.setdefault(c.nm, {}).setdefault(c.col, []).append(label)
            continue
        assert best is not None
        label += 1
        confs = [round(cf, 3) for _, cf, _ in ln]
        xy = sign_xy(ln, best, part.shape, (c.x0, y0, c.bx))
        tr.lines.append({"surface": c.nm, "column": c.col, "label": str(label), "atf": " ".join(tok(s) for s, _, _ in ln),
                         "sign_conf": confs, "conf": round(sum(confs) / len(confs), 3),
                         **({"sign_xy": xy, "xy_frame": tr.frame} if xy is not None else {})})
    return label


def read_column(fr: FaceRead, tr: TabletRead, c: Column, cands: list[int]) -> None:
    """A column whose scaled sample is too large for the GPU is read in k horizontal bands of equal height, each with
    its share of the line count, top to bottom (I-096; before 2026-11-24 it was skipped and scored 0). k is the
    smallest that makes every band fit at every candidate scale. A cut can split a line."""
    colpart, colprep = c.part, c.prep
    k = 1
    while k <= 64 and any(too_large(fr, colpart[colpart.shape[0] * i // k:colpart.shape[0] * (i + 1) // k],
                                    max(1, round(n / k)), colprep if k == 1 else None)
                          for i in range(k) for n in cands):
        k += 1
    if k > 64:                              # never silent: the face scores 0 and is named in the prediction and the log
        tr.skipped.append(f"{c.nm}:{c.col}")
        return
    if k > 1:
        tr.banded.append(f"{c.nm}:{c.col}:{k}")
    label = 0
    for bi in range(k):
        y0, y1 = colpart.shape[0] * bi // k, colpart.shape[0] * (bi + 1) // k
        part = colpart[y0:y1]
        bc = sorted({max(1, round(n / k)) for n in cands})
        best = read_region(fr, part, bc, colprep if k == 1 else None,
                           f"{tr.pid}_{c.nm}_{c.col}" + (f"_b{bi}" if k > 1 else ""))
        label = band_lines(tr, c, best, (y0, part), label)


def read_face(fr: FaceRead, tr: TabletRead, nm: str, face: np.ndarray, bx: Any) -> None:
    """One face at its scale (one deskew/profile per face, reused by every step), column by column."""
    prep = L.Prepared(face)
    cands = [n_for(fr, tr.pid, nm, face, prep)]
    parts = face_parts(fr, tr.pid, nm, face)
    for ci, (x0, x1) in enumerate(parts):
        col = "0" if len(parts) == 1 else str(ci + 1)
        colpart, colprep = (face, prep) if len(parts) == 1 else (face[:, x0:x1], None)
        read_column(fr, tr, Column(nm, col, colpart, colprep, x0, bx), cands)


def read_tablet(fr: FaceRead, pid: str) -> dict[str, Any]:
    """The prediction of one tablet: its faces (and envelope faces), then the period's edges (I-340). A tablet with no
    face still gets a prediction (no lines), so it scores R = 0 instead of dropping out of the run: a reader that fails
    on hard tablets must not score higher (§86)."""
    faces, frame, absent = load_faces(fr, pid)
    order = ["obverse", "reverse"]
    env_rec = None
    if fr.ENVELOPE_MANIFEST is not None:             # the envelope's faces, read after the tablet's (I-329)
        faces, order, env_rec = add_envelope(fr, pid, faces, order)
    tr = TabletRead(pid, frame)
    edges_not_read = None                            # None: no edge strip was looked at (no edge read)
    for nm in order:
        if nm not in faces:
            continue
        face, bx = faces[nm]
        read_face(fr, tr, nm, face, bx)
    edges_rec = {}
    if fr.EDGES:                                     # the period's edges (I-340), after the faces and the envelope
        el, edges_read, edges_unread, edges_absent, edges_not_read = read_edges(
            fr, pid, {k: faces[k][0] for k in ("obverse", "reverse") if k in faces})
        tr.lines += el
        edges_rec = {"edges_read": edges_read, "edges_absent": edges_absent, "edges_unread": edges_unread}
    return {"pid": pid, "reader": f"facectc:{fr.mdir.name}:{fr.mode}", "faces_read": sorted(faces),
            **({"image": fr.IMAGES.pop(pid)} if pid in fr.IMAGES else {}),
            **({"view_filter": fr.VF_RECORDS[pid]} if pid in fr.VF_RECORDS else {}),
            **({"crops": fr.CROPS.pop(pid)} if pid in fr.CROPS else {}),
            **({PI.INPUTS_KEY: fr.INPUTS.pop(pid)} if pid in fr.INPUTS else {}),
            **({"envelope": env_rec} if env_rec is not None else {}),
            **({"faces_absent": absent} if absent else {}),
            **edges_rec,
            **({"faces_too_large": tr.skipped} if tr.skipped else {}), **({"faces_banded": tr.banded} if tr.banded else {}),
            CNT.FALLBACK_KEY: fr.SCALE_FALLBACK.pop(pid, {}),
            UR.KEY: UR.record(tr.rows_empty, edges_not_read, fr.EDGE_PERIOD, (fr.mdir.name, fr.MODEL_SHA1), tr.banded),
            "lines": tr.lines}


def summary_faces(fr: FaceRead, C: Any, own: str) -> None:
    """The summary's face lines: faces with no input, scale fallbacks, column cuts, cache use, bands, faces too large."""
    for why, fs in sorted(C.absent.items(), key=lambda kv: -len(kv[1])):
        print(f"not read, no input face: {len(fs)} faces: {why}: {fs[:10]}", flush=True)
    if C.fallbacks(CNT.ORACLE_NO_LINES):
        f = C.fallbacks(CNT.ORACLE_NO_LINES)
        print(f"oracle scale: {len(f)} faces have no gold lines and used the heuristic: {f[:10]}", flush=True)
    if C.fallbacks(CNT.NO_LINE_COUNT):
        f = C.fallbacks(CNT.NO_LINE_COUNT)
        print(f"NSCALE={fr.mode}: {len(f)} faces had no line count from the line model and used the heuristic: {f[:10]}",
              flush=True)
    if fr.GAP_EQUAL:
        print(f"oracle-gap: {len(fr.GAP_EQUAL)} faces with < 3 DETR boxes cut in equal widths{own}: {fr.GAP_EQUAL[:10]}", flush=True)
    if fr.COLUMNS == "detector":
        print(f"column detector {fr.DETECTOR_REC.get('model')} (threshold {fr.DETECTOR_REC.get('threshold')}): split "
              f"{len(fr.DETECTOR_SPLIT)} faces{own}: {fr.DETECTOR_SPLIT}", flush=True)
    if fr.LOGP_CACHE not in (None, ""):
        for c, (hit, made) in fr.LOGP_HITS.items():      # one line per cache
            print(f"LOGP_CACHE {c}: {hit} regions' posteriors read from it, {made} computed and stored{own}", flush=True)
    if C.banded:
        print(f"read in bands (scaled face too large for one pass): {len(C.banded)} faces: {C.banded[:10]}", flush=True)
    if C.too_large:
        print(f"NOT READ (scaled face > 2200 x 2200 px, scores 0): {len(C.too_large)} faces: {C.too_large[:10]}", flush=True)


def summary_surfaces(fr: FaceRead, C: Any) -> None:
    """The summary's edge, envelope and DETR-scale lines."""
    if fr.EDGES:
        print(f"edges {fr.EDGE_VERSION} ({','.join(fr.EDGES)}; {fr.EDGE_PERIOD}, {fr.EDGE_PERIOD_HOW}; "
              f"{'saved' if fr.EDGE_MANIFEST is not None else 'live'}): {C.edges_read} strips read; not read for want of a "
              f"scale (obverse < 3 DETR boxes) {len(C.edge_no_scale)}: {C.edge_no_scale[:10]}; too large "
              f"{len(C.edge_too_large)}: {C.edge_too_large[:10]}; face views the guard took out (I-366) "
              f"{len(C.edge_guarded)}: {C.edge_guarded[:10]}"
              + "".join(f"; not read ({why}) {len(v)}: {v[:10]}" for why, v in sorted(C.edge_other.items())), flush=True)
    elif fr.EDGE_VERSION not in (None, "") and fr.EDGE_PERIOD is not None:
        print(f"edges {fr.EDGE_VERSION}: none read on {fr.EDGE_PERIOD} ({fr.EDGE_PERIOD_HOW}): "
              f"{EDV.row(fr.EDGE_PERIOD, fr.EDGE_VERSION).why}", flush=True)
    if fr.ENVELOPE not in (None, ""):
        print(f"envelope {fr.ENVELOPE}: read on {len(C.envelope_tablets)} tablets {C.envelope_tablets[:10]}; not read: "
              + ("; ".join(f"{len(v)} faces: {k}" for k, v in sorted(C.envelope_absent.items(), key=lambda kv: -len(kv[1])))
                 or "none"), flush=True)
    if fr.mode == "detr":                     # every face read was scaled by its detector boxes or fell back
        f = C.fallbacks(CNT.FEW_BOXES)
        print(f"DETR scale: {C.faces_read - len(f)} of {C.faces_read} faces; heuristic fallback for {len(f)} with < 3 "
              f"boxes: {f[:10]} (a missing DETR file stops the read)"
              + (f"; not known for the {len(C.unrecorded)} tablets whose predictions were written before their fallbacks "
                 f"were recorded (I-444): {C.unrecorded[:10]}" if C.unrecorded else ""), flush=True)


def say_resume(fr: FaceRead, n_src: int, n_before: int) -> None:
    """RESUME: what is resumed, said before anything is read (IDEAS I-444)."""
    if fr.RESUME and not n_before:
        print(f"RESUME: runs/{fr.dst} holds no prediction yet: this attempt reads all {n_src} tablets of runs/{fr.src}", flush=True)
    elif fr.RESUME:
        oc = OD.RunConfig.read(RU.run_dir(fr.dst, "runs") / "config.json").as_dict()
        print(f"RESUME: runs/{fr.dst} holds the predictions of {n_before} of the {n_src} tablets of runs/{fr.src}, made by an "
              f"earlier attempt of this read (config.json written {oc.get('written')}, commit {oc.get('commit')}); "
              f"this attempt reads the other {n_src - n_before}", flush=True)


def main(code_dir: Path, *, i472: bool = False, historical: FI.HistoricalCheck | None = None) -> None:
    """The command (sys.argv: FACE_MODEL_DIR SRC_RUN DST_RUN [--photos DIR]). CODE_DIR: the command's folder, whose checkout's commit
    config.json records."""
    fr = FI.setup(sys.argv, code_dir, i472=i472, historical=historical)
    # the predictions' writer, made before config.json is written: a DST in the old layout stops here, its config untouched
    W = RU.pred_writer(fr.dst, runs_dir="runs", resume=fr.RESUME)
    write_config(fr)
    n_src = len(list((RU.run_dir(fr.src, "runs") / "tablets").iterdir()))
    n_before = len(W.by)                              # RESUME: the tablets an earlier attempt read (kept, not read again)
    say_resume(fr, n_src, n_before)
    with W:                                           # flushed every 30 s and on any exit, so the run's file is whole
        for d in sorted((RU.run_dir(fr.src, "runs") / "tablets").iterdir()):
            pid = d.name
            if fr.RESUME and W.has(pid):
                continue
            out = read_tablet(fr, pid)
            W.add(pid, out)
            print(pid, len(out["lines"]), flush=True)
    # The read's summary, counted from its predictions (readcounts, IDEAS I-444): the whole read's, the tablets an
    # earlier attempt read included (a resumed read once printed its own process's counters: "0 strips read").
    # Counters the predictions do not hold are this attempt's and say so when the read was resumed.
    C = CNT.count(W.by, I.GUARD_MARK)
    own = f" (this attempt's {C.tablets - n_before} tablets only)" if n_before else ""
    if n_before:
        print(f"resumed read: {n_before} tablets read by an earlier attempt, {C.tablets - n_before} by this one; the counts "
              f"below are the whole read's ({C.tablets} tablets), from its predictions, unless they say otherwise",
              flush=True)
    summary_faces(fr, C, own)
    summary_surfaces(fr, C)


if __name__ == "__main__":
    main(Path(__file__).parent)
