"""Train the segmentation-free face recogniser (cuneiform.reader.face_ctc.FaceCTC) on data/faces_* (FINDINGS §33).
Tablet-held-out val (5%). Optional warm start of the CNN backbone (and vocab) from a line CRNN dir.
Batches are formed by area so big faces don't blow VRAM.
usage: train_face.py DATA_DIR[,EXTRA_DIR ...] OUT_DIR epochs [crnn_init_dir] [face_init_dir]   (val split from DATA_DIR only)
env: LR_SCALE (continuation runs), EXCLUDE_PIDS=file (pids never to train on), EXCLUDE_FACES=file ("pid face" lines
     dropped from training only, val split unchanged),
     TRAIN_FRAC (seeded subset of training tablets, for learning curves; val split unchanged),
     TRAIN_SEED (REQUIRED, an integer, no default since I-261; seeds python, numpy and torch, so arm and control can
     share batch order, augmentation and init;
     recorded in meta.json; cuDNN CTC stays nondeterministic, so it narrows run-to-run variance without removing it),
     ENCODER=cnn|r50|r50d2|cnxt (IDEAS I-081, recorded in OUT_DIR/arch.json; r50 / r50d2 a ResNet-50 trunk,
     cuneiform.reader.resnet50_trunk; cnxt the ImageNet-22k ConvNeXt-T made atrous to the H/16 x W/4 grid, cuneiform.reader.convnext_trunk): with
     a face_init_dir of another encoder only its heads are continued, and the trunk comes from ENCODER_INIT (default:
     r50 the eBL DETR backbone data/ext/ebl_detr_weights/detr173_slim.pth; cnxt cnxface.WEIGHTS, checked by its
     SHA-256; "none" = random; an init of cnxface.INITS by its path, e.g. I-406's DINOv3 ConvNeXt-T, always checked
     by its pinned SHA-256 and loaded in its own key layout and normalisation). cnxt trains its pretrained part at cnxface.ENCODER_LR x LR_SCALE (1e-4: a third of
     the CNN trunk's continuation rate) and its new 1x1 projection at the heads' 5e-4 x LR_SCALE, under the same
     one-cycle schedule (two AdamW groups for the trunk; meta.json "encoder" records them); its blocks are
     checkpointed in training (the same function, about one more trunk forward pass, a third of the memory),
     ENCODER_SIZE=t|s|b (IDEAS I-403, ENCODER=cnxt only; default t: ConvNeXt-T, everything as before): the ConvNeXt
     size (cnxface.SIZES: s ConvNeXt-S, stage 3 27 blocks deep; b ConvNeXt-B, wider and as deep), its default
     ENCODER_INIT that size's pinned ImageNet-22k file; recorded in arch.json "encoder_size" and meta.json "encoder"
     "size" (both only when not t); a face_init_dir of cnxt and another size stops (a size change is a new trunk),
     MAX_CELLS (training batch area; default 24000),
     PRE_TEST2=1 (train although the data holds Ur III test2 tablets: only to reproduce a pre-2026-11-25 model),
     PRE_CARVE=1 (the same for the OB letters test and the Kassite MB val, IDEAS I-114). Tablets that nearly copy an
     evaluation text (evalsets.eval_near_copies, §86 item 48) stop the run unless their face set is a recorded legacy
     set (evalsets.LEGACY_FACE_SETS); the counts go to meta.json. No frozen val tablet (FROZEN_VAL) trains in a
     held-out run: a final check after the split and every exclusion stops on one (IDEAS I-447; meta.json
     "frozen_val_trained", absent from models trained before it, counts them: 0, or PRODUCTION's),
     KEEP=best|last (IDEAS I-107; REQUIRED, no default since I-261: best = face.pt is the epoch with the lowest SER on
     the selection set; last = the final epoch, so no set is looked at to choose it),
     VAL_SPLIT_FROM=<model dir> (IDEAS I-276; default unset: the seeded 5% of DATA_DIR): the val split is that
     model's (meta.json val_pids, where its tablets are in the data), for a continuation on rebuilt data
     (val_split_from); recorded in meta.json "val_split_from" and "recipe". Under PERIODS (IDEAS I-337, I-079's next
     trunk) it takes one entry per period it sets, VAL_SPLIT_FROM=<period>:<model dir>[,<period>:<model dir> ...]:
     that period's split is that model's (val_split_from on the period's rows), every other period keeps its own
     (period_val_split); a malformed entry, a period not in PERIODS, a period named twice or a model without
     meta.json val_pids stops the run. meta.json "val_split_from" then holds {"periods": {period: ...}},
     VAL_FROM=train:<frac> (IDEAS I-107; default: the selection set is the val split, which for OB and Ur III is the
     frozen OB val / Ur III val. train:<frac> instead holds out a seeded <frac> of the TRAINING tablets (sel_pids,
     never trained on, none of them in a frozen set or training_exclusions()) and chooses the epoch on them; the val
     split stays held out and is not read during training). Both are recorded in meta.json,
     KEEP_EPOCHS=k (IDEAS I-063, checkpoint averaging; default unset: off, files and meta.json as without it): also
     save each epoch's weights as OUT_DIR/face_ep{N}.pt, deleting older ones so only the last k stay on disk (k <=
     epochs). face.pt is still chosen by KEEP. meta.json gets "keep_epochs" and "epoch_files" (epoch, file, its SER).
     RESUME needs the same k (recorded in state.pt), with one exception (IDEAS I-374): a state.pt written without
     KEEP_EPOCHS may be resumed with it (a later stage of a job split at its gates), and the files start at the
     resumed epoch (state.pt and meta.json "keep_epochs_from": the first epoch kept; the log says so); the weights
     trained are the same either way. A fresh run stops when OUT_DIR already holds face_ep*.pt files.
     scripts/recog/average_checkpoints.py averages them.
     channels_last (IDEAS I-214, §86 item 93; always on since I-338, stamped "channels_last": "v1" in meta.json
     "pipeline"): the model and each input batch (training and the epoch-end val pass) in torch.channels_last memory
     format, so cuDNN runs the conv trunk in NHWC (~1.13x faster steps, the I-213 benchmark, 47d20b1226:scripts/wsl/train_bench.py).
     Only 4-D tensors change layout. face.pt holds the same values (load_state_dict ignores the strides:
     tests/recog/test_channels_last.py). meta.json "channels_last": true; RESUME needs the same setting (state.pt). The flag
     CHANNELS_LAST is retired: 1 is accepted, anything else stops; only a declared legacy override (PIPELINE_LEGACY,
     cuneiform.settings.feature_flags.LEGACY: I-289 repeats a chain trained in NCHW) trains without it.
     BATCH_SHAPE=bucket (IDEAS I-268; default unset: area_batches, training, state.pt and meta.json unchanged): the
     training batches hold faces of similar height and width, MAX_CELLS capping their padded cells (shape_batches),
     instead of faces of similar area capped on their summed areas, which pads a tall face and a wide one to both
     (FINDINGS §86 item 108). Every face is still drawn once an epoch; the val pass and the collapse guard keep
     area_batches; the LR schedule's step count is the new batching's own. meta.json "batch_shape" and recipe env;
     RESUME needs the same setting (state.pt "batch_shape"). Any other value stops. batch_memory.py replays it.
     MASKING=p=P,rate=R,area=LO-HI,aspect=LO-HI (IDEAS I-321; default unset: off, training, state.pt and meta.json
     unchanged): noise-filled random erasing on each training face after augment_face (facectc.parse_masking and
     apply_masking: a face is masked with probability p, then k ~ Poisson(rate x its sign cells) rectangles of area
     U[area] sign cells and width/height log-U[aspect], each pixel drawn from the face's own pixels). Every key is
     required; an unknown key or a value out of range stops. The masks draw from a generator of their own (facectc.mask_rng, seeded from each loader process's torch
     seed), so every other augmentation draw, batch and shape is the run's without masking: a seed-matched control sees
     the same faces and jitter, and batch_memory.py's replay needs no change. meta.json "masking" (the setting) and
     recipe env; RESUME needs the same setting (state.pt "masking"); reg.py diff field "masking".
     AUGMENT=p=P,shear=DEG,persp=F,shift=F,elastic=PX (IDEAS I-423; default unset: off, training, state.pt and meta.json
     unchanged): a mild geometric warp of each training face after the scale jitter and rotation and before the
     photometric half (facectc.parse_augment / apply_augment: with probability p one remap of a shear, corner moves, a
     shift and a smooth elastic field, the output the input's size, the border replicated). Every key is required. The
     warps draw from a generator of their own (facectc.augment_rng), so every other augmentation draw, batch and shape
     is the run's without it (a seed-matched control sees the same faces and jitter; batch_memory.py's replay holds).
     meta.json "augment" and recipe env (reg.py diff: env_other); RESUME needs the same setting (state.pt "augment").
     LINE_CUT=p_face=P,p_line=Q,align=FILE (IDEAS I-554, an open experiment; default unset: off, training, state.pt and
     meta.json unchanged): rows whose ink stops mid-row (cuneiform.reader.linecut): on a training face drawn with
     probability P, each target line of two or more signs drawn with probability Q is cut after a random sign k (every
     dropped sign's aligned column right of every kept one's); right of the midpoint between them, within the line's
     aligned rows +- 2 grid rows clipped short of the neighbouring lines (a line with no room is not cut, counted), the
     stored sample is replaced by its own blur, and the line's targets k + 1 .. n are dropped. The cells come from FILE,
     the forced alignment of the training rows to the face init (scripts/data/align_faces.py, stamped with the init's
     face.pt SHA-256); a missing file, another model's, a training row it lacks or aligns to another target, a band row
     (FACE_BANDS) stops; a row it could not align trains uncut (counted). The cut acts on the stored sample before
     augment_face and draws from a generator of its own (linecut.rng), so every other draw, batch and shape is the
     run's without it. meta.json "line_cut" (its counts and expected_cut_share) and recipe env (reg.py diff:
     env_other); RESUME needs the same setting (state.pt "line_cut").
     A row with a "wild" list (I-421's wildcard pseudo-labels) stops the run: its loss, WILDCARD_CTC, was removed
     (I-632), and as hard labels the rows would teach the read's wildcards and omissions as gold.
     Speed behaviour (IDEAS I-186 / I-258, §86 item 105; numerically identical, always on, the flags PIN_MEMORY and
     ONE_SYNC retired by I-338: 1 accepted, anything else stops; meta.json "speed" records them as before):
       page-locked batches: the loader returns batches in page-locked memory and the step copies them (and the
         concatenated targets) to the GPU without blocking. The same bytes arrive. No effect on CPU.
       one sync: one host-device synchronisation per step instead of three: backward and the clipping always run, one
         check of isfinite(loss) & isfinite(gn) decides the step, and the epoch's loss sum is a float64 tensor on the
         device read only when printed. A skipped step drops its gradients as before. The same arithmetic as the old
         path (tests/recog/test_train_speed.py; its last commit is in notebook/REMOVED.md).
     GPU memory (IDEAS I-267, §86 item 108; cuneiform/gpumem.py; GPU runs only, nothing changes on CPU). The cache
     release (always on; the flag CACHE_RELEASE retired by I-338: 1 accepted, anything else stops):
     torch.cuda.empty_cache() before and after the val pass and after any training step that leaves the
     allocator holding more than gpumem.RELEASE_FRAC of the memory the process can use (the step's logits, losses and
     targets are dropped first, unconditionally: a del changes no number). On Windows an allocation beyond the card
     spills to system memory instead of failing, so the allocator never frees its cache and one outsized batch slowed
     every later step 5-6x (the MB refresh, FINDINGS §86 item 108). Released blocks hold nothing any later step reads;
     the one channel to a different number is cuDNN's plan choice under memory pressure (gpumem's docstring), a
     rounding-level difference the check job looks for. On CPU: identical (tests/recog/test_gpumem.py). Every GPU run logs
     per epoch its peak allocated / reserved
     memory (training part and val pass, reset each epoch), the largest padded batch and the releases, warns when
     peak reserved passes 90% of the card, a batch's live tensors exceed what the process can hold, or (Windows
     counter "GPU Process Memory") its shared GPU memory passes 0.5 GB; the progress lines add reserved and shared
     memory; meta.json "gpu_memory" holds the record.
     The FaceCTC capacity of I-085 (FACE_ARCH, FACE_INIT_WIDEN, CNN_CKPT) was removed with its card (I-419,
     notebook/REMOVED.md): every cnn model trains at FaceCTC's default architecture; a face init with another one
     (arch.json capacity keys: mp-face-22) stops, and the readers still build such a model from its arch.json.
     STOP_AFTER=k (IDEAS I-207 seed diagnostic; default unset: off, everything unchanged): stop after epoch k (1 <= k <
     epochs) exactly as a kill at that epoch boundary would, so the first k epochs train on the LR schedule of the full
     `epochs`-epoch run (a run with epochs=k would warm up and anneal k times faster). OUT_DIR keeps face.pt (with
     KEEP=last: epoch k), state.pt and no meta.json (the run is unfinished: nothing reads it as a model); rerunning
     the same command without STOP_AFTER resumes it. Not a recipe variable (it changes when the run stops, not what
     it trains). A resumed state already at or past epoch k stops.
     PROFILE_STEPS=N (IDEAS I-451; default unset: off): the run's first N steps measured into OUT_DIR/profile.json,
     then exit 0 with nothing saved (cuneiform.runlimits; a fresh OUT_DIR only). Not a recipe variable.
     PRODUCTION=<held-out model> (IDEAS I-212; default unset: off, everything unchanged): a production reader, the
     adopted recipe retrained on all gold for drafting the corpus. OUT_DIR's name must hold "-prod" as a word
     (evalsets.PRODUCTION_NAME); KEEP=last must be set and VAL_FROM unset (nothing is held out to choose on); no val
     split is taken (the frozen val sets train) and no val SER is computed; the frozen-test, carved-out and near-copy
     guards are replaced by evalsets.production_training_problem (stops on any tablet of an unread single-use set, its
     twins, near-copies v1|v2 or museum-number matches). <held-out model> (data/models/<name>, must exist) is the
     model of the same recipe whose held-out scores are quoted for this one. meta.json "production" and lineage
     "production" record it, the sets trained on and the sets left out; face_infer.py refuses the model, and every
     descendant, on every frozen set (evalsets.lineage_problem).
     INTERMEDIATE_CTC=control|aux (I-454): fresh ConvNeXt heads, plain CTC, prior. Both track the first
     32 projection gradients and checkpoint worker streams. aux adds 0.1 times local CTC in training only.
     PERIODS=p1,p2,... (IDEAS I-079, one model over several periods; a choice of the job since I-419, F-0143 / F-0154;
     default unset: one period, training, state.pt and meta.json as for a single period): one period name ([a-z0-9]+) per data dir, in the order of DATA_DIR[,EXTRA_DIR ...]. Each
     period gets its own val split, exactly the one train_face takes when that period is trained alone with its first
     listed dir as DATA_DIR (its frozen val set, or the seeded 5% of that dir's tablets), so a per-period fine-tune
     from the joint model holds out the same tablets. Several frozen val sets may then be in the data, one per period.
     A tablet in the dirs of two periods stops the run (it would train twice under two periods; split the dir, e.g.
     scripts/data/subset_faces.py). The vocabulary is the usual one over all periods' training faces (an init's
     classes, then every sign seen >= 3 times in the pooled training rows, not in a PERIOD_BALANCE draw): a superset
     of the union of the periods' own >= 3 inventories. The epoch-end val pass also prints each period's SER. meta.json "periods" (dirs,
     train / val faces and tablets per period) and "period_ser" (per epoch); RESUME needs the same setting.
     PERIOD_BALANCE=e[:cap] (IDEAS I-079, a choice; needs PERIODS; default unset: every training face once an epoch, as without
     it): each epoch draws as many faces as the training set holds, split between the periods in proportion to
     n_p ** e (e in [0, 1]: 1 = their natural shares, .5 = square root, 0 = equal), a period drawing at most cap times
     its own faces (default cap 1e9: none; the excess goes to the others in proportion). A period drawn below its size
     gets a fresh random subset each epoch, one above it every face k times and a random rest. The plan (faces drawn
     per period and epoch, and the multiple of its own size) is printed at the start and stored in meta.json
     "period_balance"; the LR schedule's step count comes from one draw. RESUME needs the same setting.
     PERIOD_REPLAY=p:r (IDEAS I-079 arm b', I-272, a choice; needs PERIODS and PERIOD_BALANCE; default unset: off, training
     unchanged): a fine-tune on period p with a replay share r (0 < r < 1) of the other periods. Each epoch draws
     every training face of p exactly once, plus n_p x r / (1 - r) faces of the other periods (r .5: as many as p
     has), split between them as PERIOD_BALANCE splits (n ** e, at most cap x a period's own faces) and drawn fresh
     each epoch (a subset below a period's size). The epoch is then n_p / (1 - r) faces, not the training set's size,
     so p's exposure per epoch is the same as when p trains alone. meta.json "period_balance" gains "replay"
     {period, share}; RESUME needs the same setting.
     BLANK_INIT=prior|none (IDEAS I-243; unset: facectc.BLANK_INIT_DEFAULT, "none" today: the output layer as
     nn.Linear initialises it, training unchanged): prior starts the blank's output bias at log(p / (1 - p)) +
     logsumexp(the other biases), p = the training rows' expected blank frame share (1 - target labels / CTC frames,
     ~.984 for Ur III), so the first outputs give blank probability p (facectc.init_blank_bias: the prior-probability
     init of Lin et al. 2017 applied to CTC's frame prior). Against the <nl>-filler collapse (FINDINGS §86 item 87:
     some seeds learn <nl> as the filler class in epoch 1 and never recover). Fresh heads only: prior with a
     face_init_dir stops. The effective setting is always recorded, set or not: meta.json and state.pt "blank_init"
     = {rule: prior | none} (prior adds p_blank and bias) and meta.json "recipe" "blank_init" = the rule; RESUME needs
     the same rule (a state.pt without the record is none). The default can later become "prior when there is no
     face_init_dir, none otherwise" by one line in facectc (BLANK_INIT_DEFAULT = "prior_if_fresh"; see there).
     COLLAPSE_GUARD=0|1 (IDEAS I-243; default on): after epoch 1, the argmax shares of blank and <nl> over the val (or
     selection) faces' frames (PRODUCTION: 300 training faces, drawn with Random(0)) are printed and recorded in
     meta.json / state.pt "collapse_guard"; with the guard on, blank < .8 or <nl> > .1 (healthy runs: blank >= .98,
     <nl> <= .004; collapsed: blank .06, <nl> .94) fails the run: a loud message, exit status 1, the epoch-1 weights
     kept as face_failed.pt (no face.pt, no state.pt) and a meta.json with "failed" set; never a restart. A later
     run into that OUT_DIR stops. COLLAPSE_GUARD=0 trains through (to observe a collapse). Not a recipe variable: on a
     run that passes it changes nothing but the log line and the meta.json record.
THE SIZE RULE (IDEAS I-475; cuneiform.facefilter, the one source): a row whose stored sample is under 32 px on a side
or whose target holds more than 400 tokens is left out of training and val, as since the first face trainer; it is
now counted by reason and by period (or dir), logged, and recorded in meta.json "row_filter" with each face it left
out (absent from models trained before it). FACE_BANDS=v1 (IDEAS I-475, an experiment for the next trunk, I-472;
default unset: long rows dropped, the data unchanged): a row over 400 tokens trains as line bands instead
(facefilter.band_rows: the fewest equal-share bands of gold lines within 400 tokens, each cut moved within half a line
pitch to the gap between written lines; the loader crops the band from the stored sample). meta.json "row_filter"
"banded" and recipe env; RESUME needs the same setting (state.pt "face_bands"); batch_memory.py replays it.
TRAIN_STRICT=v1 (IDEAS I-476, an experiment for the next trunk; default unset: as before): the epoch-end val SER counts
a gold sign outside the vocabulary as an error (the reference is the gold names, so <unk> never matches <unk>), the
lenient SER logged and recorded beside it; the training faces whose target needs more frames than their grid (CTC's
loss infinite, zeroed by zero_infinity) are counted per epoch, logged and recorded. The data and the loss do not change
(cuneiform.trainstrict). meta.json "train_strict"; RESUME needs the same setting (state.pt "train_strict_version").
meta.json "lineage" (IDEAS I-208) records the data dirs with a fingerprint, the inits and, copied from each init, its
own lineage ("ancestors"), so a later read of a single-use set can see everything the model descends from
(evalsets.lineage_problem; scripts/studies/lineage_report.py).
Resumable: OUT_DIR/state.pt is written after every epoch and removed at the end; rerunning the same command
continues from it, with the uninterrupted run's batches and augmentation (cuneiform.reader.loader_streams, I-636). It
also records the val split (val_pids, IDEAS I-399), so the epoch files of a run stopped at a gate
can be averaged into a model with its own meta.json (average_checkpoints.py). A run with no progress for STALL_S dumps
its stacks and exits.
No early stopping: under the one-cycle LR schedule the gains come in the final annealing epochs (IDEAS I-051).
Removed options (IDEAS I-259, notebook/REMOVED.md: the finding that closed each and the last commit that had it):
CTC_PRIOR (label-prior CTC, I-194), DCTC (I-195), SCALE_BLANK (I-209), FUSED_ADAMW and CUDNN_BENCHMARK (I-186),
CTC_SHORTCUT (I-322's training-only CTC head on the CNN trunk), WILDCARD_CTC and MOMENTUM_PL (I-421's wildcard + star CTC
and online momentum pseudo-labelling, I-632), INPUT (I-041(c)'s chroma input, I-632). Each
stops the run when set to anything but the value the old code read as off (cuneiform.settings.removed_options); a state.pt written with
one of them stops a RESUME.
Each val pass also writes every val tablet's counts and decodes to OUT_DIR/val_counts.json and val_decodes/
(cuneiform.valcounts, IDEAS I-626; always; meta.json "period_ser" is summed from them).
TRAIN_WORKERS (default 4) loader processes (on Windows they end with this process, however it ends: cuneiform.processes.pool,
I-433); runs on CPU when no GPU is visible (tests)."""
import faulthandler
import json
import os
import random
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import torch
import torch.nn as nn
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, "src")
ROOT = Path(__file__).resolve().parents[2]
from cuneiform import gpumem as GM  # noqa: E402
from cuneiform.reader import intermediate_ctc as IC, loader_streams as LST  # noqa: E402
from cuneiform.reader.intermediate_ctc import LossSum  # noqa: E402
from cuneiform.reader import face_ctc as F  # noqa: E402
from cuneiform.reader import face_arrays as FA  # noqa: E402
from cuneiform.reader import vocab as VOC  # noqa: E402
from cuneiform.settings import feature_flags as FF  # noqa: E402
from cuneiform.settings import removed_options as RM  # noqa: E402
from cuneiform import hostmem as HM  # noqa: E402
from cuneiform.paths import code_state as CS  # noqa: E402
from cuneiform.paths import repo_files as BF  # noqa: E402
from cuneiform import ondisk as OD, sealedguard as SG  # noqa: E402
from cuneiform import epochfiles as EF, valcounts as VC  # noqa: E402
from cuneiform.reader import convnext_trunk as CX  # noqa: E402
from cuneiform.reader import linecut as LC  # noqa: E402
from cuneiform.processes import pool as PAR  # noqa: E402
from cuneiform import ondisk_files as ODF, ondisk_rows as ODR  # noqa: E402
from cuneiform.facefilter import parse_periods  # noqa: E402  (I-079; train_face.parse_periods for its replays)
from cuneiform import facefilter as FL, facetarget as FT, frozenval as FV, runlimits as RL, trainstrict as TS  # noqa: E402
from cuneiform.reader.resnet50_trunk import R50Trunk, load_detr  # noqa: E402

ENV = os.environ
# the feature flags (cuneiform.settings.feature_flags, I-338): retired flags and legacy overrides checked; meta.json "pipeline"
PIPELINE = FF.start("scripts/recog/train_face.py")
LR_SCALE = FF.get("LR_SCALE")                        # <1 for continuation runs
WORKERS = int(ENV.get("TRAIN_WORKERS", "4"))
DEV = "cuda" if torch.cuda.device_count() else "cpu"   # is_available() is True even with no visible device
STALL_S = 1200             # no progress for 20 min (a wedged loader): dump the stacks and exit, so it can resume
# options removed by I-259 (notebook/REMOVED.md): set to anything but the value the old code read as off, the run stops
RM.check(ENV, RM.TRAIN_FACE, "train_face.py")
CL = FF.on("channels_last")                          # I-214, adopted (§86 item 93): always, unless a legacy override
BATCH_SHAPE = FF.get("BATCH_SHAPE")                  # I-268; None = area_batches (training unchanged)
STRICT = TS.setting(FF.get("TRAIN_STRICT"))          # I-476; None = off (the val SER as before; the loss never changes)


def masking_setting(env) -> dict[str, Any] | None:
    """MASKING (I-321) parsed (facectc.parse_masking; None = off)."""
    return F.parse_masking(FF.get("MASKING", env))


MASK = masking_setting(ENV)                           # I-321; None = off (training unchanged)
MASK_SPEC = MASK["spec"] if MASK is not None else None


AUG = F.parse_augment(FF.get("AUGMENT", ENV))       # I-423; None = off (training unchanged)
AUG_SPEC = AUG["spec"] if AUG is not None else None


CUT = LC.parse(FF.get("LINE_CUT", ENV))                # I-554; None = off (training unchanged)


def pseudo_rows_problem(rows: list[dict[str, Any]]) -> str | None:
    """Why the rows cannot train, or None: a row with a "wild" list is one of I-421's wildcard pseudo-labels, whose
    loss (WILDCARD_CTC) was removed (I-632); as hard labels it would teach the read's wildcards and omissions as gold."""
    ps = [r for r in rows if "wild" in r]
    if ps:
        d = sorted({Path(r["path"]).parent.parent.as_posix() for r in ps})
        return (f"{len(ps)} rows of {', '.join(d)} are wildcard pseudo-labels (a \"wild\" list, I-421): their loss, "
                "WILDCARD_CTC, was removed (I-632; notebook/REMOVED.md names the last commit that trains them), and as "
                "hard labels they would teach the read's wildcards and omissions as gold")
    return None


# Speed behaviour (I-186 / I-258 / I-267, numerically identical; always on since I-338, stamped in meta.json "pipeline"):
# page-locked batches and non-blocking copies, one host sync per step, the CUDA cache freed around peak batches. The
# flags PIN_MEMORY, ONE_SYNC and CACHE_RELEASE are retired (1 accepted, anything else stops); their old paths are gone
# (notebook/REMOVED.md names the last commit with them).
# meta.json "speed", recorded as before (the registry and recipe.py read it); the cache release is meta.json
# "gpu_memory" "cache_release" (cuneiform.gpumem.Watch: always true)
SPEED = {"pin_memory": True, "one_sync": True}
SPEED_ON = [k for k, on in SPEED.items() if on]       # the "faces train" log line lists these
BLANK_INIT = F.parse_blank_init(FF.get("BLANK_INIT"))  # I-243; None = unset (main resolves the default)
GUARD = F.parse_collapse_guard(FF.get("COLLAPSE_GUARD"))   # I-243; on unless COLLAPSE_GUARD=0


def parse_period_balance(v: str | None, periods: list[str] | None) -> tuple[float, float] | None:
    """PERIOD_BALANCE (I-079): None when unset, else (exponent in [0, 1], cap >= 1); needs PERIODS."""
    if v is None:
        return None
    if periods is None:
        sys.exit("PERIOD_BALANCE needs PERIODS (the period of each data dir)")
    try:
        e, cap = (float(x) for x in (v.split(":") if ":" in v else (v, "1e9")))
    except ValueError:
        raise SystemExit(f"PERIOD_BALANCE={v!r}: expected e or e:cap, e.g. 0.5:3") from None
    if not (0 <= e <= 1 and cap >= 1):
        sys.exit(f"PERIOD_BALANCE={v!r}: e must be in [0, 1] and cap >= 1")
    return e, cap


def parse_period_replay(v: str | None, periods: list[str] | None,
                        balance: tuple[float, float] | None) -> tuple[str, float] | None:
    """PERIOD_REPLAY (I-079 arm b'): None when unset, else (period, replay share in (0, 1)); needs PERIODS and
    PERIOD_BALANCE (which splits the replayed faces between the other periods)."""
    if v is None:
        return None
    if periods is None or balance is None:
        sys.exit("PERIOD_REPLAY needs PERIODS and PERIOD_BALANCE (PERIOD_BALANCE splits the replayed faces between "
                 "the other periods)")
    p, _, r = v.partition(":")
    try:
        share = float(r)
    except ValueError:
        raise SystemExit(f"PERIOD_REPLAY={v!r}: expected period:share, e.g. mb:0.5") from None
    if p not in periods:
        sys.exit(f"PERIOD_REPLAY={v!r}: {p!r} is not one of PERIODS {sorted(set(periods))}")
    if not 0 < share < 1:
        sys.exit(f"PERIOD_REPLAY={v!r}: the share must be strictly between 0 and 1")
    return p, share


def balance_plan(sizes: dict[str, int], e: float, cap: float, total: float | None = None) -> dict[str, int]:
    """Faces to draw per period and epoch: `total` in all (default sum(sizes)), shares proportional to n ** e, no
    period above cap * n (water-filling: a capped period's excess goes to the uncapped ones in proportion to their
    shares)."""
    total = sum(sizes.values()) if total is None else total
    w = {p: n ** e for p, n in sizes.items() if n}
    plan, free = {}, dict(w)
    left = total
    while free:
        s = sum(free.values())
        over = {p for p in free if left * free[p] / s > cap * sizes[p]}
        if not over:
            plan.update({p: left * free[p] / s for p in free})
            break
        for p in over:
            plan[p] = cap * sizes[p]; left -= plan[p]; del free[p]
    return {p: round(plan.get(p, 0)) for p in sizes}


def epoch_plan(sizes: dict[str, int], balance: tuple[float, float],
               replay: tuple[str, float] | None = None) -> dict[str, int]:
    """Faces to draw per period and epoch: PERIOD_BALANCE's plan, or with PERIOD_REPLAY=p:r every face of p once and
    n_p x r / (1 - r) faces of the others, split between them by PERIOD_BALANCE (e, cap)."""
    if replay is None:
        return balance_plan(sizes, *balance)
    p, r = replay
    if not sizes.get(p, 0):
        sys.exit(f"PERIOD_REPLAY: period {p} has no training faces")
    rest = {q: n for q, n in sizes.items() if q != p}
    if not sum(rest.values()):
        sys.exit("PERIOD_REPLAY: the other periods have no training faces to replay")
    want = sizes[p] * r / (1 - r)
    plan = balance_plan(rest, *balance, total=want)
    if sum(plan.values()) < round(want) - len(rest):     # every other period at its cap: the share cannot be met
        sys.exit(f"PERIOD_REPLAY: {round(want)} replayed faces an epoch exceed what the other periods give under "
                 f"PERIOD_BALANCE's cap ({sum(plan.values())})")
    return {**{q: plan.get(q, 0) for q in sizes}, p: sizes[p]}


def balanced_draw(rows: list[dict[str, Any]], plan: dict[str, int]) -> list[int]:
    """One epoch's row indices under PERIOD_BALANCE: per period, plan[p] draws of its rows (python's random:
    TRAIN_SEED, resume)."""
    idx: dict[str, list[int]] = {}
    out: list[int] = []
    for i, r in enumerate(rows):
        idx.setdefault(r["period"], []).append(i)
    for p in sorted(plan):
        k, have = plan[p], idx.get(p, [])
        reps, rest = divmod(k, len(have)) if have else (0, 0)
        out += have * reps + random.sample(have, rest)
    return out


def parse_period_split_from(v: str | None, periods: list[str]) -> dict[str, str] | None:
    """VAL_SPLIT_FROM under PERIODS (I-337): None when unset, else {period: model dir}; anything else stops (rule 4)."""
    if v in (None, ""):
        return None
    out: dict[str, str] = {}
    for part in v.split(","):
        p, sep, m = part.partition(":")
        if not sep or not p or not m:
            sys.exit(f"VAL_SPLIT_FROM={v!r}: under PERIODS give <period>:<model dir>[,<period>:<model dir> ...]")
        if p not in periods:
            sys.exit(f"VAL_SPLIT_FROM={v!r}: {p!r} is not one of PERIODS {sorted(set(periods))}")
        if p in out:
            sys.exit(f"VAL_SPLIT_FROM={v!r}: period {p!r} named twice")
        out[p] = m
    return out


def period_val_split(rows: list[dict[str, Any]], dirs: list[Path], periods: list[str],
                     split_from: dict[str, str] | None = None) -> set[str]:
    """PERIODS (I-079): the union of each period's own val split (val_split on that period's rows, its first listed dir
    as DATA_DIR), or, for a period SPLIT_FROM names (VAL_SPLIT_FROM under PERIODS, I-337), that model's split of the
    period's rows (val_split_from). A tablet in two periods' dirs stops the run."""
    seen: dict[str, str] = {}
    for r in rows:
        p = periods[r["dir"]]
        if seen.setdefault(r["pid"], p) != p:
            sys.exit(f"PERIODS: tablet {r['pid']} is in the dirs of {seen[r['pid']]} and {p}; a tablet trains under one "
                     "period (split the dir, scripts/data/subset_faces.py)")
    vp: set[str] = set()
    for p in dict.fromkeys(periods):
        first = periods.index(p)
        sub = [dict(r, dir=0 if r["dir"] == first else 1) for r in rows if periods[r["dir"]] == p]
        vp |= val_split_from(sub, split_from[p], period=p) if split_from is not None and p in split_from else val_split(sub, dirs[first])
    return vp


def split_for(rows: list[dict[str, Any]], dirs: list[Path], periods: list[str] | None, env, prod: bool) -> set[str]:
    """The val split train_face holds out (batch_memory.py replays it with this function): none for PRODUCTION; per
    period under PERIODS (VAL_SPLIT_FROM per period); else VAL_SPLIT_FROM's model's, or the seeded 5% of DATA_DIR."""
    sf = FF.get("VAL_SPLIT_FROM", env)
    if prod:
        if sf:
            sys.exit("VAL_SPLIT_FROM is for a run with a val split (not PRODUCTION)")
        return set()
    if periods is not None:
        return period_val_split(rows, dirs, periods, parse_period_split_from(str(sf) if sf else None, periods))
    return val_split_from(rows, sf) if sf else val_split(rows, dirs[0])


def to_dev(x: torch.Tensor) -> torch.Tensor:
    """An input batch on DEV, copied without blocking, in channels_last (CL; off only under a legacy override)."""
    x = x.to(DEV, non_blocking=True)
    return x.contiguous(memory_format=torch.channels_last) if CL else x


def targets_to_dev(tgt: list[torch.Tensor]) -> torch.Tensor:
    """The batch's concatenated targets on DEV: on a GPU through page-locked memory without blocking, else
    torch.cat(tgt).to(DEV) (the same values)."""
    tc = torch.cat(tgt)
    return tc.pin_memory().to(DEV, non_blocking=True) if DEV == "cuda" else tc.to(DEV)


def loader_opts() -> dict[str, Any]:
    """The training DataLoader's speed options: pin_memory on a GPU, else False."""
    return {"pin_memory": DEV == "cuda"}


def encoder_init_path(enc: str, v: str | None, size: str = "t") -> str:
    """ENCODER_INIT for a fresh non-cnn trunk: the value as given ("none" = random), else the encoder's own weights
    (r50: the eBL DETR backbone; cnxt: the pinned file of its SIZE, cnxface.SIZES, under the data root), as recorded in
    meta.json "lineage"."""
    if v not in (None, ""):
        return v
    if enc == "cnxt":
        return "data/" + CX.SIZES[CX.check_size(size)].weights["path"]
    return "data/ext/ebl_detr_weights/detr173_slim.pth"


def trunk_groups(net: F.FaceCTC, enc: str, init: bool, lr_scale: float) -> tuple[list[dict[str, Any]], list[float], dict[str, Any] | None]:
    """The trunk's AdamW groups, their peak LRs and (cnxt only) meta.json's "encoder" record. cnn / r50 / r50d2: one
    group, 3e-4 x lr_scale with an init (a line CRNN or face model), else 1e-3 x lr_scale (as always). cnxt (I-081):
    the pretrained part at cnxface.ENCODER_LR x lr_scale and the new projection at the heads' 5e-4 x lr_scale,
    whether the trunk comes from the pretrained file or from a cnxt face model (a fine-tune keeps the ratio)."""
    if not isinstance(cnn := net.cnn, CX.CnxTrunk):      # every encoder but cnxt (FaceCTC builds it for cnxt only)
        lr = (3e-4 if init else 1e-3) * lr_scale
        return [{"params": net.cnn.parameters(), "lr": lr}], [lr], None
    a, b = CX.ENCODER_LR * lr_scale, 5e-4 * lr_scale
    rec = {"name": enc, "groups": [{"name": "pretrained", "lr": a, "params": sum(p.numel() for p in cnn.pretrained_params())},
                                   {"name": "projection", "lr": b, "params": sum(p.numel() for p in cnn.new_params())}],
           "checkpointing": "every ConvNeXt block in training (torch.utils.checkpoint, non-reentrant)",
           "dw_kernel": cnn.dw_kernel,            # the depthwise convolutions' kernel (cnxface.DW_KERNEL; I-081)
           **({"size": cnn.size} if cnn.size != "t" else {})}   # I-403: recorded only when not t
    return [{"params": cnn.pretrained_params(), "lr": a}, {"params": cnn.new_params(), "lr": b}], [a, b], rec


def make_opt(groups: list[dict[str, Any]]) -> torch.optim.AdamW:
    """train_face's AdamW over `groups` (weight decay 1e-4)."""
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def update(net: nn.Module, opt: torch.optim.Optimizer, loss: torch.Tensor, *, stop: bool = False) -> bool:
    """One optimiser step on `loss` (gradients cleared first, norm clipped at 5). Returns False, with the gradients
    cleared and no step, when the loss or the gradient norm is not finite (one bad batch must never poison the weights).
    One host sync (I-186; backward always, one check of isfinite(loss) & isfinite(gn) decides: the same arithmetic as
    the old three-sync path, tests/recog/test_train_speed.py)."""
    opt.zero_grad()
    loss.backward()
    gn = nn.utils.clip_grad_norm_(net.parameters(), 5)
    bad = not bool(torch.isfinite(loss) & torch.isfinite(gn))
    if bad:
        opt.zero_grad()
        if stop:
            raise SystemExit("INTERMEDIATE_CTC skipped a nonfinite update")
        return False
    opt.step()
    return True


VAL_CELLS = 24000         # sum over a batch of (H/16)*(W/4); keeps a batch under ~8 GB
MAX_CELLS = FF.get("MAX_CELLS") or VAL_CELLS           # training batches. The val batches stay at VAL_CELLS: the BiLSTMs see each batch's padding, so val SER (checkpoint choice) must not change
# with the training batch size.


class DS(torch.utils.data.Dataset[Any]):
    """mask: MASKING's parsed setting (I-321; training rows only, None = off). It travels with the dataset into the
    loader's worker processes; each process draws its masks from a generator of its own (facectc.mask_rng), created at
    its first masked face from its torch seed, so no other augmentation draw changes. aug: AUGMENT's (I-423; training
    rows only, None = off), drawn the same way from facectc.augment_rng. LINE_CUT (CUT, I-554; training rows with
    their aligned cells, linecut.attach) cuts the stored sample before augment_face, drawn from linecut.rng."""
    def __init__(self, rows, vocab, train, mask=None, aug=None):
        self.rows, self.vocab, self.train, self.mask, self.aug = rows, vocab, train, mask, aug
        self.gens = LST.Generators()      # this process's generators; a resume restores them (I-636)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        if (g := FL.crop(cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE), r)) is None:   # unreadable: stop here, not in
            raise ValueError(f"{r['path']}: not a readable face image")    # augmentation (FL.crop: a FACE_BANDS band)
        g, signs = LC.apply(g, r, CUT if self.train else None, self.rng)   # I-554: cut, its dropped targets gone
        if self.train:
            g = F.augment_face(g, aug=self.aug, rng=self.rng(F.augment_rng) if self.aug else None)
            if self.mask:
                g = F.apply_masking(g, self.mask, self.rng(F.mask_rng))[0]
        return g, self.vocab.encode(signs)

    def rng(self, make):
        """This process's generator MAKE (facectc.mask_rng for the masks, augment_rng for the warps, linecut.rng for
        the cuts: each salted apart), made once from the process's torch seed (loader_streams.Generators)."""
        return self.gens.get(make)


def area_batches(rows, shuffle, max_cells=None, idx=None):
    """Batches of row indices (idx: the indices to batch, e.g. a PERIOD_BALANCE draw; default every row once)."""
    max_cells = max_cells or MAX_CELLS
    idx = list(range(len(rows))) if idx is None else list(idx)
    if shuffle:
        random.shuffle(idx)
    # sort within chunks of 256 by area so batches hold similar sizes
    out = []
    for c in range(0, len(idx), 256):
        chunk = sorted(idx[c:c + 256], key=lambda i: rows[i]["h"] * rows[i]["w"])
        cur, cells = [], 0
        for i in chunk:
            a = (rows[i]["h"] // 16) * (rows[i]["w"] // 4) * 1.6     # 1.6: worst-case scale jitter
            if cur and cells + a > max_cells:
                out.append(cur); cur, cells = [], 0
            cur.append(i); cells += a
        if cur:
            out.append(cur)
    if shuffle:
        random.shuffle(out)
    return out


BUCKET_RATIO = 1.25     # BATCH_SHAPE=bucket: a bucket spans heights (and widths) within this ratio, on the cell grid
JITTER_AREA = 1.6       # area_batches' allowance for the scale jitter (a face can grow up to 1.25 x 1.375 = 1.72x)


def _grid(r) -> tuple[int, int]:
    """A stored face's cell grid as facectc.batch pads it: (h // 16, w // 4)."""
    return max(1, r["h"] // 16), max(1, r["w"] // 4)


def shape_batches(rows, shuffle, max_cells=None, idx=None):
    """BATCH_SHAPE=bucket (IDEAS I-268): batches of faces of similar height AND width, capped on their PADDED cells.
    area_batches caps the summed face areas (x 1.6), but the trunk and both BiLSTMs run on the padded batch (faces x
    max H/16 x max W/4), so a tall narrow face and a wide short one in one batch pad every face to both (FINDINGS §86
    item 108: 14,359 cells padded to 114,480). Here (idx as in area_batches: the rows to batch, each exactly once):
      1. the order is shuffled; each face goes to the bucket of its (log h/16, log w/4) on a grid of BUCKET_RATIO
         steps, in that shuffled order (a bucket's members are shuffled). With shuffle the grid is shifted by a fresh
         random fraction of a step in each dimension, so faces near a boundary change bucket from epoch to epoch and
         which faces share a batch keeps changing (on the OB / MB replays, the share of co-batched pairs batched
         together again the next epoch: .19 -> .12 / .76 -> .49 with the shift; area_batches .02 / .28);
      2. each bucket is packed greedily: a face joins the open batch while (faces + 1) x max H x max W x 1.6 stays
         within max_cells (the padded grid with the new face, with area_batches' jitter allowance); a face that fits
         no batch alone gets its own, as in area_batches;
      3. every bucket's last, unfilled batch is pooled; the pool is ordered by bucket, height bands in turn and the
         width order reversed in every other band (a snake: neighbours stay close in both dimensions; ties keep the
         shuffled order) and packed the same way (no small batch per bucket, so the step count stays near
         area_batches');
      4. the batch order is shuffled.
    max_cells thus caps the padded cells, which bound the real ones: a batch never holds more real cells than
    area_batches allows. It consumes python's random differently from area_batches (a set option changes the run).
    BUCKET_RATIO 1.25 was chosen on the CPU replays (padding and steps only): finer grids give slightly fewer steps
    but repeat more batch pairs across epochs; coarser ones pad more. The step count varies more between epochs than
    area_batches' (OB replay: 3,720-3,762 against 3,519-3,523), so a run can pass the LR schedule's epochs x nb + 50
    steps; the steps past it run at the final learning rate (the sched.last_epoch guard)."""
    import math
    max_cells = max_cells or MAX_CELLS
    idx = list(range(len(rows))) if idx is None else list(idx)
    if shuffle:
        random.shuffle(idx)
    lr = math.log(BUCKET_RATIO)
    oh, ow = (random.random(), random.random()) if shuffle else (0.0, 0.0)
    grid = {i: _grid(rows[i]) for i in set(idx)}
    key = {i: (int(math.log(h) / lr + oh), int(math.log(w) / lr + ow)) for i, (h, w) in grid.items()}

    def pack(seq):
        """(closed batches, the last open batch) of seq packed under the padded cap."""
        done, cur, H, W = [], [], 0, 0
        for i in seq:
            h, w = grid[i]
            nh, nw = max(H, h), max(W, w)
            if cur and (len(cur) + 1) * nh * nw * JITTER_AREA > max_cells:
                done.append(cur); cur, nh, nw = [], h, w
            cur.append(i); H, W = nh, nw
        return done, cur

    buckets: dict[tuple[int, int], list[int]] = {}
    for i in idx:
        buckets.setdefault(key[i], []).append(i)
    out, pool = [], []
    for k in sorted(buckets):
        done, cur = pack(buckets[k])
        out += done; pool += cur
    pool.sort(key=lambda i: (key[i][0], key[i][1] if key[i][0] % 2 == 0 else -key[i][1]))   # stable: the snake
    done, cur = pack(pool)
    out += done + ([cur] if cur else [])
    if shuffle:
        random.shuffle(out)
    return out


def train_batches(rows, idx=None):
    """One epoch's training batches: area_batches, or shape_batches with BATCH_SHAPE=bucket (I-268). The val pass,
    the collapse guard and every reader keep area_batches at VAL_CELLS (the val SER must not change with this)."""
    if BATCH_SHAPE == "bucket":
        return shape_batches(rows, True, idx=idx)
    return area_batches(rows, True, idx=idx)


class EpochBatches:
    """A fresh training-batch shuffle on every pass, so one persistent loader serves all epochs."""
    def __init__(self, rows, plan=None):
        self.rows, self.plan = rows, plan                 # plan: PERIOD_BALANCE draws per period (I-079), or None

    def __iter__(self):
        if self.plan is None:
            return iter(train_batches(self.rows))
        return iter(train_batches(self.rows, idx=balanced_draw(self.rows, self.plan)))


def save_atomic(obj, path: Path) -> None:
    """torch.save to a temporary file, then rename: a kill mid-write (memory-pressure reaps) must never leave a
    truncated checkpoint that breaks the resume (caught by tests/recog/test_train_face_resume.py)."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def collate(b):
    x, sizes = F.batch([g for g, _ in b])
    return x, sizes, [torch.tensor(t) for _, t in b]


VAL_SPLIT_INFO: dict[str, Any] = {}     # meta.json "val_split_from" when VAL_SPLIT_FROM is set (IDEAS I-276)


def val_split_from(rows: list[dict[str, Any]], model_dir, period: str | None = None) -> set[str]:
    """VAL_SPLIT_FROM=<model dir> (IDEAS I-276): hold out exactly that model's val split (its meta.json val_pids) where
    its tablets are in the data, instead of a seeded 5% of DATA_DIR. A continuation from that model on rebuilt data
    (whose seeded split would shuffle differently: one tablet more or less reorders it all) then trains on no tablet the
    init held out and holds out none it trained on, the same split as a continuation on the old data. Split tablets
    no longer in the data are counted (meta.json "val_split_from"). It stops (rule 4) when the model has no val_pids,
    when no split tablet is in the data, or when the data holds a frozen val set (OB val, Ur III val keep their own
    split, val_split). PERIOD (VAL_SPLIT_FROM under PERIODS): ROWS are that period's, and the record goes to
    VAL_SPLIT_INFO["periods"][PERIOD]; ref - have then also counts the model's val tablets of other periods."""
    tag = f"VAL_SPLIT_FROM {period}:{model_dir}" if period not in (None, "") else f"VAL_SPLIT_FROM={model_dir}"
    m = Path(model_dir) / "meta.json"
    if not m.exists():
        sys.exit(f"{tag}: no meta.json")
    ref = set(OD.ModelMeta.read(m).as_dict().get("val_pids") or [])
    if not ref:
        sys.exit(f"{tag}: its meta.json holds no val_pids")
    have: set[str] = {r["pid"] for r in rows}
    for f in FROZEN_VAL:
        if set(BF.benchmark_path(f, ROOT, must_exist=False).read_text(encoding="utf-8").split()) & have:
            sys.exit(f"{tag}: the data holds tablets of the frozen val set {f}, whose split is fixed (val_split)")
    vp = ref & have
    if not vp:
        sys.exit(f"{tag}: none of its {len(ref)} val tablets is in the data")
    info = {"model": str(model_dir), "ref_tablets": len(ref), "in_data": len(vp), "missing": sorted(ref - have)}
    if period not in (None, ""):
        VAL_SPLIT_INFO.setdefault("periods", {})[period] = info
    else:
        VAL_SPLIT_INFO.update(info)
    print(f"{tag}: {len(vp)} of its {len(ref)} val tablets held out ({len(ref - have)} not in the data)", flush=True)
    return vp


def val_split(rows: list[dict[str, Any]], data_dir) -> set[str]:
    """Tablet-held-out val pids: a seeded 5% of DATA_DIR's tablets (rows with dir 0), so extra dirs (e.g. column
    samples, FINDINGS §62) leave it unchanged. OB val is frozen (benchmark/ob_val_v0.txt, §86): it was this split of
    data/faces_ob, and a rebuilt OB face set shuffles differently (faces_ob1s: only 42 of 230 would stay in val, 188 OB
    val tablets would train). Ur III val (benchmark/ur3_val_v0.txt, 1,047 tablets: the split of ur3-face-00..02, used to
    tune the DETR scale, column split, LM weights and calibration) is frozen the same way (faces_ur3_1: 860 would
    train). Whenever the data holds any tablet of a frozen val set, the split is exactly that set, and every one of its
    tablets must be in DATA_DIR. One that is in no dir stops unless it is a training exclusion (it is then only not
    scored); one in a later dir only stops (it would train: IDEAS I-447)."""
    pids = sorted({r["pid"] for r in rows if r["dir"] == 0}); random.Random(0).shuffle(pids)
    vp = set(pids[: max(20, len(pids) // 20)])
    have = {r["pid"] for r in rows}
    hits = [(f, s) for f, s in ((f, set(BF.benchmark_path(f, ROOT, must_exist=False).read_text(encoding="utf-8").split())) for f in FROZEN_VAL)
            if s & have]
    if len(hits) > 1:
        sys.exit(f"the data holds tablets of several frozen val sets ({', '.join(f for f, _ in hits)}): train one period")
    for f, frozen in hits:      # I-447: a frozen val tablet of a later dir would train: stop (frozenval.split_later)
        from cuneiform import evalsets as E
        FV.split_later(f, frozen, have, set(pids), data_dir)
        FV.split_missing(f, frozen, have, data_dir, E.training_exclusions)
        vp = frozen & set(pids)
    return vp


FROZEN_VAL = ("ob_val_v0.txt", "ur3_val_v0.txt")     # benchmark/: val sets that decisions were made on (§86)


def training_subset(tr: list[dict[str, Any]], env, prod: bool) -> tuple[list[dict[str, Any]], int]:
    """The training rows after EXCLUDE_FACES ("pid face" per line, the face audit, IDEAS I-091: dropped from TRAINING
    only, after the val split, so the split is unchanged) and TRAIN_FRAC (a seeded subset of the training tablets, for
    learning curves; the split unchanged), and how many frozen val tablets they hold: the final check (IDEAS I-447,
    frozenval.training_check) stops a held-out run on any; PRODUCTION trains on them. batch_memory replays it."""
    xf = FF.get("EXCLUDE_FACES", env)
    if xf:
        drop = {tuple(ln.split()[:2]) for ln in BF.resolve_argument(xf).read_text(encoding="utf-8").split("\n") if ln.strip()}
        n0 = len(tr); tr = [r for r in tr if (r["pid"], r.get("face", "")) not in drop]
        print(f"EXCLUDE_FACES {xf}: {n0 - len(tr)} training faces dropped", flush=True)
    frac = FF.get("TRAIN_FRAC", env)
    if frac < 1:
        tp = sorted({r["pid"] for r in tr}); random.Random(1).shuffle(tp)
        keep = set(tp[: max(1, round(len(tp) * frac))]); tr = [r for r in tr if r["pid"] in keep]
        print(f"TRAIN_FRAC {frac}: {len(keep)} of {len(tp)} train tablets", flush=True)
    return tr, FV.training_check(tr, FROZEN_VAL, ROOT, prod)


def parse_val_from(v: str | None) -> float | None:
    """VAL_FROM: None (unset: choose on the val split) or the training-tablet fraction of train:<frac>."""
    if v is None:
        return None
    if not v.startswith("train:"):
        sys.exit(f"VAL_FROM={v!r}: expected train:<frac>, e.g. train:0.05")
    try:
        frac = float(v[len("train:"):])
    except ValueError:
        sys.exit(f"VAL_FROM={v!r}: <frac> is not a number")
    if not 0 < frac <= 0.25:
        sys.exit(f"VAL_FROM={v!r}: <frac> must be in (0, 0.25]")
    return frac


def train_holdout(train_pids: Iterable[str], frac: float, excluded: set[str], min_n: int = 20) -> set[str]:
    """A seeded (Random(2), independent of TRAIN_SEED), tablet-level selection set: round(frac * n) of the training
    tablets that are not in `excluded` (frozen sets, training_exclusions()); the same pids and exclusions give the same set (training_exclusions grew on 2026-11-26,
    §86 item 48, so a legacy face set gives a different set than before). Stops
    when fewer than min_n tablets would be in it."""
    cand = sorted(set(train_pids) - excluded); random.Random(2).shuffle(cand)
    n = round(len(cand) * frac)
    if n < min_n:
        sys.exit(f"VAL_FROM=train:{frac}: {n} selection tablets (of {len(cand)} candidates), fewer than {min_n}")
    sel = set(cand[:n])
    assert not sel & excluded
    return sel


def frozen_ids() -> set[str]:
    """Every tablet a selection set must not hold: training_exclusions() and every frozen evaluation list (val and
    test, benchmark/README.md). A missing list stops the run (evalsets.require_frozen)."""
    from cuneiform import evalsets as E
    return E.training_exclusions() | {p for _c, _r, ids, _s in E.frozen_sets() for p in ids}


def frozen_test_problem(rows: list[dict[str, Any]], allow: bool = False) -> tuple[str | None, int]:
    """(why training must stop, or None; how many tablets of the carved-out Ur III test2, or of its near-twins
    (benchmark/ur3_test2_twins_v0.txt), the data holds). Ur III test2
    (benchmark/ur3_test2_v0.json, evalsets.ur3_test2_pids) was taken from the training pool on 2026-11-25: face sets
    built before then hold it, and a model trained on one of them must never be read on it. PRE_TEST2=1 (`allow`)
    reproduces a pre-freeze model on such a set; meta.json then records the count, so the model is known to be
    invalid on test2."""
    from cuneiform.evalsets import ur3_test2_pids, ur3_test2_twins
    hit = {r["pid"] for r in rows} & (ur3_test2_pids() | ur3_test2_twins())
    if hit and not allow:
        return (f"the data holds {len(hit)} tablets of Ur III test2 or its near-twins (benchmark/ur3_test2_v0.json, "
                f"ur3_test2_twins_v0.txt; e.g. {sorted(hit)[:3]}):"
                " rebuild the face set (build_face_dataset now leaves them out), or set PRE_TEST2=1 to reproduce a model "
                "built before 2026-11-25, which must then never be read on test2"), len(hit)
    return None, len(hit)


CARVED_OUT = {   # single-use sets carved out of the training pool on 2026-11-25 (§86 item 32), with their near-twins
    "ob-letters-test": ("ob_letters_test_pids", "ob_letters_test_twins"),
    "mb-kassite-val": ("mb_kassite_val_pids", "mb_kassite_val_twins"),
}


def carved_out_problem(rows: list[dict[str, Any]], allow: bool = False, dirs: list[Path] | None = None,
                       known: frozenset[str] = frozenset()) -> tuple[str | None, dict[str, Any]]:
    """(why training must stop, or None; {set: tablets of it or its near-twins in the data}) for the OB letters test
    and the Kassite MB val (IDEAS I-114), as frozen_test_problem does for Ur III test2. Face sets built before
    2026-11-25 hold them (faces_ob1sb 118 OB letters, faces_ebl 42 Kassite). PRE_CARVE=1 (`allow`) reproduces a model
    on such a set; meta.json then records the counts, and the model is invalid on those sets.
    Then the sealed sets (IDEAS I-460; cuneiform.sealedguard.check): a row that is a sealed tablet or relative by
    id, the same object by museum key, or carries a sealed gold's text stops the run; PRE_SEAL=1 reproduces a model
    built before the carve (its counts under "sealed" here, in meta.json's carved_out_in_training; such a model never
    reads a sealed set). Then the frozen sets' same-object guard (IDEAS I-474; sealedguard.relatives_hits): a row that
    is an evaluation tablet's other record stops the run (rebuild, EXCLUDE_PIDS), but for KNOWN (SAME_OBJECT_KNOWN:
    the records W's lineage trained on before the guard, in that lineage only; "same_object_known" in meta.json), as
    does a row of a set of DIRS built under the guard that the guard never measured."""
    from cuneiform import evalsets as E
    pids = {r["pid"] for r in rows}
    lists = {name: getattr(E, a)() | getattr(E, b)() for name, (a, b) in CARVED_OUT.items()}
    hits = {name: n for name, ids in lists.items() if (n := len(pids & ids))} | SG.check(rows) | (
        SG.relatives_hits(rows, dirs, known))      # every row (I-474): PRE_CARVE lets no same-object record train
    if set(hits) - {"sealed", "same_object_known"} and not allow:
        return (f"the data holds carved-out evaluation tablets or their near-twins ({hits}; benchmark/README.md):"
                " rebuild the face set (build_face_dataset leaves them out), or set PRE_CARVE=1 to reproduce a model"
                " built before 2026-11-25, which must then never be read on those sets"), hits
    return None, hits


def near_copy_problem(rows: list[dict[str, Any]], dirs: list[Path]) -> tuple[str | None, dict[str, Any]]:
    """(why training must stop, or None; {face set: tablets in the data that nearly copy an evaluation text}).
    evalsets.eval_near_copies() (benchmark/lm_near_copies_v1.json, §86 items 47-48) has been in training_exclusions()
    since 2026-11-26, so face sets built since hold none; the sets built before (evalsets.LEGACY_FACE_SETS) hold some
    and stay usable, so existing models can be reproduced, with the counts recorded in meta.json. A near-copy in any
    other set stops the run. Matched by id; eBL fragments carrying a copy's CDLI number are left out at build time
    (evalsets.ebl_exclusions)."""
    from cuneiform import evalsets as E
    near = E.eval_near_copies()
    hits: dict[str, set[str]] = {}
    for r in rows:
        if r["pid"] in near:
            hits.setdefault(dirs[r["dir"]].name, set()).add(r["pid"])
    counts = {k: len(v) for k, v in sorted(hits.items())}
    bad = {k: v for k, v in hits.items() if k not in E.LEGACY_FACE_SETS}
    if bad:
        return (f"the data holds tablets that nearly copy an evaluation text ({ {k: len(v) for k, v in bad.items()} }; "
                f"e.g. {sorted(set().union(*bad.values()))[:3]}; benchmark/lm_near_copies_v1.json): rebuild the face "
                "set (build_face_dataset leaves them out through training_exclusions), or, for a set built before "
                "2026-11-26, add it to evalsets.LEGACY_FACE_SETS with its counts (FINDINGS §86 item 48)"), counts
    return None, counts


def model_lineage_record(dirs: list[Path], cinit: Path | None, finit: Path | None, enc_init: str | None,
                         exclude_pids: str | None, production: dict[str, Any] | None = None) -> dict[str, Any]:
    """meta.json "lineage" (IDEAS I-208): the data dirs with their fingerprints (rows, tablets, SHA-1 of the sorted
    tablet ids), the init models actually loaded (crnn_init only when its trunk was loaded, i.e. without a
    face_init), the encoder trunk's weight file, EXCLUDE_PIDS, and "ancestors": each init's own lineage, copied from
    its meta.json (else data/models/lineage_backfill.json), so the record is transitive.
    face_infer.py refuses a read of a single-use set this lineage trained on (evalsets.lineage_problem)."""
    from cuneiform import evalsets as E
    return E.record_lineage(dirs, cinit, finit, enc_init, exclude_pids, production)   # no name: the dir names it


def production_setup(out: Path, ref: str, pids, env) -> dict[str, Any]:
    """PRODUCTION=<ref> (IDEAS I-212): the meta.json "production" record, or stop: OUT_DIR not named as a production
    reader, the reference model missing, KEEP not last, VAL_FROM set, or the data holding a tablet a production
    reader must not train on (evalsets.production_training_problem)."""
    from cuneiform import evalsets as E
    if not E.PRODUCTION_NAME.search(out.name):
        sys.exit(f"PRODUCTION: {out.name} must be named as a production reader (\"-prod\" as a word, e.g. ob-face-prod-01)")
    if not (E.data_dir() / "models" / ref / "meta.json").exists():
        sys.exit(f"PRODUCTION={ref!r}: no data/models/{ref}/meta.json (the held-out model whose scores are quoted)")
    if env.get("KEEP") != "last" or env.get("VAL_FROM"):
        sys.exit("PRODUCTION: set KEEP=last and leave VAL_FROM unset (nothing is held out to choose a checkpoint on)")
    why, rec = E.production_training_problem(pids)
    if why not in (None, ""):
        sys.exit(why)
    return {"accuracy_from": ref, **rec,
            "note": f"production reader (IDEAS I-212): trained on all gold but the unread single-use sets; never scored "
                    f"on a frozen set. Quote the held-out scores of {ref}, the same recipe without the val sets."}


# every environment variable this script reads that changes what is trained (meta.json "recipe"; TRAIN_WORKERS only
# changes speed)
RECIPE_ENV = ("TRAIN_SEED", "LR_SCALE", "KEEP", "KEEP_EPOCHS", "VAL_FROM", "MAX_CELLS", "TRAIN_FRAC", "EXCLUDE_PIDS",
              "EXCLUDE_FACES", "CR_CTC", "CTC_PRIOR", "DCTC", "SCALE_BLANK", "CHANNELS_LAST", "ENCODER", "ENCODER_INIT",
              "FACE_ARCH", "PRE_TEST2", "PRE_CARVE", "PRODUCTION", "PERIODS", "PERIOD_BALANCE", "PERIOD_REPLAY", "BLANK_INIT",
              "FUSED_ADAMW", "CUDNN_BENCHMARK", "VAL_SPLIT_FROM", "BATCH_SHAPE", "MASKING", "AUGMENT", "INPUT",
              "LINE_CUT", "CTC_SHORTCUT", "WILDCARD_CTC", "FACE_INIT_WIDEN", "ENCODER_SIZE", "FACE_BANDS", "TRAIN_STRICT",
              "MOMENTUM_PL", "INTERMEDIATE_CTC")   # PIN_MEMORY and ONE_SYNC change no number (meta.json
#                                                     "speed"). Removed options stay listed (CR_CTC, FACE_ARCH, ...): set at
#                                                     the value the old code read as off (removed.py), they are recorded


def say_guards(n_test2: int, carved: dict[str, Any], n_copies: dict[str, Any]) -> None:
    """The log lines of the guards' exceptions this run trains under (each recorded in meta.json too)."""
    if n_test2:
        print(f"PRE_TEST2=1: training on {n_test2} Ur III test2 tablets (recorded in meta.json)", flush=True)
    if set(carved) - {"same_object_known"}:
        print(f"PRE_CARVE=1: training on carved-out tablets {carved} (recorded in meta.json)", flush=True)
    if n_copies:
        print(f"legacy face sets: training on {n_copies} tablets that nearly copy an evaluation text "
              "(evalsets.LEGACY_FACE_SETS; recorded in meta.json)", flush=True)


def git_commit() -> str:
    """The checkout's short HEAD commit (codestate.commit: CommitUnknown, with git's reason, when there is none)."""
    return CS.commit(Path(__file__).parent)


def recipe_record(start_commit: str) -> dict[str, Any]:
    """meta.json "recipe" (IDEAS I-217): the command line, the recipe environment variables that were set, and the
    code commit, so scripts/docs/reg.py diff can compare two models' recipes exactly. "commit" is the commit when
    this training process STARTED (main() reads it first; the code that ran: a commit made during a long run used to be
    recorded instead, since this ran at the end); "commit_end" is added only when HEAD moved during the run, or says
    why HEAD could not be read then (I-446: the trained model is kept; main() stops before training without one)."""
    rec = {"script": "train_face.py", "argv": sys.argv[1:], "env": {k: ENV[k] for k in RECIPE_ENV if k in ENV},
           "commit": start_commit}
    try:
        end = git_commit()
    except CS.CommitUnknown as e:
        end = f"unknown: {e}"
    if end != start_commit:
        rec["commit_end"] = end
    return rec


def failed_run(out: Path) -> str | None:
    """Why OUT_DIR holds a failed run (meta.json "failed", I-243), or None."""
    m = out / "meta.json"
    if not m.exists():
        return None
    f = OD.ModelMeta.read(m).as_dict().get("failed")
    return None if not f else f"{f.get('reason')}: {f.get('message')}"


def fail_collapsed(out: Path, net, why: str, guard_st: dict[str, Any], meta: dict[str, Any]):
    """I-243: the epoch-1 collapse guard fired. Keep the weights as face_failed.pt (never face.pt, so nothing reads
    them as a model), drop face.pt / state.pt, write meta.json with "failed", and stop with exit status 1."""
    msg = (f"COLLAPSE GUARD: after epoch 1 the argmax over {guard_st['frames']} {guard_st['faces']} frames has {why}"
           f" (blank {guard_st['blank']:.3f}, <nl> {guard_st['nl']:.3f}): blank is not the model's filler class "
           "(healthy runs: blank >= .98 of frames at epoch 1; the <nl>-filler collapse of FINDINGS §86 item 87: blank "
           ".06, <nl> .94), so the run has FAILED. Not restarted: train again into a fresh OUT_DIR (another "
           "TRAIN_SEED, or BLANK_INIT=prior), or set COLLAPSE_GUARD=0 to train through it.")
    faulthandler.cancel_dump_traceback_later()
    save_atomic(net.state_dict(), out / "face_failed.pt")
    for f in ("face.pt", "state.pt"):
        (out / f).unlink(missing_ok=True)
    OD.ModelMeta.write(out / "meta.json", {"failed": {"reason": "collapse_guard", "message": msg}, "collapse_guard":
                                           guard_st, **{k: v for k, v in meta.items() if k != "code_state"}},
                       code_state=meta["code_state"])     # the state read when training began (I-393)
    print(msg, flush=True)
    sys.exit(1)


def required_recipe_problem(env) -> str | None:
    """Why the run may not start for lack of a required recipe setting, or None (I-261 audit row 9, 2026-11-28): KEEP
    (best | last; the old default best chose the epoch on the val split, item 43 moved new recipes to last) and
    TRAIN_SEED (an integer; unset once meant an unseeded run, §86 rule 2: every run is seeded) have no default."""
    keep, seed = env.get("KEEP"), env.get("TRAIN_SEED")
    if keep is None:
        return "KEEP is not set: give KEEP=last (new recipes, §86 item 43) or KEEP=best (choose the epoch on val)"
    if keep not in ("best", "last"):
        return f"KEEP={keep!r}: expected best or last"
    if seed is None:
        return "TRAIN_SEED is not set: give an integer seed (arm and control share it; §86 rule 2)"
    try:
        int(seed)
    except ValueError:
        return f"TRAIN_SEED={seed!r}: expected an integer"
    return None


def main():
    # I-217: the code that trains, read before anything else; I-393: and whether it was committed (meta.json)
    start_commit, start_code = git_commit(), CS.state()
    why = required_recipe_problem(ENV)              # I-261: TRAIN_SEED and KEEP have no default
    if why not in (None, ""):
        sys.exit(why)
    seed = FF.get("TRAIN_SEED")                        # I-093: matched seeds across arm and control
    import numpy as np
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    dirs = [Path(d) for d in sys.argv[1].split(",")]
    out = Path(sys.argv[2]); epochs = int(sys.argv[3])
    cinit = Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    finit = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    periods = parse_periods(FF.get("PERIODS"), len(dirs))             # I-079; None = off
    balance = parse_period_balance(FF.get("PERIOD_BALANCE"), periods)  # I-079; None = off
    replay = parse_period_replay(FF.get("PERIOD_REPLAY"), periods, balance)   # I-079 arm b'; None = off
    out.mkdir(parents=True, exist_ok=True)
    failed = failed_run(out)
    if failed not in (None, ""):
        sys.exit(f"{out} holds a failed run ({failed}): train into a fresh OUT_DIR (or remove it first)")
    rows = []
    for d in dirs:                                    # I-041(c)'s chroma sets: their INPUT was removed (I-632)
        got = (ODF.FaceSetDrops.read(d / "drops.json").as_dict().get("input", "grey")
               if (d / "drops.json").exists() else "grey")
        if got != "grey":
            sys.exit(f"{d} holds {got} samples: INPUT was removed (I-632; notebook/REMOVED.md names the last commit "
                     "that trains on them)")
    for di, d in enumerate(dirs):
        for l in ODR.file_lines(d / "index.jsonl"):   # utf-8: cp1252 garbled raw "×" (faces_ob1sbu, faces_ebl4_mb; §86 item 75)
            r = json.loads(l); r["path"] = str(d / "faces" / r["file"]); r["dir"] = di; rows.append(r)
    rows, row_filter = FL.run_filter(rows, [d.name for d in dirs], periods, FF.get("FACE_BANDS"))   # I-475: logged
    # I-421's pseudo rows; I-541: a set whose targets lag the scorer's gold parse (facetarget.dirs_parse_problem)
    why = pseudo_rows_problem(rows) or FT.dirs_parse_problem(dirs, rows, FF.get(FT.PARSE_HELD_ENV))
    if why not in (None, ""):
        sys.exit(why)
    excl_f = FF.get("EXCLUDE_PIDS")             # e.g. an external benchmark's texts
    if excl_f:
        from cuneiform.paths import repo_files as BF     # a benchmark list by its stable path (IDEAS I-287)
        excl = set(BF.resolve_argument(excl_f).read_text(encoding="utf-8").split())
        print(f"excluded {len(excl)} pids via {excl_f}: {sum(r['pid'] in excl for r in rows)} rows left out",
              flush=True)                             # I-475: the rows, counted
        rows = [r for r in rows if r["pid"] not in excl]
    prod = production_setup(out, FF.get("PRODUCTION"), {r["pid"] for r in rows}, ENV) if FF.get("PRODUCTION") else None
    if prod is not None:      # the production guard replaces the three below (it allows the vals and the read tests, I-212)
        n_test2, carved, n_copies = 0, {}, {}
        print(f"PRODUCTION: trains on {prod['trained_on_sets']}; left out {prod['held_out_sets']}; scores quoted from "
              f"{prod['accuracy_from']}", flush=True)
    else:
        why, n_test2 = frozen_test_problem(rows, bool(FF.get("PRE_TEST2")))
        if why not in (None, ""):
            sys.exit(why)
        why, carved = carved_out_problem(rows, bool(FF.get("PRE_CARVE")), dirs,
                                         SG.known_same_object(FF.get("SAME_OBJECT_KNOWN"), out, [cinit, finit]))
        if why not in (None, ""):
            sys.exit(why)
        why, n_copies = near_copy_problem(rows, dirs)
        if why not in (None, ""):
            sys.exit(why)
    say_guards(n_test2, carved, n_copies)

    keep_mode = FF.get("KEEP")                           # checked by required_recipe_problem (best | last)
    sel_frac = parse_val_from(FF.get("VAL_FROM"))
    keep_k = EF.parse_keep_epochs(FF.get("KEEP_EPOCHS"), epochs)
    keep_from = 1                                     # the first epoch whose weights are kept (I-374: a later resume)
    lim = RL.Limits(FF.get("STOP_AFTER"), FF.get("PROFILE_STEPS"), epochs, out, {"batch_shape": BATCH_SHAPE,
                                                                       "max_cells": MAX_CELLS})   # I-207, I-451
    if periods is not None:                                       # I-079: each row's period (rows keep it into the loader)
        for r in rows:
            r["period"] = periods[r["dir"]]
    vp = split_for(rows, dirs, periods, ENV, bool(prod))   # VAL_SPLIT_FROM per period under PERIODS (I-337)
    tr = [r for r in rows if r["pid"] not in vp]; va = [r for r in rows if r["pid"] in vp]
    sp, n_excl_train = set(), 0
    if sel_frac is not None:                 # choose the epoch on held-out TRAINING tablets; the val split is not read
        excluded = frozen_ids()
        tpids = {r["pid"] for r in tr}
        n_excl_train = len(tpids & excluded)
        if n_excl_train:
            print(f"VAL_FROM: {n_excl_train} training tablets are in a frozen set or training_exclusions(): left out of "
                  "the selection set (they still train; recorded in meta.json)", flush=True)
        sp = train_holdout(tpids, sel_frac, excluded)
        va = [r for r in tr if r["pid"] in sp]; tr = [r for r in tr if r["pid"] not in sp]
        print(f"VAL_FROM=train:{sel_frac}: selection set of {len(sp)} training tablets ({len(va)} faces); "
              f"the {len(vp)} val tablets stay held out and are not read", flush=True)
    tr, n_fv = training_subset(tr, ENV, bool(prod))   # EXCLUDE_FACES, TRAIN_FRAC; I-447: no frozen val tablet trains
    vocab = F.train_vocab(tr, VOC.Vocab.load(init / "vocab.json") if (init := finit or cinit) else None)
    vocab.save(out / "vocab.json")
    size_kw = CX.size_kwargs(FF.get("ENCODER_SIZE"), enc := FF.get("ENCODER"), finit)   # I-403: {} for t, as before
    if finit and F.model_arch(finit):                 # I-085's capacity (FACE_ARCH) removed with its card (I-419)
        sys.exit(f"face_init_dir {finit} has architecture {F.model_arch(finit)}, not FaceCTC's default: FACE_ARCH was "
                 "removed (notebook/REMOVED.md); continue it at the commit its row names")
    net = F.FaceCTC(len(vocab), encoder=enc, **size_kw).to(DEV)
    ODF.ModelArch.write(out / "arch.json", {"encoder": enc, **size_kw})   # always: no stale file in a reused dir
    if finit:
        sd = torch.load(finit / "face.pt", map_location=DEV)
        for k in ("fc.weight", "fc.bias"):
            new = net.state_dict()[k].clone(); new[: sd[k].shape[0]] = sd[k]; sd[k] = new
        if F.model_encoder(finit) != enc:             # new trunk: continue the heads only
            sd = {k: v for k, v in sd.items() if not k.startswith("cnn.")}
            print(f"encoder {enc}: heads from {finit}, trunk not loaded from it", flush=True)
        res = net.load_state_dict(sd, strict=F.model_encoder(finit) == enc)
        if F.model_encoder(finit) != enc:              # only the trunk may be left unloaded
            bad = [k for k in res.missing_keys + res.unexpected_keys if not k.startswith("cnn.")]
            if bad:
                sys.exit(f"head keys do not match {finit}: {bad[:5]}")
    enc_init = None                                   # recorded in meta.json "lineage"
    if enc != "cnn" and not (finit and F.model_encoder(finit) == enc):    # a fresh R50 / ConvNeXt trunk
        enc_init = encoder_init_path(enc, FF.get("ENCODER_INIT"), size_kw.get("encoder_size", "t"))
        if isinstance(cnn := net.cnn, CX.CnxTrunk) and enc_init != "none":   # enc cnxt: FaceCTC builds it for cnxt only
            from cuneiform.paths import repo_files as AR
            pinned = CX.pinned_sha(enc_init, cnn.size)   # the size's own file is checked by its SHA-256
            left = CX.load_pretrained(cnn, AR.checkout_path(ROOT, enc_init), pinned)
            print(f"encoder {enc}: trunk from {enc_init}{' (SHA-256 checked)' if pinned not in (None, "") else ''}; left at init: "
                  f"{left}", flush=True)
        elif enc_init != "none" and isinstance(cnn, R50Trunk):   # r50 / r50d2
            ck = torch.load(enc_init, map_location="cpu", weights_only=False)
            left = load_detr(cnn, ck.get("state_dict", ck))
            print(f"encoder {enc}: trunk from {enc_init}; left at init: {left}", flush=True)
    if cinit and enc != "cnn":
        sys.exit("a line-CRNN init (crnn_init_dir) only fits ENCODER=cnn")
    elif cinit and not finit:
        sd = torch.load(cinit / "crnn.pt", map_location=DEV)
        net.cnn.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("cnn.")})
    blank_rule = F.resolve_blank_init(BLANK_INIT, finit is not None)   # I-243: "prior" | "none", always recorded
    blank_st, prior = IC.initialize(net, tr, blank_rule, BLANK_INIT)
    probe = IC.Probe(FF.get("INTERMEDIATE_CTC"), net, None if finit or cinit or MASK or AUG else prior, WORKERS)
    lim.extra.update(probe.record())                  # profile.json shares the live list of projection gradients
    net = F.channels_last(net) if CL else net        # after every weight load (load_state_dict keeps the layout)
    lineage = model_lineage_record(dirs, cinit if not finit else None, finit, enc_init, excl_f,
                                   {"accuracy_from": prod["accuracy_from"]} if prod is not None else None)
    print(f"faces train {len(tr)} {'selection' if sp else 'val'} {len(va)} (tablets {len(sp or vp)}) vocab {len(vocab)}"
          + ("; channels_last" if CL else "")
          + (f"; batch shape {BATCH_SHAPE}" if BATCH_SHAPE else "")
          + (f"; masking {MASK_SPEC}" if MASK is not None else "")
          + (f"; augment {AUG_SPEC}" if AUG is not None else "")
          + (f"; speed {', '.join(SPEED_ON)}" if SPEED_ON else "")
          + FL.unk_note(unk_st := FL.unk_record(tr, va, vocab.stoi), "selection" if sp else "val"), flush=True)
    periods_st: dict[str, dict[str, Any]] = {}                 # meta.json "periods" (I-079)
    plan = None
    if periods is not None:                                       # I-079: what each period trains and holds out
        periods_st = {p: {"dirs": [d.as_posix() for d, q in zip(dirs, periods) if q == p],
                          "train_faces": sum(r["period"] == p for r in tr),
                          "train_tablets": len({r["pid"] for r in tr if r["period"] == p}),
                          "val_faces": sum(r["period"] == p for r in va),
                          "val_tablets": len({r["pid"] for r in va if r["period"] == p})}
                      for p in dict.fromkeys(periods)}
        print("PERIODS: " + "; ".join(f"{p} train {s['train_faces']} faces ({s['train_tablets']} tablets), "
                                      f"{'selection' if sp else 'val'} {s['val_faces']} ({s['val_tablets']})"
                                      for p, s in periods_st.items()), flush=True)
    if balance:
        plan = epoch_plan({p: s["train_faces"] for p, s in periods_st.items()}, balance, replay)
        print(f"PERIOD_BALANCE e {balance[0]} cap {balance[1]:g}"
              + (f", PERIOD_REPLAY {replay[0]} share {replay[1]:g}" if replay else "") + ": faces drawn per epoch "
              + "; ".join(f"{p} {k} (x{k / max(1, periods_st[p]['train_faces']):.2f} its "
                          f"{periods_st[p]['train_faces']})" for p, k in plan.items()),
              flush=True)
    ds_tr, ds_va, cut_st = (DS(tr, vocab, True, MASK, AUG), DS(va, vocab, False),
                            LC.attach(tr, [d.name for d in dirs], CUT, finit))   # I-554: the cells on the rows
    vb = area_batches(va, False, VAL_CELLS)
    nb = len(train_batches(tr)) if plan is None else len(train_batches(tr, idx=balanced_draw(tr, plan)))
    groups, max_lr, enc_rec = trunk_groups(net, enc, bool(cinit or finit), LR_SCALE)
    heads = [p for n, p in net.named_parameters() if not n.startswith("cnn.")]
    groups.append({"params": heads + (list(probe.head.parameters()) if probe.head else []), "lr": 5e-4 * LR_SCALE})
    max_lr.append(5e-4 * LR_SCALE)
    if enc_rec is not None:
        enc_rec["init"] = enc_init if enc_init not in (None, "") else f"face_init {finit}"
        print(f"encoder {enc}: " + "; ".join(f"{g['name']} peak LR {g['lr']:g}" for g in enc_rec["groups"])
              + f"; heads {5e-4 * LR_SCALE:g}", flush=True)
    opt = make_opt(groups)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr, total_steps=epochs * nb + 50, pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    lname = "loss"

    per_ser: dict[str, float] = {}                    # PERIODS (I-079): the last evaluate()'s SER per period
    nl_i = vocab.itos.index(FA.NL)
    strict = TS.counts(STRICT, nl_i)                  # I-476: None when unset (each TS call below is then a no-op)
    fill = [0, 0, 0]                                  # I-243: the last evaluate()'s (blank, <nl>, frames) argmax counts

    def evaluate():
        net.eval(); E = N = 0
        fill[:] = [0, 0, 0]
        with torch.no_grad():                        # in-process: no worker spawn at the epoch boundary
            for bi in vb:
                x, sizes, tgt = collate([ds_va[i] for i in bi])
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    y, lens = net(to_dev(x), sizes)
                fill[:] = [u + v for u, v in zip(fill, F.argmax_counts(y, lens, nl_i))]
                for b in range(len(tgt)):
                    hyp = vc.face(va[bi[b]], F.decode_lines(y[b].float().cpu(), lens[b], vocab.itos), tgt[b].tolist())
                    ref = [vocab.itos[i] for i in tgt[b].tolist() if vocab.itos[i] != FA.NL]
                    d = vc.count(va[bi[b]], TS.val_distance(strict, Levenshtein.distance(ref, hyp), va[bi[b]], hyp),
                                 ref, hyp)                     # I-476: strict; the counts go to val_counts.json
                    E += d; N += len(ref)
        per_ser.clear(); per_ser.update(vc.period_ser())
        net.train()
        return E / max(1, N)

    def guard_sample() -> tuple[str, int, int, int]:
        """I-243: (which faces, blank, <nl>, frames) for the epoch-1 guard: the last evaluate()'s counts, or with no
        val split (PRODUCTION) a pass over 300 training faces drawn with Random(0) (no global random draw)."""
        if va:
            return ("selection" if sp else "val"), fill[0], fill[1], fill[2]
        gs = random.Random(0).sample(tr, min(300, len(tr)))
        ds_g, c = DS(gs, vocab, False), [0, 0, 0]
        net.eval()
        with torch.no_grad():
            for bi in area_batches(gs, False, VAL_CELLS):
                x, sizes, _ = collate([ds_g[i] for i in bi])
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    y, lens = net(to_dev(x), sizes)
                c = [u + v for u, v in zip(c, F.argmax_counts(y, lens, nl_i))]
        net.train()
        return f"{len(gs)} training faces", c[0], c[1], c[2]

    guard_st = None                                   # I-243: the epoch-1 argmax shares (state.pt keeps them)
    best, start, hist, vc_run = 9, 0, {}, None       # vc_run: the state's val_counts run id
    period_hist: dict[int, Any] = {}                            # PERIODS: epoch -> {period: SER}
    ep_s = {}                                         # epoch -> training seconds (this process; not kept on RESUME)
    if (out / "state.pt").exists():                  # resume after a crash or a reaped job, at an epoch boundary
        st = torch.load(out / "state.pt", weights_only=False, map_location=DEV)
        if gone := RM.removed_state(st):              # I-322's head, I-421's loss and teacher (I-632)
            sys.exit(f"{out}/state.pt was written with {', '.join(gone)} (removed); notebook/REMOVED.md names the "
                     "last commit that resumes it")
        probe.resume(st)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        random.setstate(st["rng"]); best, start, vc_run = st["best"], st["ep"], st.get(VC.STATE_KEY)
        if st.get("keep", "best") != keep_mode or st.get("sel_pids", []) != sorted(sp):
            sys.exit(f"{out}/state.pt was written with another KEEP or VAL_FROM: rerun with the same settings")
        gone = [k for k in ("ctc_prior", "dctc", "scale_blank", "speed") if st.get(k)]   # I-259: options removed
        if gone:
            sys.exit(f"{out}/state.pt was written with options removed by IDEAS I-259 ({', '.join(gone)}: CTC_PRIOR, "
                     f"DCTC, SCALE_BLANK, FUSED_ADAMW / CUDNN_BENCHMARK); notebook/REMOVED.md names the last commit "
                     "that resumes it")
        if st.get("channels_last", False) != CL:
            sys.exit(f"{out}/state.pt was written with another channels_last (a legacy override, I-338): rerun with the same "
                     "settings")
        for key, var, val in (("batch_shape", "BATCH_SHAPE", BATCH_SHAPE), ("masking", "MASKING", MASK_SPEC),
                              ("augment", "AUGMENT", AUG_SPEC), ("face_bands", "FACE_BANDS", FF.get("FACE_BANDS")),
                              ("train_strict_version", "TRAIN_STRICT", STRICT), ("line_cut", "LINE_CUT", LC.spec(CUT))):
            #                                                          I-268, I-321, I-423, I-475, I-476, I-554
            if st.get(key) != val:
                sys.exit(f"{out}/state.pt was written with another {var}: rerun with the same settings")
        st_blank = st.get("blank_init") or {"rule": "none"}   # a state.pt from before the record: no init
        if st_blank.get("rule") != blank_rule:
            sys.exit(f"{out}/state.pt was written with another BLANK_INIT ({st_blank.get('rule')}; this run: "
                     f"{blank_rule}): rerun with the same settings")
        blank_st, guard_st = st_blank, st.get("collapse_guard")
        if st.get("periods") != periods or st.get("period_balance") != (list(balance) if balance else None) \
                or st.get("period_replay") != (list(replay) if replay else None):
            sys.exit(f"{out}/state.pt was written with another PERIODS, PERIOD_BALANCE or PERIOD_REPLAY: rerun with "
                     "the same settings")
        period_hist = st.get("period_hist", {})
        strict = TS.counts(STRICT, nl_i, st.get("train_strict"))   # I-476: the counts so far
        if "lineage" not in st:                       # a state.pt written before lineage was recorded (2026-11-26)
            lineage["resumed_from_unrecorded_state"] = True
            print("state.pt records no lineage: meta.json marks it resumed_from_unrecorded_state", flush=True)
        else:                                         # other data dirs or init than the run that wrote state.pt: stop
            flag = st["lineage"].get("resumed_from_unrecorded_state")
            own = ("data", "crnn_init", "face_init", "encoder_init", "exclude_pids")   # not the ancestors' records
            if any(st["lineage"].get(k) != lineage.get(k) for k in own):
                sys.exit(f"{out}/state.pt was written by a run with other data dirs or init: rerun with the same ones")
            if flag:
                lineage["resumed_from_unrecorded_state"] = True
        keep_from = EF.resume_keep_from(st, out, keep_k, start)   # I-063 / I-374: checks the epoch files kept
        if "hist" in st:
            hist = st["hist"]
        else:
            print(f"state.pt has no per-epoch SERs: meta.json epoch_ser starts after epoch {start}", flush=True)
        print(f"resumed after epoch {start} (best val SER {best:.3f})", flush=True)
    elif keep_k and EF.kept_epoch_files(out):
        sys.exit(f"KEEP_EPOCHS: {out} already holds face_ep*.pt files and no state.pt to resume: use a fresh OUT_DIR "
                 "or delete them")
    lim.check_resume(start)
    vc = VC.Recorder(out, VC.split_record({r["pid"] for r in va}, "selection" if sp else "val", FF.get("VAL_FROM") or "val",
                                          VAL_SPLIT_INFO, STRICT or "lenient"), vocab.itos, (start, vc_run), epochs)
    gmem = GM.Watch(DEV == "cuda")                  # I-267: GPU memory record and cache release; no-op on CPU
    hmem = HM.Guard((lambda: torch.cuda.memory_reserved() / 2**30) if DEV == "cuda" else (lambda: 0.0))   # I-081:
    #                                                 host memory record (GPU memory, in Windows' private bytes, apart)
    faulthandler.dump_traceback_later(STALL_S, exit=True)
    # workers are spawned once: spawning a fresh set every epoch hung in the pipe write when RAM was short
    loader = torch.utils.data.DataLoader(ds_tr, num_workers=WORKERS, **probe.loader(ds_tr, EpochBatches(tr, plan), collate, start),
                                         timeout=300 if WORKERS else 0, persistent_workers=WORKERS > 0, **loader_opts(),
                                         multiprocessing_context=PAR.loader_context(WORKERS))   # I-433: they end with this process
    lim.begin(DEV == "cuda")                       # I-451 PROFILE_STEPS: the clock starts (off: nothing)
    for ep in range(start, epochs):
        tl, n, skipped = LossSum(), 0, 0
        t_ep = t_blk = time.time()
        for x, sizes, tgt in probe.batches(loader):
            tc = targets_to_dev(tgt)                   # before the forward: the copy then waits for no GPU work
            TS.count_batch(strict, tgt, sizes)         # I-476: the faces zero_infinity will zero, counted
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                (y, lens), local = probe.forward(net, to_dev(x), sizes)
            ls = y.float().log_softmax(-1)
            tl_ = torch.tensor([len(t) for t in tgt])
            loss = probe.loss(ls, local, ctc, (tc, torch.tensor(lens), tl_))
            del local
            if not update(probe.trainable, opt, loss, stop=probe.mode is not None):
                skipped += 1
            else:
                tl.add(loss); n += 1
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            lim.step(tuple(x.shape), sizes, loss, skipped, nb)   # I-451 PROFILE_STEPS (off: nothing)
            del y, ls, loss, tc                        # I-267: no live step tensor pins a segment a release could free
            gmem.step(x.shape, n + skipped)            # I-267: peak batch; release the cache near the budget (GPU)
            if (n + skipped) % 200 == 0:
                faulthandler.dump_traceback_later(STALL_S, exit=True)
                now = time.time()   # step time and free RAM, to diagnose slow runs afterwards (I-186)
                print(f"  ep {ep+1} step {n+skipped}/{nb} {lname} {tl.value()/max(1,n):.3f} "
                      f"skipped {skipped} "
                      f"{(now - t_blk) / 200:.3f} s/step, free RAM {HM.avail_physical_gb():.1f} GB{gmem.note()}"
                      f"{hmem.check(f'epoch {ep + 1} step {n + skipped}')}", flush=True)
                t_blk = now
        lim.epoch_end()                                # I-451: a profile longer than the epoch stops
        ep_s[ep + 1] = round(time.time() - t_ep, 1)   # training part of the epoch, without the val pass
        gmem.before_val(ep + 1)
        ser = evaluate() if va else None             # PRODUCTION: nothing held out, nothing scored
        print(f"ep {ep+1} {lname} {tl.value()/max(1,n):.3f} skipped {skipped} " + (
            f"{'selection' if sp else 'val'} SER (signs, line breaks ignored) {ser:.3f}" if ser is not None
            else "(PRODUCTION: no val split)") + TS.epoch_note(strict, ep + 1), flush=True)
        gmem.end_epoch(ep + 1)                       # I-267: the epoch's peaks (training part, val pass), warnings
        hist[ep + 1] = ser
        vc.add(ep + 1)                               # before state.pt: a resume finds every epoch it has passed
        if ep == 0:                                   # I-243: before anything of epoch 1 is saved
            which, nb_, nn_, nf_ = guard_sample()
            guard_st = {"on": GUARD, "epoch": 1, "faces": which, "frames": nf_,
                        "blank": round(nb_ / max(1, nf_), 4), "nl": round(nn_ / max(1, nf_), 4),
                        "min_blank": F.GUARD_MIN_BLANK, "max_nl": F.GUARD_MAX_NL}
            why = F.collapse_problem(guard_st["blank"], guard_st["nl"])
            print(f"  collapse guard after epoch 1: argmax over {nf_} {which} frames blank {guard_st['blank']:.3f}, "
                  f"<nl> {guard_st['nl']:.3f}: " + ("COLLAPSED (" + why + ")" if why not in (None, "") else "healthy")
                  + ("" if GUARD else " (COLLAPSE_GUARD=0: not enforced)"), flush=True)
            if why not in (None, "") and GUARD:
                fail_collapsed(out, net, why, guard_st, {
                    "val_pids": sorted(vp), "best_ser": None, "n_train": len(tr),
                    "seed": None if seed is None else int(seed), "keep": keep_mode, "kept_epoch": None,
                    "epoch_ser": hist, "epoch_train_s": ep_s, "val_from": FF.get("VAL_FROM") or "val",
                    "sel_pids": sorted(sp), "lineage": lineage,
                    "recipe": {**recipe_record(start_commit), "blank_init": blank_rule}, "blank_init": blank_st,
                    "code_state": start_code})
        if periods is not None and ser is not None:              # I-079: the same pass, per period
            period_hist[ep + 1] = dict(per_ser)
            print(f"  ep {ep+1} {'selection' if sp else 'val'} SER by period "
                  + " ".join(f"{p} {v:.3f}" for p, v in per_ser.items()), flush=True)
        if ser is not None and ser < best:
            best = ser
            if keep_mode == "best":
                save_atomic(net.state_dict(), out / "face.pt")
        if keep_mode == "last":
            save_atomic(net.state_dict(), out / "face.pt")
        if keep_k:                                   # before state.pt, so a resume finds every epoch it has passed
            save_atomic(net.state_dict(), EF.epoch_file(out, ep + 1))
            EF.prune_epoch_files(out, ep + 1, keep_k, keep_from)
        save_atomic({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "rng": random.getstate(), "best": best, "ep": ep + 1, "hist": hist, "keep": keep_mode,
                     "val_pids": sorted(vp), "sel_pids": sorted(sp), "lineage": lineage,   # val_pids: I-399
                     VC.STATE_KEY: vc.run,
                     **SG.meta_fields(carved, prod),   # a gate-stopped average's meta.json reads it (I-460)
                     **EF.state_fields(keep_k, keep_from),
                     **({"channels_last": True} if CL else {}),
                     **({"batch_shape": BATCH_SHAPE} if BATCH_SHAPE else {}),
                     **({"masking": MASK_SPEC} if MASK is not None else {}),
                     **({"augment": AUG_SPEC} if AUG is not None else {}),
                     **({"line_cut": LC.spec(CUT)} if CUT is not None else {}),
                     **({"face_bands": FF.get("FACE_BANDS")} if FF.get("FACE_BANDS") else {}),
                     **TS.state_field(strict),         # I-476
                     **probe.state(),
                     "blank_init": blank_st,
                     **({"collapse_guard": guard_st} if guard_st else {}),
                     **({"periods": periods, "period_hist": period_hist} if periods is not None else {}),
                     **({"period_balance": list(balance)} if balance else {}),
                     **({"period_replay": list(replay)} if replay else {})},
                    out / "state.pt")
        if lim.stop_here(ep + 1):                     # I-207 STOP_AFTER: as a kill at this epoch boundary would
            return
        faulthandler.dump_traceback_later(STALL_S, exit=True)
    faulthandler.cancel_dump_traceback_later()
    (out / "state.pt").unlink()
    if keep_mode == "last":
        kept = epochs
    else:                                            # unknown when a resumed state had no per-epoch history
        kept = min(hist, key=lambda e: (hist[e], e)) if len(hist) == epochs else None
    extra = {**({"channels_last": True} if CL else {}),
             **({"batch_shape": BATCH_SHAPE} if BATCH_SHAPE else {}),          # I-268
             # I-321: the parsed setting, its fill and its generator
             **({"masking": {"spec": MASK_SPEC, "p": MASK["p"], "rate": MASK["rate"], "area": list(MASK["area"]),
                             "aspect": list(MASK["aspect"]), "fill": "each pixel drawn from the face's own pixels",
                             "rng": "facectc.mask_rng per loader process (no other draw changes)"}} if MASK is not None else {}),
             **({"augment": F.augment_record(AUG)} if AUG is not None else {}),             # I-423
             **({"line_cut": cut_st} if cut_st is not None else {}),                          # I-554
             **probe.record(),
             **({"encoder": enc_rec} if enc_rec is not None else {}),   # I-081: a pretrained encoder's optimiser groups and init
             "speed": SPEED,                          # I-186/I-258: always (PIN_MEMORY, ONE_SYNC effective settings)
             "pipeline": PIPELINE,                    # I-338: behaviour versions, experiment flags, legacy overrides
             "blank_init": blank_st,                  # I-243: always, the effective rule (none included)
             **TS.meta_field(strict),                 # I-476 (TRAIN_STRICT only)
             "host_memory": hmem.record(),            # I-081 profile: this process's peaks at the progress lines
             # I-267: GPU runs only (this process's epochs)
             **({"gpu_memory": gmem.record()} if gmem.record() is not None else {}),
             **({"collapse_guard": guard_st} if guard_st else {}),
             **EF.meta_fields(out, epochs, keep_k, keep_from, hist),   # I-063: the files average_checkpoints reads
             **({"production": prod} if prod is not None else {}),
             "recipe": {**recipe_record(start_commit), "blank_init": blank_rule},   # I-217: reg.py diff reads it
             **({"periods": periods_st, "period_ser": period_hist} if periods is not None else {}),   # I-079
             **({"period_balance": {"exponent": balance[0], "cap": balance[1], "faces_per_epoch": plan,
                                    "multiple": {p: round(k / max(1, periods_st[p]["train_faces"]), 3)
                                                 for p, k in plan.items()},
                                    **({"replay": {"period": replay[0], "share": replay[1]}} if replay else {})}}
                if balance and plan is not None else {})}
    OD.ModelMeta.write(out / "meta.json", {"val_pids": sorted(vp), "best_ser": None if prod is not None else best, "n_train": len(tr), "seed": None if seed is None else int(seed),
               "ur3_test2_in_training": n_test2, "carved_out_in_training": carved,
               "near_copies_in_training": n_copies, "frozen_val_trained": n_fv,
               **SG.meta_fields(carved, prod),
               "row_filter": row_filter, "unk_targets": unk_st,          # I-475: always (the size rule, the <unk> count)
               "keep": keep_mode, "kept_epoch": kept, "kept_ser": hist.get(kept), "epoch_ser": hist, "epoch_train_s": ep_s,
               "val_from": FF.get("VAL_FROM") or "val", "sel_pids": sorted(sp), "sel_excluded_in_train": n_excl_train,
               "lineage": lineage, **({"val_split_from": VAL_SPLIT_INFO} if VAL_SPLIT_INFO else {}), **extra},
                       code_state=start_code)
    print(f"best {'selection' if sp else 'val'} SER", best, f"(KEEP={keep_mode}: face.pt is epoch {kept})")


if __name__ == "__main__":
    main()
