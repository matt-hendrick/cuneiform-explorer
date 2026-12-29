"""The OB column detector (IDEAS I-349 step 3, owner go-ahead 2026-12-01): a transformers object detector that finds the
columns of a tablet face in the photo itself, so that a face is split into columns only where it has them (F-0150:
the gold column count lifts OB multi-column faces; F-0152: a rule on the eBL sign boxes cannot tell which faces are
multi-column, because the boxes are too sparse and OB columns abut).

The detector: RT-DETR v2 with a ResNet-18-vd backbone (transformers RTDetrV2ForObjectDetection, ~20M parameters), from
the COCO checkpoint PekingU/rtdetr_v2_r18vd (Hugging Face, revision PRETRAINED_REVISION, downloaded once to
<data>/ext/hf_rtdetr_v2_r18vd with its SOURCE.json; SHA-256 pinned below), its 80-class heads replaced by one class,
"column". Why this one: a DETR-family detector as the owner asked, in transformers (already a dependency, as I-334's
Deformable DETR port), and of that family the one that trains fastest on a small set (an IoU-aware query selection
and a hybrid encoder: no 500-epoch DETR schedule), the smallest backbone (a face has 1-14 large boxes; no small
objects to find), and quick enough on the CPU to smoke-train and to run over a val set's faces. YALTAi (Clerice et al.,
arXiv 2207.11230) found an object detector better than pixel segmentation for regions such as columns on small
training sets.

Labels (LABELS, python -m cuneiform.column_labels): each training face is labelled with its gold column count k
(atf.face_columns: obverse and reverse only) as k full-height boxes across the face; a single-column face (a negative)
has one box over the whole face, so the detector learns to say "one column" rather than to say nothing. The column
boundaries are placed by PLACEMENTS (equal widths, as faces_ob_cols and the oracle cut them, or snapped to the
lowest point of the face's horizontal-stroke profile near each equal-width cut); the label build names which, chosen
on a hand-checked sample of training faces (never val). A third kind, HAND, is boxes marked by eye on the photos
(scripts/studies/i349_hand_columns.py, IDEAS I-349 2026-12-01: the gold-count boxes match the photo on 19 of 50
faces); they are stored in the label file and train the same way.

The input is the face crop as face_infer reads it, resized to INPUT x INPUT (no aspect kept, RGB / 255, no
normalisation, as the checkpoint's preprocessor_config.json: do_normalize false, rescale 1/255, resize 640x640
bilinear); this module does the preprocessing and the box decoding itself (no image processor: it needs torchvision
for its default backend). columns_from_detections turns the detector's boxes into the column x-ranges face_infer
reads (COLUMNS=detector): the boxes scoring >= the model's threshold, overlapping ones (1-D IoU > NMS_IOU) dropped,
sorted by x, cut at the midpoint between neighbours; fewer than two boxes read the face whole.
No silent fallback (rule 4): a pretrained file with another SHA-256 stops; a column file made for a face of another
size stops face_infer."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cuneiform import ondisk as OD

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import torch
    from transformers import RTDetrV2ForObjectDetection

LABELS = "v1"
PLACEMENTS = ("equal", "snapped")
HAND = "hand"              # boxes marked by eye (scripts/studies/i349_hand_columns.py): stored in the labels, not placed
TRAIN_PLACEMENTS = PLACEMENTS + (HAND,)
PRETRAINED_DIR = "ext/hf_rtdetr_v2_r18vd"          # under the data root (CUNEIFORM_DATA)
PRETRAINED_REPO = "PekingU/rtdetr_v2_r18vd"
PRETRAINED_REVISION = "5650961749fa93567c0d46fc7f43ea4f9e914107"
PRETRAINED_SHA256 = "d18309d0d7ea57048138885c4c6ecfcb1e24506fc6153b94ad484f8ab62c7115"   # model.safetensors
INPUT = 640
NMS_IOU = 0.5
SNAP_REACH = 0.25          # a snapped cut moves at most this share of a column width from the equal-width cut


class ColDetError(RuntimeError):
    pass


# ---- labels -----------------------------------------------------------------------------------------------------------
def equal_cuts(width: float, k: int) -> list[float]:
    """The k - 1 interior cuts of k equal-width columns over WIDTH."""
    return [width * i / k for i in range(1, k)]


def stroke_profile(gray: np.ndarray) -> np.ndarray:
    """The face's horizontal-stroke density per x: |d/dy| (Sobel) averaged over the middle 80% of the rows. Wedges and
    sign strokes make it high; the strip between two columns (blank or a single vertical ruling, which has no
    vertical gradient) makes it low."""
    import cv2
    g = gray.astype(np.float32)
    sy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    h = g.shape[0]
    return sy[int(h * 0.1):max(int(h * 0.9), int(h * 0.1) + 1)].mean(axis=0)


def snapped_cuts(gray: np.ndarray, k: int, reach: float = SNAP_REACH) -> list[float]:
    """Each equal-width cut moved to the lowest point of the smoothed stroke profile within REACH column widths of it
    (cuts stay in order and at least a quarter column apart)."""
    w = gray.shape[1]
    if k < 2:
        return []
    cw = w / k
    prof = stroke_profile(gray)
    win = max(3, round(cw / 8))
    sm = np.convolve(prof, np.ones(win) / win, mode="same")
    cuts: list[float] = []
    for c in equal_cuts(w, k):
        lo = int(max(0, c - reach * cw, (cuts[-1] + cw / 4) if cuts else 0))
        hi = int(min(w - 1, c + reach * cw))
        cuts.append(float(lo + int(np.argmin(sm[lo:hi + 1]))) if hi > lo else c)
    return cuts


def label_boxes(cuts: list[float], width: int, height: int) -> list[list[float]]:
    """Full-height column boxes [x0, y0, x1, y1] between the cuts (the first and last reach the face's sides)."""
    xs = [0.0] + [float(c) for c in cuts] + [float(width)]
    return [[xs[i], 0.0, xs[i + 1], float(height)] for i in range(len(xs) - 1)]


def place(gray: np.ndarray, k: int, placement: str) -> list[list[float]]:
    """The label boxes of a face with K gold columns under PLACEMENT."""
    if placement not in PLACEMENTS:
        raise ColDetError(f"placement {placement!r}: expected one of {PLACEMENTS}")
    h, w = gray.shape[:2]
    cuts = equal_cuts(w, k) if placement == "equal" or k < 2 else snapped_cuts(gray, k)
    return label_boxes(cuts, w, h)


def newest_exclusion_lists() -> dict[str, str]:
    """The newest same-object exclusion and near-copy lists (evalsets.SAME_OBJECT_EXCLUDE, NEAR_COPY_VERSIONS: the
    last named), which label_exclusions applies: a label set built later takes a newer list without an edit here,
    and its build record names the versions it took."""
    from cuneiform import evalsets as E
    return {"same_object": list(E.SAME_OBJECT_EXCLUDE)[-1], "near_copies": E.NEWEST_NEAR_COPIES}


def label_exclusions(pids: Iterable[str]) -> dict[str, str]:
    """{pid: why} for the label tablets a column detector may not train on (IDEAS I-385). A detector holds no frozen
    set out (coldet.lineage: frozen_val_held_out false), so its labels leave out, beyond what a reader's training data
    leaves out (training_exclusions under the newest same-object list), every tablet of every frozen and external
    set, val and dev included, their set twins, every text the newest near-copy list (cumulative) names as a copy of
    one, and every other record of one (an eBL fragment carrying its CDLI number, a shared museum number): such a
    detector can then read any held-out set. The first matching reason is given."""
    from cuneiform import evalsets as E
    v = newest_exclusion_lists()
    pids = set(pids)
    out: dict[str, str] = {}

    def mark(ids: Iterable[str], why: str) -> None:
        for p in sorted(pids & set(ids)):
            out.setdefault(p, why)

    mark(E.training_exclusions(same_object=v["same_object"]), f"training_exclusions(same_object={v['same_object']})")
    sets = E.frozen_sets() + E.external_sets()
    where: dict[str, list[str]] = {}
    for c, _r, ids, _s in sets:
        for i in ids:
            where.setdefault(i, []).append(c)
    for p in sorted(pids & set(where)):
        out.setdefault(p, "a tablet of the frozen set(s) " + ", ".join(where[p]))
    frozen = set(where)
    for code, tw in E.set_twins().items():
        mark(tw, f"a twin of a tablet of {code}")
    for code, _r, _ids, _s in E.external_sets():
        mark(set().union(set(), *E.external_set_twins(code).values()), f"a twin or near-copy of {code}")
    for e, cs in sorted(E.near_copies_upto(v["near_copies"]).items()):
        if e in frozen:
            for p in sorted(pids & cs):
                out.setdefault(p, f"a text copy (near-copies {v['near_copies']}) of {e} ({', '.join(where[e])})")
    so = E.same_object_ids(frozen, pids)
    mark(so["cdli_link"], "the same object as a frozen-set tablet (eBL CDLI-number link)")
    mark(so["museum"], "the same object as a frozen-set tablet (museum number)")
    return out


# ---- boxes to columns -------------------------------------------------------------------------------------------------
def iou_1d(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    union = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def kept_boxes(dets: Iterable[Sequence[float]], thr: float, nms_iou: float = NMS_IOU) -> list[Sequence[float]]:
    """The detections [x0, y0, x1, y1, score] scoring >= THR, highest first, less any whose x-range overlaps a kept
    one's by 1-D IoU > NMS_IOU; returned sorted by x."""
    keep = []
    for d in sorted((d for d in dets if d[4] >= thr), key=lambda d: -d[4]):
        if all(iou_1d(d, s) <= nms_iou for s in keep):
            keep.append(d)
    return sorted(keep, key=lambda d: (d[0] + d[2]) / 2)


def columns_from_detections(dets: Iterable[Sequence[float]], width: int, thr: float, nms_iou: float = NMS_IOU) -> list[tuple[int, int]]:
    """The column x-ranges of a face WIDTH px wide (left to right, as columns.width_columns gives them): [(0, width)]
    when fewer than two boxes are kept, else cut at the midpoint between neighbouring boxes."""
    from cuneiform import columns as K
    keep = kept_boxes(dets, thr, nms_iou)
    if len(keep) < 2:
        return [(0, width)]
    cuts = sorted(min(max((a[2] + b[0]) / 2, 1.0), width - 1.0) for a, b in zip(keep, keep[1:]))
    return K.split_at(width, cuts)


# ---- the confidence gate (IDEAS I-385) --------------------------------------------------------------------------------
# A face is split only when the detector is confident it is multi-column: its weakest kept column box scores at least
# min_score (a stricter threshold for the split than for the boxes: the count would stand at a higher threshold), its
# narrowest kept box is at least min_width of the face (a sliver at an edge or a lexical sub-column is no column), and
# no box spanning >= WHOLE of the face's width (the "one column" box the detector learned on the negatives) scores
# whole_max or more. Chosen on the label set's tune and gate splits only (gate_choice), never on val.
WHOLE = 0.8
GATE_OFF = {"min_score": 0.0, "min_width": 0.0, "whole_max": 1.01}
GATE_GRID = {"min_score": (0.0, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
             "min_width": (0.0, 0.1, 0.15, 0.2, 0.25, 0.3),
             "whole_max": (1.01, 0.9, 0.7, 0.5, 0.3, 0.2)}
GATE_RECALL_LOSS = 1        # the gate may stop at most this many of the tune split's multi-column faces being split


def gate_features(dets: Sequence[Sequence[float]], width: int, thr: float, nms_iou: float = NMS_IOU) -> dict[str, float]:
    """The gate's inputs for a face: the kept boxes' count k, their lowest score, their narrowest width over WIDTH,
    and the highest score of a box spanning >= WHOLE of the width (any score >= the detections' floor)."""
    keep = kept_boxes(dets, thr, nms_iou)
    whole = [d[4] for d in dets if (d[2] - d[0]) >= WHOLE * width]
    return {"k": len(keep), "min_score": min((d[4] for d in keep), default=0.0),
            "min_width": min(((d[2] - d[0]) / width for d in keep), default=0.0),
            "whole": max(whole, default=0.0)}


def gate_passes(feat: dict[str, float], gate: dict[str, float]) -> bool:
    return (feat["k"] >= 2 and feat["min_score"] >= gate["min_score"] and feat["min_width"] >= gate["min_width"]
            and feat["whole"] < gate["whole_max"])


def gated_columns(dets: Sequence[Sequence[float]], width: int, thr: float, gate: dict[str, float], nms_iou: float = NMS_IOU) -> list[tuple[int, int]]:
    """columns_from_detections when the gate passes, else the face whole."""
    if not gate_passes(gate_features(dets, width, thr, nms_iou), gate):
        return [(0, width)]
    return columns_from_detections(dets, width, thr, nms_iou)


def gate_choice(faces: list[dict[str, Any]], thr: float, grid: dict[str, tuple[float, ...]] | None = None, recall_loss: int = GATE_RECALL_LOSS) -> dict[str, Any]:
    """The gate for a detector at threshold THR from labelled faces ({"k": gold/label columns, "w": width, "dets"}):
    of the gates in GRID that stop at most RECALL_LOSS of the multi-column faces the ungated detector splits, the one
    with the fewest single-column faces split; ties go to more multi-column faces split, then the loosest gate (lower
    min_score, lower min_width, higher whole_max), so that a gate is no stricter than the faces show it needs to be.
    Returns the gate, its counts and the ungated counts, and every grid point's counts."""
    grid = grid or GATE_GRID
    feats = [(f["k"], gate_features(f["dets"], f["w"], thr)) for f in faces]

    def counts(g: dict[str, float]) -> tuple[int, int]:
        ms = sum(k >= 2 and gate_passes(x, g) for k, x in feats)
        ss = sum(k == 1 and gate_passes(x, g) for k, x in feats)
        return ms, ss
    m0, s0 = counts(GATE_OFF)
    pts: list[dict[str, Any]] = []
    for a in grid["min_score"]:
        for b in grid["min_width"]:
            for c in grid["whole_max"]:
                g = {"min_score": a, "min_width": b, "whole_max": c}
                ms, ss = counts(g)
                pts.append({"gate": g, "multi_split": ms, "single_split": ss})
    ok = [p for p in pts if p["multi_split"] >= m0 - recall_loss]
    best = min(ok, key=lambda p: (p["single_split"], -p["multi_split"], p["gate"]["min_score"],
                                  p["gate"]["min_width"], -p["gate"]["whole_max"]))
    return {"gate": best["gate"], "multi_split": best["multi_split"], "single_split": best["single_split"],
            "ungated": {"multi_split": m0, "single_split": s0}, "n_multi": sum(k >= 2 for k, _ in feats),
            "n_single": sum(k == 1 for k, _ in feats), "recall_loss": recall_loss, "grid": pts}


# ---- the model --------------------------------------------------------------------------------------------------------
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pretrained(data: Path | str | None = None) -> Path:
    """The pinned COCO checkpoint's folder under the data root DATA (default dataroot.data_dir(); SHA-256 checked)."""
    from cuneiform.paths import data_root as dataroot
    d = Path(data if data is not None else dataroot.data_dir()) / PRETRAINED_DIR
    f = d / "model.safetensors"
    if not f.is_file():
        raise ColDetError(f"{f} missing: download {PRETRAINED_REPO} at revision {PRETRAINED_REVISION} (IDEAS I-349)")
    if sha256(f) != PRETRAINED_SHA256:
        raise ColDetError(f"{f}: SHA-256 is not the pinned {PRETRAINED_SHA256[:12]}")
    return d


def lineage(labels_dir: Path | str, tiny: bool = False) -> dict[str, Any]:
    """A detector's meta.json "lineage" (IDEAS I-384), in the reader models' form (evalsets.record_lineage), so the
    lineage guard (evalsets.lineage_problem: column_detect.py and face_infer's COLUMNS=detector), reg.py lineage and
    the backfill check see what it trained on: the label set LABELS_DIR as its data dir (labels.jsonl, one row per
    face with its "pid"; every face of it counts as trained on, the tune split's too, since the tune split chose the
    threshold), the pinned COCO checkpoint as its encoder_init (an external weight file, evalsets.EXTERNAL_WEIGHTS;
    none for a tiny model), and "frozen_val_held_out": false: train_coldet.py holds no frozen val set out the way
    train_face.py does, so a read of any frozen set, val included, is checked against it. One code path for a newly
    trained detector (train_coldet.py) and an older one's backfill entry (47d20b1226:scripts/recog/coldet_lineage.py)."""
    from cuneiform import evalsets as E
    enc = None if tiny else f"data/{PRETRAINED_DIR}/model.safetensors"     # as a lineage records data paths
    return E.record_lineage([Path(labels_dir)], encoder_init=enc, frozen_val_held_out=False)


def new_model(data: Path | str | None = None) -> RTDetrV2ForObjectDetection:
    """RT-DETR v2 r18vd from the pinned COCO checkpoint with one class, "column" (the class heads and the denoising
    class embedding are new: their sizes differ from COCO's 80 classes)."""
    from transformers import RTDetrV2ForObjectDetection
    return RTDetrV2ForObjectDetection.from_pretrained(
        str(pretrained(data)), num_labels=1, id2label={0: "column"}, label2id={"column": 0},
        ignore_mismatched_sizes=True)


def tiny_model(seed: int = 0) -> RTDetrV2ForObjectDetection:
    """A small randomly initialised RT-DETR v2 of the same code path (tests and the CPU smoke check only)."""
    import torch
    from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection
    torch.manual_seed(seed)
    cfg = RTDetrV2Config(id2label={0: "column"}, label2id={"column": 0}, d_model=64,
                         encoder_hidden_dim=64, encoder_ffn_dim=128, decoder_ffn_dim=128, num_queries=20,
                         decoder_layers=2, encoder_layers=1, num_denoising=10,
                         backbone_config={"model_type": "rt_detr_resnet", "depths": [1, 1, 1, 1],
                                          "hidden_sizes": [16, 32, 64, 128], "embedding_size": 16,
                                          "layer_type": "basic", "out_features": ["stage2", "stage3", "stage4"],
                                          "out_indices": [2, 3, 4]},
                         encoder_in_channels=[32, 64, 128], decoder_in_channels=[64, 64, 64])
    return RTDetrV2ForObjectDetection(cfg)


def load(model_dir: Path | str, device: str = "cpu") -> tuple[RTDetrV2ForObjectDetection, dict[str, Any]]:
    """(model in eval mode, meta) of a trained detector: MODEL_DIR holds save_pretrained's files and meta.json (its
    threshold, labels and training record)."""
    d = Path(model_dir)
    mf = d / "meta.json"
    if not mf.is_file():
        raise ColDetError(f"{mf} missing: not a trained column detector")
    meta = OD.ModelMeta.read(mf).as_dict()
    if meta.get("threshold") is None:
        raise ColDetError(f"{mf}: no threshold (the training did not finish)")
    from transformers import RTDetrV2ForObjectDetection
    m = RTDetrV2ForObjectDetection.from_pretrained(str(d)).to(device).eval()
    return m, meta


def pixel_values(faces_bgr: list[np.ndarray], size: int = INPUT) -> torch.Tensor:
    """The model's input for a batch of BGR face crops: each resized to SIZE x SIZE (bilinear), RGB / 255."""
    import cv2
    import torch
    arr = [cv2.resize(f[:, :, ::-1] if f.ndim == 3 else np.repeat(f[:, :, None], 3, 2), (size, size),
                      interpolation=cv2.INTER_LINEAR) for f in faces_bgr]
    x = np.stack(arr).astype(np.float32) / 255.0
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def targets(boxes_list: list[list[list[float]]], sizes: list[tuple[int, int]], device: str = "cpu") -> list[dict[str, torch.Tensor]]:
    """The loss's labels: per face {"class_labels": zeros, "boxes": cx, cy, w, h normalised by the face's (h, w)}."""
    import torch
    out = []
    for bx, (h, w) in zip(boxes_list, sizes):
        b = np.asarray(bx, dtype=np.float32).reshape(-1, 4)
        cx, cy = (b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h
        bw, bh = (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / h
        t = np.clip(np.stack([cx, cy, bw, bh], 1), 0.0, 1.0)
        out.append({"class_labels": torch.zeros(len(b), dtype=torch.long, device=device),
                    "boxes": torch.from_numpy(t).to(device)})
    return out


def decode(outputs: Any, sizes: list[tuple[int, int]]) -> list[list[list[float]]]:
    """Per face, every query's box [x0, y0, x1, y1, score] in the face's pixels (score: the sigmoid of the column
    logit), highest score first."""
    import torch
    sc = torch.sigmoid(outputs.logits[..., 0]).detach().float().cpu().numpy()
    bx = outputs.pred_boxes.detach().float().cpu().numpy()
    res = []
    for s, b, (h, w) in zip(sc, bx, sizes):
        x0, x1 = (b[:, 0] - b[:, 2] / 2) * w, (b[:, 0] + b[:, 2] / 2) * w
        y0, y1 = (b[:, 1] - b[:, 3] / 2) * h, (b[:, 1] + b[:, 3] / 2) * h
        rows = np.stack([np.clip(x0, 0, w), np.clip(y0, 0, h), np.clip(x1, 0, w), np.clip(y1, 0, h), s], 1)
        res.append([[float(v) for v in r] for r in rows[np.argsort(-s)]])
    return res


def detect(model: Any, faces_bgr: list[np.ndarray], device: str = "cpu") -> list[list[list[float]]]:
    """The detector's boxes for a batch of face crops (decode)."""
    import torch
    with torch.inference_mode():
        out = model(pixel_values=pixel_values(faces_bgr).to(device))
    return decode(out, [f.shape[:2] for f in faces_bgr])
