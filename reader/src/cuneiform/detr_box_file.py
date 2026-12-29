"""The eBL detector's box file (IDEAS I-334, I-389): what scripts/ext/ebl_detr_hf.py writes for each image, and the
pieces of its command line it shares with the probes that write the same file (32dbd834c8:scripts/studies/i546_onnx_probe.py,
scripts/release/onnx_gate.py). Moved here from the WSL route's df9c0b00b4:scripts/ext/ebl_detr_infer.py when I-493
removed it, unchanged, so the folders it wrote and the ones written now hold one format; in the package since
IDEAS I-527 (b48ab0074e:scripts/ext/detr_boxfile.py, unchanged).

Each <stem>.json:
    {"image": "<path>", "width": W, "height": H, "crop": null, "score_thr": t, "test_scale": [w, h], "model": ...,
     "checkpoint": "<path>", "checkpoint_sha1": "<sha1>",
     "boxes": [[x, y, w, h, label, score], ...],    # pixels in the input image, sorted by score
     "abz":   ["ABZ..", ...],                         # ABZ code for each box (same order)
     "seconds": s, "device": d, "precision": p, "backend": b[, "engine": e]}"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from cuneiform.errors import MissingInputError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

IMG_EXT = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'}
MODEL_NAME = 'eBL Deformable DETR 173 classes (Zenodo 17395154)'


def device_arg(s: str) -> str:
    """'cpu', 'cuda' or 'cuda:N'; anything else stops (argparse error)."""
    if s == 'cpu' or re.fullmatch(r'cuda(:\d+)?', s):
        return s
    raise argparse.ArgumentTypeError(f"--device {s!r}: cpu, cuda or cuda:N")


def collect(inputs: Iterable[str]) -> list[Path]:
    """The image files of INPUTS (files, or directories searched for IMG_EXT); a missing input stops."""
    out: list[Path] = []
    for s in inputs:
        q = Path(s)
        if q.is_dir():
            out += sorted(f for f in q.rglob('*') if f.suffix.lower() in IMG_EXT)
        elif q.is_file():
            out.append(q)
        else:
            raise MissingInputError(reason=f'[error] input not found: {s}', path=str(s))   # a missing input stops (no silent skip)
    return out


def format_boxes(bb: Any, sc: Any, lb: Any, classes: Sequence[str], score_thr: float,
                 offset: tuple[float, float] = (0, 0), keep_dup_labels: bool = False) -> list[list[Any]]:
    """The detector's boxes as every detector file holds them (IDEAS I-334): BB (N, 4) x1,y1,x2,y2 in the detector's
    input pixels, SC (N,) scores, LB (N,) class indices (numpy). Kept: score >= SCORE_THR, sorted by score (highest
    first); unless KEEP_DUP_LABELS, a box already emitted with a higher-scoring label is skipped (the same query box to
    .1 px). Each [x, y, w, h, label, score], x, y shifted by OFFSET (a crop's origin), .1 px and 4-decimal score."""
    keep = sc >= score_thr
    bb, sc, lb = bb[keep], sc[keep], lb[keep]
    ox, oy = offset
    boxes, seen = [], set()
    for k in sc.argsort()[::-1]:
        x1, y1, x2, y2 = (float(v) for v in bb[k])
        key = (round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))
        if not keep_dup_labels:
            if key in seen:  # same query box already emitted with a higher-scoring label
                continue
            seen.add(key)
        boxes.append([round(x1 + ox, 1), round(y1 + oy, 1), round(x2 - x1, 1), round(y2 - y1, 1),
                      classes[int(lb[k])], round(float(sc[k]), 4)])
    return boxes


def made_by(prec: str, backend: str, ckpt: tuple[str, str], engine: Any = None) -> dict[str, Any]:
    """What ran, as record() takes it: the precision, the backend and the checkpoint CKPT (checkpoint_record());
    ENGINE (IDEAS I-546): {"engine": "torch"} or cuneiform.engines.record() of the ONNX file that ran."""
    return {'precision': prec, 'backend': backend, 'checkpoint': ckpt[0], 'checkpoint_sha1': ckpt[1],
            **({'engine': engine} if engine is not None else {})}


def record(path: Any, shape: Sequence[int], args: Any, boxes: list[list[Any]], abz: Mapping[str, str],
           seconds: float, how: Mapping[str, Any]) -> dict[str, Any]:
    """One image's detector file: what ran (HOW = made_by(): backend, precision, checkpoint; device, test scale,
    threshold from ARGS) and the boxes; SHAPE the full image's (h, w[, c])."""
    return {'image': str(path), 'width': int(shape[1]), 'height': int(shape[0]),
            'crop': args.crop, 'score_thr': args.score_thr, 'test_scale': list(args.test_scale),
            'model': MODEL_NAME, 'checkpoint': how['checkpoint'], 'checkpoint_sha1': how['checkpoint_sha1'],
            'boxes': boxes, 'abz': [abz.get(b[4], '') for b in boxes],
            'seconds': round(seconds, 2), 'device': args.device, 'precision': how['precision'],
            'backend': how['backend'], **({'engine': how['engine']} if 'engine' in how else {})}


def checkpoint_record(path: str | Path) -> tuple[str, str]:
    """(path, SHA-1) of the checkpoint file PATH, as every detector file records it (I-389); a missing file stops."""
    p = Path(path)
    if not p.is_file():
        raise MissingInputError(reason=f'[error] checkpoint {p} missing', path=str(p))
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return p.as_posix(), h.hexdigest()
