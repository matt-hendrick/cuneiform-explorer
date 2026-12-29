"""The face reader's array side, in numpy (IDEAS I-546): the sample a face is read from, the batch the network takes,
the flattening of its per-cell logits into one sequence, and the greedy decode, shared by both engines (PyTorch on
face.pt, onnxruntime on its ONNX export: cuneiform.reader.face_onnx). No PyTorch here, so the portable reader runs
on onnxruntime alone; cuneiform.reader.face_ctc holds the network and its training.

The softmax and log-softmax compute as PyTorch's CPU kernels do for the last dimension (max subtracted, exp, the
sum's reciprocal multiplied in; log: x - max - log of the sum); they agree with them to the last bits of float32 exp,
not bit for bit. I-546 step 3, on the GPU posteriors of two val sets (logp_cache_i453 obgv and mbv3, 680 regions,
decoded the old way on the CPU and this way): the signs of every line identical, greedy and LM beam; a confidence
rounded to three decimals moved by .001 in 6 regions (greedy) and 7 (beam). A read on cuda used to take its LM
beam's log-softmax on the GPU; it now takes it here."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cuneiform.lineseg import Prepared

Geom = tuple[float, float, float]           # face_sample's (angle_deg, sx, sy)

NL = "<nl>"
PITCH = 64
CLIP = 2.5                                      # CLAHE clip limit the face models are trained with
PAD_BLANK = 30.0                                # a padding frame's blank logit (flatten_cells): confident blank


def _contrast(g: np.ndarray, clip: float) -> np.ndarray:
    return g if clip <= 0 else cv2.createCLAHE(clip, (8, 8)).apply(g)


def face_sample(face_bgr: np.ndarray, n: int, prep: Prepared | None = None, clip: float = CLIP) -> np.ndarray:
    """face_sample_geom's sample alone."""
    return face_sample_geom(face_bgr, n, prep, clip)[0]


def face_sample_geom(face_bgr: np.ndarray, n: int, prep: Prepared | None = None, clip: float = CLIP
                     ) -> tuple[np.ndarray, Geom]:
    """Deskew + CLAHE grey face, scaled so the mean line pitch (face height / n) is PITCH px, and its geometry
    (angle_deg, sx, sy) to map sample pixels back to the face crop.
    prep: a lineseg.Prepared(face_bgr) to reuse its deskew (identical output).
    clip: CLAHE clip limit; 0 = the raw deskewed grey (test-time contrast variants, IDEAS I-041(a))."""
    from cuneiform import lineseg as L
    if prep is not None:
        if clip != CLIP:
            g, ang = _contrast(prep.dg, clip), prep.ang
        else:
            if prep.sample_grey is None:
                prep.sample_grey = _contrast(prep.dg, CLIP)
            g, ang = prep.sample_grey, prep.ang
    else:
        g = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        g, ang = L.deskew(g)
        g = _contrast(g, clip)
    s = PITCH * n / g.shape[0]
    W, H = max(16, int(g.shape[1] * s)), max(16, int(g.shape[0] * s))
    out = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
    return out, (ang, W / g.shape[1], H / g.shape[0])


def sample_to_face_xy(x: float, y: float, geom: Geom, face_shape: Sequence[int]) -> tuple[float, float]:
    """Map a point in face_sample() pixels back to face-crop pixels (undo scale, then the deskew rotation)."""
    ang, sx, sy = geom
    h, w = face_shape[:2]
    X, Y = x / sx, y / sy
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)          # the deskew rotation that was applied
    Mi = cv2.invertAffineTransform(M)
    return float(Mi[0, 0] * X + Mi[0, 1] * Y + Mi[0, 2]), float(Mi[1, 0] * X + Mi[1, 1] * Y + Mi[1, 2])


def detr_n(boxes: Sequence[Sequence[float]], face_h: float, k: float = 1.0, min_score: float = 0.3) -> int | None:
    """Line count of a face from eBL-DETR sign boxes ([x, y, w, h, label, score], face-crop pixels):
    round(face_h / (k * median height of boxes with score >= min_score)), at least 1; None (caller falls
    back to a heuristic) when fewer than 3 boxes pass. NSCALE=detr in face_infer.py (FINDINGS §43)."""
    hs = [b[3] for b in boxes if b[5] >= min_score]
    if len(hs) < 3:
        return None
    hs.sort()
    med = hs[len(hs) // 2] if len(hs) % 2 else (hs[len(hs) // 2 - 1] + hs[len(hs) // 2]) / 2
    return max(1, round(face_h / (k * med)))


def batch(imgs: list[np.ndarray], *, extent: tuple[int, int] | None = None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """The network's input for samples IMGS: (x B,C,H,W float32 normalised, valid (h, w) per sample), each sample cut
    to multiples of 16 x 4 and padded with its own mean. Paired arms supply a common extent so each sample
    gets the same padding in one pass regardless of the other crops in the batch."""
    hs = [im.shape[0] - im.shape[0] % 16 for im in imgs]
    ws = [im.shape[1] - im.shape[1] % 4 for im in imgs]
    H, W = max(hs), max(ws)
    if extent is not None:
        h, w = extent
        if h % 16 or w % 4 or h < H or w < W:
            raise ValueError("invalid common batch extent")
        H, W = extent
    c = imgs[0].shape[2] if imgs[0].ndim == 3 else 1          # a multi-channel sample: channels last
    x = np.zeros((len(imgs), c, H, W), np.float32)
    for i, full in enumerate(imgs):
        im = full[:hs[i], :ws[i]]
        if (im.shape[2] if im.ndim == 3 else 1) != c:
            raise ValueError("batch: samples with different channel counts")
        for k in range(c):
            ch = im if c == 1 else im[:, :, k]
            x[i, k] = ch.mean() / 255.0
            x[i, k, :hs[i], :ws[i]] = ch / 255.0
    return (x - 0.5) / 0.25, list(zip(hs, ws))


def flatten_cells(y: np.ndarray, sizes: Sequence[tuple[int, int]]) -> tuple[np.ndarray, list[int]]:
    """Per-cell logits y (B,H',W',V) -> (B,T,V, lengths): each face's valid cells (max(1, h // 16) x max(1, w // 4)
    for its valid pixel size (h, w)) flattened row-major, the rest of T padded with confident-blank frames. The same
    as face_ctc.flatten_cells (the training network's, in torch) value for value."""
    seqs, lens = [], []
    for i, (h, w) in enumerate(sizes):
        hv, wv = max(1, h // 16), max(1, w // 4)
        seqs.append(y[i, :hv, :wv].reshape(hv * wv, -1))
        lens.append(hv * wv)
    out = np.zeros((y.shape[0], max(lens), y.shape[-1]), y.dtype)
    out[:, :, 0] = PAD_BLANK
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out, lens


def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax over the last axis, float32, as PyTorch's CPU kernel computes it (the module doc)."""
    x = np.asarray(x, np.float32)
    e = np.exp(x - x.max(-1, keepdims=True))
    return e * (np.float32(1) / e.sum(-1, keepdims=True, dtype=np.float32))


def log_softmax(x: np.ndarray) -> np.ndarray:
    """Log-softmax over the last axis, float32, as PyTorch's CPU kernel computes it (the module doc)."""
    x = np.asarray(x, np.float32)
    s = x - x.max(-1, keepdims=True)
    return s - np.log(np.exp(s).sum(-1, keepdims=True, dtype=np.float32))


@overload
def decode_lines(logits: np.ndarray, length: int, itos: list[str],
                 with_t: Literal[False] = ...) -> list[list[tuple[str, float]]]: ...
@overload
def decode_lines(logits: np.ndarray, length: int, itos: list[str],
                 with_t: Literal[True]) -> list[list[tuple[str, float, int]]]: ...
def decode_lines(logits: np.ndarray, length: int, itos: list[str],
                 with_t: bool = False) -> list[list[tuple[str, float]]] | list[list[tuple[str, float, int]]]:
    """Greedy CTC over one face's flattened sequence (T,V numpy) -> list of lines, each a list of (sign, conf);
    with_t=True gives (sign, conf, t) where t is the flattened cell index of the emission
    (row = t // W', col = t % W' on the H/16 x W/4 grid)."""
    p = softmax(logits[:length])
    best = p.argmax(-1).tolist()
    lines: list[list[tuple[str, float, int]]] = []
    cur: list[tuple[str, float, int]] = []
    prev = 0
    for t, k in enumerate(best):
        if k not in (prev, 0):
            tok = itos[k]
            if tok == NL:
                lines.append(cur); cur = []
            else:
                cur.append((tok, float(p[t, k]), t))
        elif k == prev and k != 0 and cur and itos[k] != NL:
            c0 = cur[-1]
            if float(p[t, k]) > c0[1]:
                cur[-1] = (c0[0], float(p[t, k]), t)
        prev = k
    lines.append(cur)
    return lines if with_t else [[(a, b) for a, b, _ in ln] for ln in lines]


def model_prior(mdir: str | Path) -> dict[str, Any] | None:
    """The label prior a model was trained with (meta.json "ctc_prior": alpha, log_prior), or None. Label-prior CTC
    (CTC_PRIOR, IDEAS I-194) and its read path were removed (I-259, notebook/REMOVED.md); the models stay
    describable (40c19b8c21:scripts/studies/filler_audit.py) but no reader decodes them (face_ctc.load_model)."""
    from cuneiform import ondisk as OD
    f = Path(mdir) / "meta.json"
    return OD.ModelMeta.read(f).as_dict().get("ctc_prior") if f.exists() else None
