"""Segmentation-free face-level recogniser (FINDINGS §33).

A whole tablet face (grey, line pitch ~64 px) -> CNN (the line CRNN's backbone, H/16 x W/4) ->
horizontal BiLSTM along every feature row -> vertical BiLSTM down every column (lets each row know
whether it is the centre of a text line) -> per-cell sign logits -> cells flattened row-major into one
sequence -> CTC against the face's sign sequence with "<nl>" between lines.
The model must learn to emit each sign once (on one row) and blank elsewhere, i.e. it learns line
layout implicitly, so training needs no line segmentation.

Prior art: this is an adaptation of full-page/paragraph handwriting recognition, closest to SPAN
(Coquenet, Chatelain & Paquet 2021: row-wise flattening of a 2-D feature map + CTC), also related to
OrigamiNet (Yousef & Bishop 2020) and DAN (Coquenet et al. 2023, explicit line-break tokens).
Additions here: CNN warm-started from the line CRNN, a vertical BiLSTM, scale from a model-selected
line count, and weak supervision from CDLI transliterations of whole tablet faces."""
from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, overload

import cv2
import numpy as np
import torch
import torch.nn as nn

from cuneiform.errors import CheckFailedError, ConfigError, CuneiformError
from cuneiform import ondisk_files as ODF
from cuneiform.reader import face_arrays as FA
from cuneiform.reader.line_crnn import CRNN
from cuneiform.reader.vocab import UNREAD, Vocab
from cuneiform.settings.removed_options import LEDGER

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Unpack

    class EncoderSize(TypedDict, total=False):
        """FaceCTC's cnx keyword argument: the ConvNeXt size (cnxt only)."""
        encoder_size: str


def channels_last[M: nn.Module](module: M) -> M:
    """MODULE in channels-last layout (each 4-D or 5-D parameter and buffer converted, in place), returned typed as
    given: the one call of Module.to(memory_format=), whose typed overloads omit the keyword its parser takes."""
    module.to(memory_format=torch.channels_last)  # ty: ignore[no-matching-overload]
    return module


ENCODERS = ("cnn", "r50", "r50d2", "cnxt")   # cnxt: ConvNeXt, pretrained, atrous to H/16 x W/4 (cuneiform.reader.convnext_trunk)


# FaceCTC capacity (IDEAS I-085): CNN width w (trunk channels w/2 .. 4w), horizontal / vertical BiLSTM hidden size per
# direction and their layer counts. ARCH_DEFAULT is the architecture every model trains at (arch.json then holds only
# "encoder"); a model dir trained with I-085's FACE_ARCH (removed with its card, I-419: mp-face-22) records all five in
# arch.json, and the readers build it from there (model_arch, load_model).
class FaceArch(TypedDict):
    """FaceCTC's capacity keyword arguments (arch.json, FACE_ARCH: IDEAS I-085)."""
    w: int
    hid: int
    vhid: int
    hlayers: int
    vlayers: int


ARCH_DEFAULT: FaceArch = {"w": 64, "hid": 192, "vhid": 128, "hlayers": 1, "vlayers": 1}


class FaceCTC(nn.Module):
    """encoder: "cnn" (the line-CRNN trunk, so line-model weights load), "r50" / "r50d2", a ResNet-50 trunk to
    layer3 / layer2 at the same H/16 x W/4 grid (cuneiform.reader.resnet50_trunk, IDEAS I-081), or "cnxt", ConvNeXt-T's first three
    stages made atrous to that grid (cuneiform.reader.convnext_trunk, I-081 reopened 2026-12-01; randomly initialised here: train_face
    loads its pretrained weights, load_model a model's face.pt). cnx: encoder_size (cnxt only; IDEAS I-403): the ConvNeXt
    size, t (ConvNeXt-T, every cnxt model before I-403), s or b (cnxface.SIZES; CnxTrunk checks it). A model dir records a non-default
    encoder in arch.json (and a size other than t as "encoder_size"); build models from a dir with load_model() or
    FaceCTC(n, encoder=model_encoder(dir), **cnxface.dir_size(dir), **model_arch(dir))."""
    def __init__(self, n_out: int, w: int = 64, hid: int = 192, vhid: int = 128, encoder: str = "cnn",
                 hlayers: int = 1, vlayers: int = 1, **cnx: Unpack[EncoderSize]) -> None:
        super().__init__()
        assert encoder in ENCODERS and set(cnx) <= {"encoder_size"} and (cnx.get("encoder_size", "t") == "t" or
                                                                         encoder == "cnxt"), (encoder, cnx)
        if encoder == "cnn":
            self.cnn = CRNN(n_out, w).cnn                 # same layout -> line-model weights load
        else:
            if encoder == "cnxt":                         # I-081: the cnn model's init draws are made and discarded,
                from cuneiform.reader.convnext_trunk import CnxTrunk             # the trunk is drawn off the global stream, so every later
                CRNN(n_out, w)                            # draw (heads, the loader's base seed, data order, jitter)
                with torch.random.fork_rng(devices=[]):   # is the cnn run's: a seed-matched control trains on the
                    self.cnn = CnxTrunk(4 * w, size=cnx.get("encoder_size", "t"))   # same batches and augmentation
            else:
                from cuneiform.reader.resnet50_trunk import R50Trunk
                self.cnn = R50Trunk(4 * w, 3 if encoder == "r50" else 2)
        c = 4 * w
        # num_layers=1 builds exactly the module the defaults always built (same parameters, same init draws)
        self.hrnn = nn.LSTM(c, hid, num_layers=hlayers, bidirectional=True, batch_first=True)
        self.vrnn = nn.LSTM(2 * hid, vhid, num_layers=vlayers, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(2 * vhid, n_out)

    def forward(self, x: torch.Tensor, sizes: Sequence[tuple[int, int]]) -> tuple[torch.Tensor, list[int]]:
        """x: B,1,H,W (padded); sizes: list of (h, w) valid pixel sizes.
        Returns logits B,T,V (row-major flattened valid cells, padded at the end) and lengths."""
        return flatten_cells(self.cells(self.cnn(x)), sizes)   # B,H',W',V -> B,T,V

    def cells(self, f: torch.Tensor) -> torch.Tensor:
        """The per-cell logits B,H',W',V of the trunk's grid f: the two BiLSTMs and the output layer (what the ONNX
        export computes after the trunk; IDEAS I-546)."""
        b, c, hh, ww = f.shape
        r = f.permute(0, 2, 3, 1).reshape(b * hh, ww, c)
        r, _ = self.hrnn(r)                                # B*H', W', 2hid
        r = r.reshape(b, hh, ww, -1).permute(0, 2, 1, 3).reshape(b * ww, hh, -1)
        r, _ = self.vrnn(r)                                # B*W', H', 2vhid
        r = r.reshape(b, ww, hh, -1).permute(0, 2, 1, 3)   # B,H',W',D
        return self.fc(r)

    @staticmethod
    def grid(lens_hw: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(max(1, h // 16), max(1, w // 4)) for h, w in lens_hw]


def train_vocab(rows: Sequence[dict[str, Any]], base: Vocab | None) -> Vocab:
    """train_face's vocabulary (scripts/recog/train_face.py, batch_memory.py): the init's classes as its prefix (so
    the init's output rows load onto the same classes), <nl>, then every other sign seen >= 3 times in the training
    rows, sorted. Rows holding the retired I-537 class UNREAD (its two experiment sets, cuneiform.facetarget) stop."""
    cnt: dict[str, int] = {}
    for r in rows:
        for t in r["signs"]:
            cnt[t] = cnt.get(t, 0) + 1
    if UNREAD in cnt:
        raise ConfigError(reason=f"training rows hold {cnt[UNREAD]:,} {UNREAD} targets: an IDEAS I-537 experiment set "
                                 f"(UNREAD_TARGET, retired; {LEDGER}): train on the set it was derived from",
                          setting="UNREAD_TARGET")
    toks = (base.itos[2:] if base is not None else []) + [FA.NL]
    toks += sorted(t for t, c in cnt.items() if c >= 3 and t not in set(toks))
    return Vocab(list(dict.fromkeys(toks)))           # each once, in first-seen order


def flatten_cells(y: torch.Tensor, sizes: Sequence[tuple[int, int]]) -> tuple[torch.Tensor, list[int]]:
    """Per-cell logits y (B,H',W',V) -> (B,T,V, lengths): each face's valid cells (max(1, h // 16) x max(1, w // 4)
    for its valid pixel size (h, w)) flattened row-major, the rest of T padded with confident-blank frames."""
    b = y.shape[0]
    seqs, lens = [], []
    for i, (h, w) in enumerate(sizes):
        hv, wv = max(1, h // 16), max(1, w // 4)
        s = y[i, :hv, :wv].reshape(hv * wv, -1)
        seqs.append(s); lens.append(hv * wv)
    T = max(lens)
    out = y.new_zeros((b, T, y.shape[-1]))
    out[:, :, 0] = FA.PAD_BLANK                            # padding frames: confident blank
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out, lens


def augment_geom(g: np.ndarray, scale: tuple[float, float] = (0.75, 1.25)) -> np.ndarray:
    """The geometric half of augment_face (scale jitter, small rotation)."""
    s = random.uniform(*scale)
    g = cv2.resize(g, (max(16, int(g.shape[1] * s * random.uniform(0.9, 1.1))), max(16, int(g.shape[0] * s))))
    if random.random() < 0.5:
        a = random.uniform(-2, 2)
        M = cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] / 2), a, 1.0)
        g = cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    return g


def augment_photo(g: np.ndarray) -> np.ndarray:
    """The photometric half of augment_face (contrast, brightness, blur, noise)."""
    g = g.astype(np.float32) * random.uniform(0.7, 1.3) + random.uniform(-25, 25)
    if random.random() < 0.3:
        g = cv2.GaussianBlur(g, (0, 0), random.uniform(0.5, 1.5))
    if random.random() < 0.3:
        g = g + np.random.normal(0, 6, g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


def augment_face(g: np.ndarray, scale: tuple[float, float] = (0.75, 1.25), aug: dict[str, Any] | None = None,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """The training augmentation: augment_geom, then (AUG, I-423) one warp from RNG, then augment_photo. The warp
    draws from RNG only, so the two halves draw what they draw without it."""
    g = augment_geom(g, scale)
    if aug is not None:
        if rng is None:
            raise ValueError("augment_face: a warp needs its own generator (augment_rng)")
        g = apply_augment(g, aug, rng)
    return augment_photo(g)


# ---- masking augmentation (IDEAS I-321) ------------------------------------------------------------------------------
# Noise-filled random erasing of rectangles on a training face, after augment_face. AT-ST (Kiss et al., ICDAR 2021,
# arXiv 2104.13037) and DTLR (Baena et al., arXiv 2409.17095) gain 10-35% relative CER from it with little data; the
# masks are filled with noise, not a constant, so a masked region is not confused with blank clay. Units are the
# face's line pitch (training faces are scaled to PITCH px a line), so a mask is sign-sized on every face:
#   p       the probability that a face is masked at all (0 < p <= 1)
#   rate    masks per sign cell (PITCH x PITCH) of a masked face: k ~ Poisson(rate x face cells), so a big face gets
#           proportionally as many as a small one (0 < rate <= 1)
#   area    each mask's area in sign cells, uniform in [lo, hi] (0 < lo <= hi <= 16)
#   aspect  each mask's width / height, log-uniform in [lo, hi] (1/16 <= lo <= hi <= 16)
# Fill: every masked pixel is an independent draw from the face's own pixels (as the face was before masking), i.e.
# noise with the face's own intensity distribution. The draws come from a generator of their own (mask_rng), never
# python's or numpy's global streams, so with masking on every other augmentation draw, batch and shape is the one
# the run without it makes (the arm and its control see the same faces, the same jitter, plus the masks), and
# batch_memory.py's replay of the shapes stays exact.
MASK_KEYS = ("p", "rate", "area", "aspect")
MASK_SALT = 0x4D41534B          # "MASK": keeps the mask stream apart from any other generator seeded from one seed


@overload
def parse_masking(v: str) -> dict[str, Any]: ...
@overload
def parse_masking(v: None) -> None: ...
@overload
def parse_masking(v: str | None) -> dict[str, Any] | None: ...
def parse_masking(v: str | None) -> dict[str, Any] | None:
    """train_face.py MASKING (I-321): None when unset (no masking: training unchanged), else {"p", "rate", "area":
    (lo, hi), "aspect": (lo, hi), "spec": the canonical string}. Every key is required, each once, as
    "p=0.5,rate=0.06,area=0.5-2.5,aspect=0.5-3"; an unknown or missing key, a malformed number or a value out of range
    stops (rule 4: no default stands in for a choice)."""
    if v is None:
        return None
    bad = ConfigError(subject=f"MASKING={v!r}", reason="expected p=P,rate=R,area=LO-HI,aspect=LO-HI (every key once; "
                                                       "I-321: 0 < p <= 1, 0 < rate <= 1, 0 < area lo <= hi <= 16 sign "
                                                       "cells, 1/16 <= aspect lo <= hi <= 16)", setting="MASKING")
    got: dict[str, Any] = {}
    for part in v.split(","):
        k, eq, x = part.strip().partition("=")
        if not eq or k not in MASK_KEYS or k in got:
            raise bad
        try:
            if k in ("p", "rate"):
                got[k] = float(x)
            else:
                lo, dash, hi = x.partition("-")
                if not dash:
                    raise ValueError(x)
                got[k] = (float(lo), float(hi))
        except ValueError:
            raise bad from None
    if set(got) != set(MASK_KEYS):
        raise bad
    (alo, ahi), (rlo, rhi) = got["area"], got["aspect"]
    if not (0 < got["p"] <= 1 and 0 < got["rate"] <= 1 and 0 < alo <= ahi <= 16 and 1 / 16 <= rlo <= rhi <= 16):
        raise bad
    got["spec"] = f"p={got['p']:g},rate={got['rate']:g},area={alo:g}-{ahi:g},aspect={rlo:g}-{rhi:g}"
    return got


def mask_rng(seed: int) -> np.random.Generator:
    """The masks' own generator for a loader process whose torch seed is SEED (a DataLoader worker's
    get_worker_info().seed, or torch.initial_seed() = TRAIN_SEED in the main process)."""
    return np.random.default_rng([MASK_SALT, int(seed) % 2 ** 63])


def mask_rects(h: int, w: int, cfg: dict[str, Any], rng: np.random.Generator) -> list[tuple[int, int, int, int]]:
    """The masks (y0, x0, height, width) for an h x w face: none with probability 1 - p, else k ~ Poisson(rate x
    h w / PITCH^2) rectangles of area U[area] cells and width / height log-U[aspect], clipped to the face, placed
    uniformly inside it. Draws only from RNG."""
    if rng.random() >= cfg["p"]:
        return []
    out: list[tuple[int, int, int, int]] = []
    for _ in range(int(rng.poisson(cfg["rate"] * h * w / FA.PITCH ** 2))):
        area = rng.uniform(*cfg["area"]) * FA.PITCH ** 2
        asp = float(np.exp(rng.uniform(*np.log(cfg["aspect"]))))
        mh = min(h, max(1, round((area / asp) ** 0.5)))
        mw = min(w, max(1, round((area * asp) ** 0.5)))
        out.append((int(rng.integers(0, h - mh + 1)), int(rng.integers(0, w - mw + 1)), mh, mw))
    return out


def apply_masking(g: np.ndarray, cfg: dict[str, Any], rng: np.random.Generator
                  ) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """(the face with its masks filled, the masks): each masked pixel an independent draw from the face's own pixels
    before masking. G is not changed in place."""
    rects = mask_rects(g.shape[0], g.shape[1], cfg, rng)
    if not rects:
        return g, rects
    src = g.ravel().copy()
    out = g.copy()
    for y0, x0, mh, mw in rects:
        out[y0:y0 + mh, x0:x0 + mw] = src[rng.integers(0, src.size, (mh, mw))]
    return out, rects


# ---- the geometric augmentation package (IDEAS I-423) ----------------------------------------------------------------
# A mild warp of a training face after the scale jitter and rotation (augment_geom) and before the photometric half:
# I-452's big-gain scan (owner 2026-12-03) for I-423's continuation test: mild elastic, shear, perspective and shift
# (scale jitter as now; NOT erosion or dilation, neutral or harmful in two HTR ablations). One remap per face, the
# output the size of its input (so the batches, the padding and batch_memory.py's replay are the run's without it):
#   p        the probability that a face is warped at all (0 < p <= 1)
#   shear    the horizontal shear, an angle U[-shear, shear] degrees (0 <= shear <= 10)
#   persp    each corner moved by U[-persp, persp] x the face's width (x) and height (y) (0 <= persp <= .1)
#   shift    the content shifted by U[-shift, shift] x the face's width and height (0 <= shift <= .1)
#   elastic  a smooth displacement field: N(0, elastic) px at control points every PITCH / 2 px, bicubically
#            interpolated (0 <= elastic <= 8; a sign is ~PITCH px tall)
# Outside the face the border is replicated (as augment_geom's rotation). The draws come from a generator of their own
# (augment_rng, a salt apart from the masks'), never python's or numpy's global streams: with the package on, every
# other augmentation draw, batch and shape is the run's without it, so the arm and its control see the same faces and
# jitter, plus the warps.
AUG_KEYS = ("p", "shear", "persp", "shift", "elastic")
AUG_MAX = {"shear": 10.0, "persp": .1, "shift": .1, "elastic": 8.0}
AUG_SALT = 0x41554731           # "AUG1": keeps the warp stream apart from the masks' and every other one
AUG_GRID = FA.PITCH // 2           # the elastic field's control-point spacing (px)


def parse_augment(v: str | None) -> dict[str, Any] | None:
    """train_face.py AUGMENT (I-423): None when unset (no warp: training unchanged), else {"p", "shear", "persp",
    "shift", "elastic", "spec": the canonical string}. Every key is required, each once, as
    "p=0.5,shear=3,persp=0.015,shift=0.02,elastic=1.5"; an unknown or missing key, a malformed number, a value out of
    range or a package that moves nothing stops (rule 4: no default stands in for a choice)."""
    if v is None:
        return None
    bad = ConfigError(subject=f"AUGMENT={v!r}", reason="expected p=P,shear=DEG,persp=F,shift=F,elastic=PX (every key "
                                                       "once; I-423: 0 < p <= 1, 0 <= shear <= 10, 0 <= persp <= .1, 0 "
                                                       "<= shift <= .1, 0 <= elastic <= 8, not all 0)",
                      setting="AUGMENT")
    got: dict[str, Any] = {}
    for part in v.split(","):
        k, eq, x = part.strip().partition("=")
        if not eq or k not in AUG_KEYS or k in got:
            raise bad
        try:
            got[k] = float(x)
        except ValueError:
            raise bad from None
    if set(got) != set(AUG_KEYS) or not 0 < got["p"] <= 1 or any(not 0 <= got[k] <= m for k, m in AUG_MAX.items()) \
            or not any(got[k] for k in AUG_MAX):
        raise bad
    got["spec"] = ",".join(f"{k}={got[k]:g}" for k in AUG_KEYS)
    return got


def augment_rng(seed: int) -> np.random.Generator:
    """The warps' own generator for a loader process whose torch seed is SEED (as mask_rng)."""
    return np.random.default_rng([AUG_SALT, int(seed) % 2 ** 63])


def warp_maps(h: int, w: int, cfg: dict[str, Any], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray] | None:
    """The source coordinates (map_x, map_y: float32, h x w) of one warp of an h x w face, or None (not warped, with
    probability 1 - p). The output pixel (x, y) reads the input at H^-1 (x, y) + the elastic displacement there, H the
    homography of the shear about the face's centre, the corner moves and the shift. Draws only from RNG."""
    if rng.random() >= cfg["p"]:
        return None
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    k = float(np.tan(np.radians(rng.uniform(-cfg["shear"], cfg["shear"]))))
    dst = src.copy()
    dst[:, 0] += k * (src[:, 1] - h / 2)                                                # the shear
    dst += rng.uniform(-cfg["persp"], cfg["persp"], (4, 2)) * np.array([w, h])          # the corners
    dst += rng.uniform(-cfg["shift"], cfg["shift"], 2) * np.array([w, h])               # the shift
    hinv = cv2.getPerspectiveTransform(dst.astype(np.float32), src)                     # output -> input
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    den = hinv[2, 0] * xs + hinv[2, 1] * ys + hinv[2, 2]
    mx = (hinv[0, 0] * xs + hinv[0, 1] * ys + hinv[0, 2]) / den
    my = (hinv[1, 0] * xs + hinv[1, 1] * ys + hinv[1, 2]) / den
    if cfg["elastic"] > 0:
        gh, gw = h // AUG_GRID + 2, w // AUG_GRID + 2
        field = [cv2.resize(rng.normal(0, cfg["elastic"], (gh, gw)).astype(np.float32), (w, h),
                            interpolation=cv2.INTER_CUBIC) for _ in range(2)]
        mx, my = mx + field[0], my + field[1]
    return mx.astype(np.float32), my.astype(np.float32)


def apply_augment(g: np.ndarray, cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """G warped by one draw of the package (warp_maps), the same shape and dtype (grey or several channels); G itself
    when the draw leaves it alone. G is not changed in place."""
    maps = warp_maps(g.shape[0], g.shape[1], cfg, rng)
    if maps is None:
        return g
    return cv2.remap(g, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def augment_record(cfg: dict[str, Any]) -> dict[str, Any]:
    """meta.json "augment" (I-423): the parsed setting, where the warp runs and its generator."""
    return {**{k: cfg[k] for k in AUG_KEYS}, "spec": cfg["spec"], "elastic_grid_px": AUG_GRID,
            "order": "after augment_geom (scale jitter, rotation), before augment_photo",
            "rng": "facectc.augment_rng per loader process (no other draw changes)"}


# ---- the <nl>-filler collapse (IDEAS I-243, FINDINGS §86 item 87) -------------------------------------------------
# A face model must learn one filler class for the ~98% of frames that carry no sign. CTC's filler is blank, but <nl>
# is in every face's target several times, so early in training it competes with blank for that role; some seeds of
# the Ur III recipe (ur3-face-10d2, 11d2: seed 208) end epoch 1 with <nl> the argmax on 94% of val frames and never
# recover (val SER .89 against .34). BLANK_INIT=prior starts the race decided; the guard stops a run that lost it.

BLANK_INITS = ("prior", "none")   # what BLANK_INIT may be set to ("none": as nn.Linear initialises it)
# The rule for an UNSET BLANK_INIT (resolve_blank_init). "none": the output layer as nn.Linear initialises it, the
# default today and before I-243. "prior_if_fresh": prior for a fresh head (no face_init_dir), none for a continuation
# of trained heads. NOT FLIPPED (FINDINGS §86 item 102, rule-7 review 2026-11-28): the init is adopted per job, by an
# explicit BLANK_INIT=prior in new fresh-head chains with controls trained the same way, as channels_last was (§86
# item 93). A flip waits on (a) a registry field for an ancestor's blank_init that reg.py diff compares, (b)
# from-scratch evidence, (c) an epoch-1 val SER ceiling in the collapse guard (under prior the blank test passes by
# construction), (d) the ~12 test edits the review listed. HOW TO FLIP THE DEFAULT then: change the line below to BLANK_INIT_DEFAULT = "prior_if_fresh" and update the pinned value in
# tests/recog/test_collapse_guard.py. Every model records its effective setting (meta.json "blank_init", recipe
# "blank_init"; the registry's recipe field blank_init), so models trained after the flip differ from earlier controls
# visibly (reg.py diff fails unless blank_init is allowed); a job comparing against pre-flip controls sets
# BLANK_INIT=none explicitly.
BLANK_INIT_DEFAULT = "none"
BLANK_INIT_DEFAULTS = ("none", "prior_if_fresh")
GUARD_MIN_BLANK = 0.8    # healthy models: blank .984-.995 of val frames (final; Ur III epoch 1 .991); collapsed .06
GUARD_MAX_NL = 0.1       # healthy: <nl> .001-.004; collapsed .94


def parse_blank_init(v: str | None) -> str | None:
    """BLANK_INIT (I-243): None when unset (resolve_blank_init applies BLANK_INIT_DEFAULT), else "prior" or "none" as
    set; anything else stops."""
    if v is None:
        return None
    if v not in BLANK_INITS:
        raise ConfigError(subject=f"BLANK_INIT={v!r}", reason=f"expected {' or '.join(BLANK_INITS)} (or unset)",
                          setting="BLANK_INIT")
    return v


def resolve_blank_init(v: str | None, face_init: bool, default: str | None = None) -> str:
    """The effective blank init of a run, "prior" or "none" (I-243): an explicit BLANK_INIT (parse_blank_init) as set,
    prior with a face_init_dir stopping (the init is for fresh output heads, not trained ones); unset, the rule
    `default` (BLANK_INIT_DEFAULT when None): "none", or "prior_if_fresh" (prior without a face_init_dir, none with
    one). Any other default stops."""
    if v == "prior" and face_init:
        raise ConfigError(reason="BLANK_INIT initialises fresh output heads: a face_init_dir continues trained ones",
                          setting="BLANK_INIT")
    if v is not None:
        return v
    d = BLANK_INIT_DEFAULT if default is None else default
    if d not in BLANK_INIT_DEFAULTS:
        raise ConfigError(subject=f"BLANK_INIT_DEFAULT={d!r}", reason=f"expected {' or '.join(BLANK_INIT_DEFAULTS)}",
                          setting="BLANK_INIT_DEFAULT")
    return "prior" if d == "prior_if_fresh" and not face_init else "none"


def blank_frame_share(rows: list[dict[str, Any]]) -> float:
    """The expected share of blank frames in rows: 1 - (target labels, <nl> included) / (CTC frames), the frames of a
    face being its FaceCTC grid (h // 16) x (w // 4) at the stored size (the training scale jitter averages ~1)."""
    labels = sum(len(r["signs"]) for r in rows)
    frames = sum(max(1, r["h"] // 16) * max(1, r["w"] // 4) for r in rows)
    if not frames or labels >= frames:
        raise CuneiformError(subject="BLANK_INIT=prior", reason=f"{labels} target labels in {frames} frames: no blank "
                                                                "share to start from")
    return 1 - labels / frames


@torch.no_grad()
def init_blank_bias(fc: nn.Linear | nn.Conv2d, p_blank: float) -> float:
    """Set the blank's (class 0) output bias so that, with zero input to the layer, softmax gives blank probability
    p_blank: b_0 = log(p / (1 - p)) + logsumexp(b_1 .. b_V-1). The non-blank biases and every weight stay as
    initialised (no random draw: training's random streams are unchanged). The prior-probability initialisation of
    Lin et al. 2017 (focal loss / RetinaNet, arXiv 1708.02002: the rare-class logit's bias set so the first outputs
    match the class prior), applied to CTC's frame prior: blank dominates CTC posteriors once trained (Zeyer et al.
    2021, arXiv 2105.14849, "Why does CTC result in peaky behavior?"), and with this start blank already holds the
    filler role <nl> could otherwise take. Returns b_0."""
    if not 0 < p_blank < 1:
        raise CheckFailedError(subject="BLANK_INIT", reason=f"blank share {p_blank} is not in (0, 1)", check="invariant")
    if fc.bias is None:
        raise ValueError("blank prior needs a bias")
    b0 = float(np.log(p_blank / (1 - p_blank)) + torch.logsumexp(fc.bias[1:].float(), 0).item())
    fc.bias[0] = b0
    return b0


def parse_collapse_guard(v: str | None) -> bool:
    """COLLAPSE_GUARD (I-243): on unless set to 0; 1 is on. Anything else stops."""
    if v not in (None, "0", "1"):
        raise ConfigError(subject=f"COLLAPSE_GUARD={v!r}", reason="expected 0 (off) or 1 (on, the default)",
                          setting="COLLAPSE_GUARD")
    return v != "0"


def argmax_counts(y: torch.Tensor, lens: Sequence[int], nl: int) -> tuple[int, int, int]:
    """(blank argmax frames, <nl> argmax frames, valid frames) of a batch of logits B,T,V (padding frames left out)."""
    b = n = t = 0
    for i, L in enumerate(lens):
        a = y[i, :L].argmax(-1)
        b += int((a == 0).sum()); n += int((a == nl).sum()); t += int(L)
    return b, n, t


def collapse_problem(blank: float, nl: float) -> str | None:
    """Why the epoch-1 argmax shares mean a collapsed run (blank below GUARD_MIN_BLANK or <nl> above GUARD_MAX_NL),
    or None."""
    bad = ([f"blank {blank:.3f} < {GUARD_MIN_BLANK}"] if blank < GUARD_MIN_BLANK else []) + \
        ([f"<nl> {nl:.3f} > {GUARD_MAX_NL}"] if nl > GUARD_MAX_NL else [])
    return "; ".join(bad) or None


def batch(imgs: list[np.ndarray]) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """face_arrays.batch as a torch tensor (training and the studies; the reader calls face_arrays.batch)."""
    x, sizes = FA.batch(imgs)
    return torch.from_numpy(x), sizes


@overload
def decode_lines(logits: torch.Tensor | np.ndarray, length: int, itos: list[str],
                 with_t: Literal[False] = ...) -> list[list[tuple[str, float]]]: ...
@overload
def decode_lines(logits: torch.Tensor | np.ndarray, length: int, itos: list[str],
                 with_t: Literal[True]) -> list[list[tuple[str, float, int]]]: ...
def decode_lines(logits: torch.Tensor | np.ndarray, length: int, itos: list[str],
                 with_t: bool = False) -> list[list[tuple[str, float]]] | list[list[tuple[str, float, int]]]:
    """face_arrays.decode_lines of a torch tensor (moved to the CPU as float32) or a numpy array: one greedy decode
    for every caller."""
    if isinstance(logits, torch.Tensor):
        logits = logits[:length].detach().float().cpu().numpy()
    return FA.decode_lines(logits, length, itos, with_t=with_t)


def model_arch(mdir: str | Path) -> dict[str, Any]:
    """FaceCTC capacity keyword arguments of a model dir: arch.json's ARCH_DEFAULT keys (all of them, written by
    train_face.py's FACE_ARCH while I-085 ran), or {} when arch.json holds none of them (every model before I-085: the defaults). A
    partial set stops: arch.json is written whole or not at all. An input other than grey (I-041's chroma stem, INPUT)
    stops: its model code was removed (I-632, notebook/REMOVED.md names the last commit that reads it)."""
    f = Path(mdir) / "arch.json"
    a = ODF.ModelArch.of(mdir)
    if a.get("input") not in (None, "grey"):
        raise ConfigError(subject=str(f), reason=f"input {a.get('input')!r}: the non-grey model input (INPUT, I-041) was "
                                                 "removed (I-632); read or continue this model at the commit "
                                                 "notebook/REMOVED.md names", setting="INPUT")
    got = {k: a[k] for k in ARCH_DEFAULT if k in a}
    if got and set(got) != set(ARCH_DEFAULT):
        raise ConfigError(subject=str(f), reason=f"capacity keys {sorted(got)}; expected all of {list(ARCH_DEFAULT)} "
                                                 "or none")
    return got


def model_encoder(mdir: str | Path) -> str:
    """The encoder a model dir was trained with: arch.json's "encoder", else "cnn" (every model before I-081)."""
    return ODF.ModelArch.of(mdir).get("encoder", "cnn")


def load_model(mdir: str | Path, n_out: int, device: str | torch.device = "cpu",
               prior_handled: bool = False) -> FaceCTC:
    """FaceCTC with the encoder recorded in mdir, weights from mdir/face.pt, in eval mode. A model trained with a
    label prior (CTC_PRIOR, I-194) stops unless the caller does not decode it (prior_handled=True: a study that only
    looks at the raw posteriors, 40c19b8c21:scripts/studies/filler_audit.py): its read path was removed (I-259).
    A model whose vocabulary holds the retired I-537 class stops where its vocab.json is read (vocab.Vocab.load)."""
    if not prior_handled and FA.model_prior(mdir) is not None:
        raise ConfigError(reason=f"{mdir} was trained with a label prior (meta.json ctc_prior, CTC_PRIOR): its read path "
                                 "(face_infer.py FACE_PRIOR) was removed (IDEAS I-259); notebook/REMOVED.md names the "
                                 "last commit that reads it", setting="CTC_PRIOR")
    from cuneiform.reader.convnext_trunk import dir_size                      # I-403: cnxt's size ({} for t and every other encoder)
    net = FaceCTC(n_out, encoder=model_encoder(mdir), **dir_size(mdir), **model_arch(mdir)).to(device)
    net.load_state_dict(torch.load(Path(mdir) / "face.pt", map_location=device))
    return net.eval()

