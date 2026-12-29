"""The eBL sign detector in this project's own Python (IDEAS I-334): eBL's Deformable DETR (Zenodo 17395154; two-stage,
iterative box refinement, ResNet-50, 300 queries, 173 classes) run by Hugging Face transformers'
DeformableDetrForObjectDetection, with no mmdetection and no WSL.

The checkpoint is eBL's mmdetection 3.0.0 state_dict (data/ext/ebl_detr_weights/detr173_slim.pth, the slim copy of
epoch_1000.pth that tools/ext/ebl_detr/slim_ckpt.py writes; SHA-256 pinned below). map_state_dict() names
where every one of its tensors goes; nothing is guessed and nothing is left over:

  mmdet                                         transformers
  backbone.conv1 / bn1                          model.backbone.model.embedder.embedder.convolution / normalization
  backbone.layerS.B.convK / bnK (K = 1, 2, 3)   model.backbone.model.encoder.stages.S-1.layers.B.layer.K-1.*
  backbone.layerS.B.downsample.0 / .1           ... .layers.B.shortcut.convolution / normalization
  neck.convs.L.conv / gn (L = 0, 1, 2)          model.input_proj.L.0 (conv) / .1 (GroupNorm)
  neck.extra_convs.0.conv / gn                  model.input_proj.3.0 / .1 (3x3 stride 2 on the raw C5 map, both)
  level_embed                                   model.level_embed
  encoder.layers.I.self_attn.*                  model.encoder.layers.I.self_attn.* (same four Linear names)
  encoder.layers.I.ffn.layers.0.0 / .1          model.encoder.layers.I.mlp.fc1 / fc2
  encoder.layers.I.norms.0 / .1                 model.encoder.layers.I.self_attn_layer_norm / final_layer_norm
  decoder.layers.I.self_attn.attn.in_proj_*     model.decoder.layers.I.self_attn.q_proj / k_proj / v_proj (rows
                                                0:256 / 256:512 / 512:768 of nn.MultiheadAttention's packed weight)
  decoder.layers.I.self_attn.attn.out_proj      model.decoder.layers.I.self_attn.o_proj
  decoder.layers.I.cross_attn.*                 model.decoder.layers.I.encoder_attn.*
  decoder.layers.I.ffn.layers.0.0 / .1          model.decoder.layers.I.mlp.fc1 / fc2
  decoder.layers.I.norms.0 / .1 / .2            ... self_attn_layer_norm / encoder_attn_layer_norm / final_layer_norm
  memory_trans_fc / memory_trans_norm           model.enc_output / model.enc_output_norm (the two-stage proposals)
  pos_trans_fc / pos_trans_norm                 model.pos_trans / model.pos_trans_norm
  bbox_head.cls_branches.J (J = 0..6)           class_embed.J and model.decoder.class_embed.J (one tensor, two
                                                names: transformers ties them; J = 6 scores the encoder proposals)
  bbox_head.reg_branches.J.0 / .2 / .4          bbox_embed.J.layers.0 / 1 / 2 and model.decoder.bbox_embed.J.*
                                                (J = 0..5 refine the boxes layer by layer, J = 6 the proposals)
  dropped (DROPPED): the 53 BatchNorm num_batches_tracked counters (a training counter, not a weight; frozen BN
  never reads it). Set (CONSTANT): model.input_proj.L.0.bias = 0 for L = 0..3: mmdet's ChannelMapper convs have no
  bias (bias='auto' with a norm layer), transformers' input projections do; a zero bias is the same function.

The architecture is the same computation (checked against the vendored mmdet 3.0.0 source at cuneiform-ocr
281677c9): sine position embedding with normalize=True, offset -0.5, eps 1e-6, temperature 10000, 128 features per
axis, y before x; level embeddings added to it per level; frozen BatchNorm (eps 1e-5) in eval mode; the two-stage
head picks the top 300 encoder proposals by the logit of class 0 (mmdet and transformers alike), embeds them with
the same 128-feature sine of the sigmoid box, and the decoder refines the boxes with reg_branches 0..5 through
inverse_sigmoid (eps 1e-5); post-norm layers, ReLU FFNs; deformable attention through the pure-PyTorch grid_sample
path on every device (as the WSL route forces in mmcv). Differences, none of which changes the function:
nn.MultiheadAttention (packed in_proj) vs separate q/k/v Linears ("eager" attention here); BatchNorm as
x * w/sqrt(v + eps) + (b - m * w/sqrt(v + eps)) vs (x - m)/sqrt(v + eps) * w + b (float rounding only); a batch of
one image is never padded on either side (pad_size_divisor 1), so every mask is all valid.

The test pipeline (mmdet's, reproduced): the image read with PIL and its EXIF orientation applied (RGB); keep-ratio
resize to TEST_SCALE (1333, 800): factor = min(1333 / long side, 800 / short side), new size int(side * factor + .5),
cv2 INTER_LINEAR (mmcv.imrescale); normalised per channel in RGB with mean (123.675, 116.28, 103.53) and std
(58.395, 57.12, 57.375); no padding. Then the head's sigmoid scores over all 300 x 173 (query, class) pairs, the top
max_per_img (300) pairs, boxes cx,cy,w,h -> x1,y1,x2,y2 times the resized image size, clamped to it, divided by the
actual resize factors (new_w / w, new_h / h). The score threshold, the one-label-per-box rule and the record format
are cuneiform.detr_box_file's (format_boxes; the WSL route's own functions, moved), so old and new box files
have one format.

Two engines, one pipeline (IDEAS I-546, cuneiform.engines): Detector runs the network in PyTorch from the checkpoint,
or in onnxruntime from its ONNX export (export_onnx: the dynamo route with export_patch, which makes the image's height
and width symbolic; the class names in the file's metadata). Preprocessing and postprocessing are numpy, shared by
both; the sigmoid of the class logits is the network's own (computed by the engine that ran it), so PyTorch's scores
are as before to the bit. An image whose resized side is under MIN_SIDE is not read by either (SliverError).

No silent fallback (rule 4): a checkpoint with another SHA-256, a key the mapping does not name, a device that is
not usable, stops (DetrHFError / ValueError)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import torch
    from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection

BACKEND = "transformers"            # what every file this backend writes records as "backend"
CKPT_REL = Path("ext") / "ebl_detr_weights" / "detr173_slim.pth"     # under the data root (cuneiform.paths.data_root)
CKPT_SHA256 = "95765e7a23ba3a52cb619158b4c15ac13cab4e38ce6447b8edbaf4efe2cb9ba8"   # = WSL's ~/ebl_detr/model copy
NUM_CLASSES = 173
NUM_QUERIES = 300
TEST_SCALE = (1333, 800)
MEAN_RGB = (123.675, 116.28, 103.53)
STD_RGB = (58.395, 57.12, 57.375)
MAX_PER_IMG = 300
N_DECODER = 6
N_ENCODER = 6
RESNET_DEPTHS = (3, 4, 6, 3)


class DetrHFError(Exception):
    pass


class SliverError(DetrHFError):
    """An image whose resized side is under MIN_SIDE (preprocess): not read, by either engine."""


def ckpt_path(root: Path | str | None = None) -> Path:
    from cuneiform.paths.data_root import data_dir
    return data_dir(root) / CKPT_REL


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hf_config() -> DeformableDetrConfig:
    """The transformers config of eBL's model (the checkpoint's own cfg: DeformableDETR, as_two_stage, with_box_refine,
    num_queries 300, 4 feature levels from ResNet-50 C3-C5 + one extra, 6 + 6 layers, d_model 256, FFN 1024, 8 heads,
    4 points, 173 classes). use_timm_backbone=False: transformers' own ResNet (no timm), stride on the 3x3 conv
    (mmdet style='pytorch')."""
    from transformers import DeformableDetrConfig, ResNetConfig
    # from_dict (cls(**config_dict)): out_features, use_timm_backbone, use_pretrained_backbone, num_labels and
    # attn_implementation are not fields of the configs' typed signatures; transformers 5 takes them through its keyword
    # pass-through (wrap_init_to_accept_kwargs, read in __post_init__), which a dict of parameters states
    bb = ResNetConfig.from_dict(dict(
        embedding_size=64, hidden_sizes=[256, 512, 1024, 2048], depths=list(RESNET_DEPTHS), layer_type="bottleneck",
        hidden_act="relu", downsample_in_first_stage=False, downsample_in_bottleneck=False,
        out_features=["stage2", "stage3", "stage4"]))
    return DeformableDetrConfig.from_dict(dict(
        backbone_config=bb, use_timm_backbone=False, use_pretrained_backbone=False, num_labels=NUM_CLASSES,
        two_stage=True, with_box_refine=True, num_queries=NUM_QUERIES, two_stage_num_proposals=NUM_QUERIES,
        num_feature_levels=4, d_model=256, encoder_layers=N_ENCODER, decoder_layers=N_DECODER,
        encoder_ffn_dim=1024, decoder_ffn_dim=1024, encoder_attention_heads=8, decoder_attention_heads=8,
        encoder_n_points=4, decoder_n_points=4, activation_function="relu", position_embedding_type="sine",
        disable_custom_kernels=True, attn_implementation="eager"))


# ---- the weight mapping ---------------------------------------------------------------------------------------------

DROPPED = re.compile(r"^backbone\..*num_batches_tracked$")       # mmdet keys deliberately not carried over
CONSTANT = {f"model.input_proj.{i}.0.bias": 0.0 for i in range(4)}   # transformers keys set, not mapped


def _rules() -> list[tuple[re.Pattern[str], Any]]:
    """(mmdet regex, [transformers templates]) in order; a template may use the groups; a callable splits."""
    R = []
    bb = "model.backbone.model."
    R.append((r"backbone\.conv1\.weight", [bb + "embedder.embedder.convolution.weight"]))
    R.append((r"backbone\.bn1\.(weight|bias|running_mean|running_var)", [bb + "embedder.embedder.normalization.{0}"]))
    R.append((r"backbone\.layer(\d)\.(\d+)\.conv(\d)\.weight", [bb + "encoder.stages.{S}.layers.{1}.layer.{K}.convolution.weight"]))
    R.append((r"backbone\.layer(\d)\.(\d+)\.bn(\d)\.(weight|bias|running_mean|running_var)",
              [bb + "encoder.stages.{S}.layers.{1}.layer.{K}.normalization.{3}"]))
    R.append((r"backbone\.layer(\d)\.(\d+)\.downsample\.0\.weight", [bb + "encoder.stages.{S}.layers.{1}.shortcut.convolution.weight"]))
    R.append((r"backbone\.layer(\d)\.(\d+)\.downsample\.1\.(weight|bias|running_mean|running_var)",
              [bb + "encoder.stages.{S}.layers.{1}.shortcut.normalization.{2}"]))
    R.append((r"neck\.convs\.(\d)\.conv\.weight", ["model.input_proj.{0}.0.weight"]))
    R.append((r"neck\.convs\.(\d)\.gn\.(weight|bias)", ["model.input_proj.{0}.1.{1}"]))
    R.append((r"neck\.extra_convs\.0\.conv\.weight", ["model.input_proj.3.0.weight"]))
    R.append((r"neck\.extra_convs\.0\.gn\.(weight|bias)", ["model.input_proj.3.1.{0}"]))
    R.append((r"level_embed", ["model.level_embed"]))
    R.append((r"encoder\.layers\.(\d)\.self_attn\.(sampling_offsets|attention_weights|value_proj|output_proj)\.(weight|bias)",
              ["model.encoder.layers.{0}.self_attn.{1}.{2}"]))
    for side in ("encoder", "decoder"):
        R.append((side + r"\.layers\.(\d)\.ffn\.layers\.0\.0\.(weight|bias)", [f"model.{side}.layers.{{0}}.mlp.fc1.{{1}}"]))
        R.append((side + r"\.layers\.(\d)\.ffn\.layers\.1\.(weight|bias)", [f"model.{side}.layers.{{0}}.mlp.fc2.{{1}}"]))
    R.append((r"encoder\.layers\.(\d)\.norms\.0\.(weight|bias)", ["model.encoder.layers.{0}.self_attn_layer_norm.{1}"]))
    R.append((r"encoder\.layers\.(\d)\.norms\.1\.(weight|bias)", ["model.encoder.layers.{0}.final_layer_norm.{1}"]))
    R.append((r"decoder\.layers\.(\d)\.self_attn\.attn\.in_proj_(weight|bias)", "SPLIT_QKV"))
    R.append((r"decoder\.layers\.(\d)\.self_attn\.attn\.out_proj\.(weight|bias)", ["model.decoder.layers.{0}.self_attn.o_proj.{1}"]))
    R.append((r"decoder\.layers\.(\d)\.cross_attn\.(sampling_offsets|attention_weights|value_proj|output_proj)\.(weight|bias)",
              ["model.decoder.layers.{0}.encoder_attn.{1}.{2}"]))
    R.append((r"decoder\.layers\.(\d)\.norms\.0\.(weight|bias)", ["model.decoder.layers.{0}.self_attn_layer_norm.{1}"]))
    R.append((r"decoder\.layers\.(\d)\.norms\.1\.(weight|bias)", ["model.decoder.layers.{0}.encoder_attn_layer_norm.{1}"]))
    R.append((r"decoder\.layers\.(\d)\.norms\.2\.(weight|bias)", ["model.decoder.layers.{0}.final_layer_norm.{1}"]))
    R.append((r"memory_trans_fc\.(weight|bias)", ["model.enc_output.{0}"]))
    R.append((r"memory_trans_norm\.(weight|bias)", ["model.enc_output_norm.{0}"]))
    R.append((r"pos_trans_fc\.(weight|bias)", ["model.pos_trans.{0}"]))
    R.append((r"pos_trans_norm\.(weight|bias)", ["model.pos_trans_norm.{0}"]))
    R.append((r"bbox_head\.cls_branches\.(\d)\.(weight|bias)", ["class_embed.{0}.{1}", "model.decoder.class_embed.{0}.{1}"]))
    R.append((r"bbox_head\.reg_branches\.(\d)\.([024])\.(weight|bias)",
              ["bbox_embed.{0}.layers.{L}.{2}", "model.decoder.bbox_embed.{0}.layers.{L}.{2}"]))
    return [(re.compile(rx + "$"), t) for rx, t in R]


RULES = _rules()


def map_state_dict(mm: dict[str, torch.Tensor]) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """(transformers state_dict, {mmdet key: [transformers keys]}) for eBL's mmdet state_dict MM. Every key of MM is
    mapped by exactly one rule or is DROPPED; one that is neither stops (DetrHFError). CONSTANT is not added here:
    load_model sets it (and checks that it is the only thing the mapping leaves unset)."""
    out, where = {}, {}
    for k, v in mm.items():
        if DROPPED.match(k):
            where[k] = []
            continue
        hits = [(m, t) for rx, t in RULES if (m := rx.match(k))]
        if len(hits) != 1:
            raise DetrHFError(f"checkpoint key {k}: {'no' if not hits else len(hits)} mapping rules")
        m, tmpl = hits[0]
        g = m.groups()
        if tmpl == "SPLIT_QKV":
            d = v.shape[0] // 3
            names = [f"model.decoder.layers.{g[0]}.self_attn.{p}_proj.{g[1]}" for p in ("q", "k", "v")]
            for i, n in enumerate(names):
                out[n] = v[i * d:(i + 1) * d].clone()
            where[k] = names
            continue
        extra = {}
        if k.startswith("backbone.layer"):
            extra["S"] = int(g[0]) - 1
            if ".conv" in k or ".bn" in k:
                extra["K"] = int(g[2]) - 1
        if k.startswith("bbox_head.reg_branches"):
            extra["L"] = int(g[1]) // 2
        names = [t.format(*g, **extra) for t in tmpl]
        for n in names:
            if n in out:
                raise DetrHFError(f"{n} mapped twice (second from {k})")
            out[n] = v
        where[k] = names
    return out, where


def load_model(ckpt: Path | None = None, device: str = "cpu", check_sha: bool = True
               ) -> tuple[DeformableDetrForObjectDetection, list[str], dict[str, Any]]:
    """(the transformers model in eval mode on DEVICE, the 173 class names from the checkpoint meta, info). The
    checkpoint's SHA-256 must be CKPT_SHA256 (check_sha=False only for a test's synthetic checkpoint). Every model
    tensor is set from the checkpoint or CONSTANT, and compared after loading (a tied pair holds one tensor)."""
    ckpt = Path(ckpt) if ckpt is not None else ckpt_path()
    if not ckpt.is_file():
        raise DetrHFError(f"{ckpt} missing: the eBL checkpoint (EBL_DETR_SETUP.md; IDEAS I-334)")
    digest = sha256(ckpt) if check_sha else None
    if check_sha and digest != CKPT_SHA256:
        raise DetrHFError(f"{ckpt}: SHA-256 {digest}, expected {CKPT_SHA256}")
    import torch
    from transformers import DeformableDetrForObjectDetection
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    classes = list(ck["meta"]["dataset_meta"]["classes"])
    if len(classes) != NUM_CLASSES:
        raise DetrHFError(f"{ckpt}: {len(classes)} classes, expected {NUM_CLASSES}")
    mapped, where = map_state_dict(ck["state_dict"])
    model = DeformableDetrForObjectDetection(hf_config())
    want = model.state_dict()
    for k, v in CONSTANT.items():
        mapped[k] = torch.full_like(want[k], v)
    missing, extra = sorted(set(want) - set(mapped)), sorted(set(mapped) - set(want))
    if missing or extra:
        raise DetrHFError(f"mapping incomplete: {len(missing)} model keys unset {missing[:5]}, "
                          f"{len(extra)} mapped keys the model lacks {extra[:5]}")
    for k, v in mapped.items():
        if tuple(want[k].shape) != tuple(v.shape):
            raise DetrHFError(f"{k}: shape {tuple(v.shape)} from the checkpoint, the model has {tuple(want[k].shape)}")
    model.load_state_dict(mapped, strict=True)
    got = model.state_dict()
    bad = [k for k, v in mapped.items() if not torch.equal(got[k], v.to(got[k].dtype))]
    if bad:
        raise DetrHFError(f"{len(bad)} tensors differ after loading (tied weights?): {bad[:5]}")
    model.eval().to(device)
    info = {"checkpoint": ckpt.as_posix(), "checkpoint_sha256": digest, "mapped": len(where),
            "dropped": sum(1 for v in where.values() if not v), "constant": sorted(CONSTANT)}
    return model, classes, info


# ---- mmdet's test pipeline (numpy, both engines) ------------------------------------------------------------------

MIN_SIDE = 65      # the smallest resized side the exported graph takes (its dynamic range, export_onnx); I-546: 4
#                    of the 215,793 detector files on disk (2026-12-11) were such slivers (37-55 px), all with 0 boxes


def rescale_size(w: int, h: int, scale: Sequence[int] = TEST_SCALE) -> tuple[int, int]:
    """mmcv.rescale_size for a (long, short) scale with keep_ratio: (new_w, new_h)."""
    f = min(max(scale) / max(h, w), min(scale) / min(h, w))
    return int(w * float(f) + 0.5), int(h * float(f) + 0.5)


def preprocess(rgb: np.ndarray, scale: Sequence[int] = TEST_SCALE
               ) -> tuple[np.ndarray, tuple[int, int], tuple[float, float]]:
    """(the 1x3xHxW float32 array, (new_h, new_w), (w_scale, h_scale)) for an RGB uint8 HxWx3 array: mmdet's Resize
    (keep_ratio, cv2 INTER_LINEAR) and DetDataPreprocessor (RGB mean/std, no padding). A resized side under MIN_SIDE
    raises SliverError: the exported graph does not take it, and the PyTorch engine reads what the ONNX one reads
    (scripts/ext/ebl_detr_hf.py writes such an image's file with no boxes and the reason, "not_read")."""
    import cv2
    import numpy as np
    h, w = rgb.shape[:2]
    nw, nh = rescale_size(w, h, scale)
    if min(nw, nh) < MIN_SIDE:
        raise SliverError(f"an image of {w} x {h} px resizes to {nw} x {nh}: a side under {MIN_SIDE} px (a sliver, "
                          "not a face) is not read")
    img = cv2.resize(np.ascontiguousarray(rgb), (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = np.ascontiguousarray(img.transpose(2, 0, 1)).astype(np.float32)
    x = (x - np.asarray(MEAN_RGB, np.float32).reshape(3, 1, 1)) / np.asarray(STD_RGB, np.float32).reshape(3, 1, 1)
    return x[None], (nh, nw), (nw / w, nh / h)


def postprocess(scores: np.ndarray, boxes: np.ndarray, img_hw: tuple[int, int], scale_factor: tuple[float, float],
                max_per_img: int = MAX_PER_IMG) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mmdet DETRHead._predict_by_feat_single with a sigmoid classifier, for one image: (xyxy boxes in the input image,
    scores, labels), the top MAX_PER_IMG (query, class) pairs by score (ties in index order). SCORES (Q, C) the
    sigmoid of the class logits, as the engine computed it (Detector.raw: the sigmoid is the network's, so the PyTorch
    engine's scores are its own to the bit); BOXES (Q, 4) cx,cy,w,h normalised to the resized image IMG_HW (h, w);
    SCALE_FACTOR (w_scale, h_scale). float32 numpy."""
    import numpy as np
    nc = scores.shape[-1]
    flat = scores.reshape(-1)
    idx = np.argsort(-flat, kind="stable")[:max_per_img]
    top = flat[idx]
    labels = idx % nc
    b = boxes.astype(np.float32)[idx // nc]
    cx, cy, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    half = np.float32(0.5)
    xyxy = np.stack([cx - half * bw, cy - half * bh, cx + half * bw, cy + half * bh], -1)
    h, w = img_hw
    xyxy[:, 0::2] = np.clip(xyxy[:, 0::2] * np.float32(w), 0, w)
    xyxy[:, 1::2] = np.clip(xyxy[:, 1::2] * np.float32(h), 0, h)
    xyxy /= np.tile(np.asarray(scale_factor, np.float32), 2)
    return xyxy, top, labels


def load_rgb(path: Path | str) -> np.ndarray:
    """The image as the WSL route reads it (PIL, EXIF orientation applied, RGB uint8)."""
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


# ---- the ONNX export (IDEAS I-546) ----------------------------------------------------------------------------------

NETWORK = "ebl-detr173"            # the ONNX file's network (cuneiform.engines.NETWORK_KEY)
CLASSES_KEY = "cuneiform.classes"  # its metadata entry holding the 173 class names (the checkpoint's meta), as JSON
MAX_SIDE = 4096
OUTPUTS = ("logits", "pred_boxes", "scores")


class _ExportTorch:
    """torch as transformers' modeling_deformable_detr sees it while export_patch is on: every name forwarded, except
    two calls that turn the image's symbolic height and width into constants under torch.export (found with
    TORCH_LOGS=+dynamic, I-546 step 1):
      as_tensor(spatial_shapes_list)   -> a stack of scalar_tensor per (height, width)
      linspace(s, s + n - 1, n)        -> arange(n) + s, for s in {0, 0.5} (the only calls: reference points and
                                          two-stage proposals); the same values exactly (step 1.0, every value an
                                          integer or half-integer, exact in float32), checked against torch.linspace
                                          whenever n is a concrete int.
    Any other call shape stops (no silent fallback)."""

    def __init__(self, torch_mod: Any) -> None:
        self._t = torch_mod

    def __getattr__(self, name: str) -> Any:
        return getattr(self._t, name)

    def as_tensor(self, data: Any, dtype: Any = None, device: Any = None) -> Any:
        t = self._t
        if not (isinstance(data, list) and data and all(isinstance(d, tuple) and len(d) == 2 for d in data)):
            raise TypeError(f"export patch: as_tensor of {type(data).__name__}, expected spatial_shapes_list")
        return t.stack([t.stack([t.scalar_tensor(v, dtype=dtype, device=device) for v in hw]) for hw in data])

    def linspace(self, start: Any, end: Any, steps: Any, dtype: Any = None, device: Any = None) -> Any:
        t = self._t
        if start not in (0, 0.5):
            raise ValueError(f"export patch: linspace from {start}")
        out = t.arange(steps, dtype=dtype, device=device) + start
        if isinstance(steps, int) and (
                end != start + steps - 1 or not t.equal(out, t.linspace(start, end, steps, dtype=dtype, device=device))):
            raise ValueError(f"export patch: linspace({start}, {end}, {steps}) is not arange + start")
        return out


def _div_floor_nonneg(x: Any, y: Any) -> Any:
    """torch._meta_registrations.div_rtn for the pooling output size (x >= 0, y > 0 there), without its `r != 0`
    branch: that branch is a no-op for those signs but adds the guard ((h - 1) // 2) % 2 != 0 on the image height
    and width (the ResNet stem's max pool), which export cannot keep for every size."""
    if isinstance(x, int) and isinstance(y, int) and (x < 0 or y <= 0):
        raise ValueError(f"export patch: div_rtn({x}, {y}) outside x >= 0, y > 0")
    return x // y


class export_patch:  # noqa: N801  (a context manager, used as `with export_patch():`)
    """While on, transformers' Deformable DETR modeling module sees _ExportTorch instead of torch, and torch's meta
    pooling shape uses _div_floor_nonneg. The patched model computes what the plain one does, bit for bit (I-546
    step 1 on real crops; tests/recog/test_detr_onnx.py on a small model)."""

    def __enter__(self) -> None:
        import torch
        import torch._meta_registrations as MR
        from transformers.models.deformable_detr import modeling_deformable_detr as MD
        self.md, self.orig, self.mr, self.orig_div = MD, MD.torch, MR, MR.div_rtn
        setattr(MD, "torch", _ExportTorch(torch))  # noqa: B010  (a module attribute swapped on purpose)
        setattr(MR, "div_rtn", _div_floor_nonneg)  # noqa: B010

    def __exit__(self, *exc: object) -> None:
        setattr(self.md, "torch", self.orig)  # noqa: B010
        setattr(self.mr, "div_rtn", self.orig_div)  # noqa: B010


def raw_outputs(model: Any) -> Any:
    """MODEL (DeformableDetrForObjectDetection) as a module of tensors only: x -> (logits (1, Q, C), pred_boxes
    (1, Q, 4) cx,cy,w,h, scores (1, Q, C) = sigmoid(logits)), what the ONNX file computes."""
    import torch

    class Raw(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            o = self.m(pixel_values=x)
            return o.logits, o.pred_boxes, o.logits.sigmoid()

    return Raw(model).eval()


EXPORT_SIZES = ((800, 608), (517, 800))     # the export's example input (h, w), then the sizes it is checked at


def export_onnx(model: Any, classes: list[str], source: Path | str, path: Path | str,
                sizes: Sequence[tuple[int, int]] = EXPORT_SIZES) -> dict[str, Any]:
    """The detector MODEL (loaded from the weights file SOURCE) as an ONNX file at PATH (cuneiform.engines.export, the
    dynamo route with export_patch): input pixel_values (1, 3, h, w) with h and w dynamic over MIN_SIDE..MAX_SIDE,
    exported at SIZES[0] and checked to run at the others; outputs OUTPUTS; CLASSES in its metadata, so a reader with
    the ONNX engine needs neither the checkpoint nor PyTorch. Returns the export record."""
    import torch

    from cuneiform import engines as EN
    hh, ww = torch.export.Dim("h", min=MIN_SIDE, max=MAX_SIDE), torch.export.Dim("w", min=MIN_SIDE, max=MAX_SIDE)
    xs = [(torch.randn(1, 3, *hw),) for hw in sizes]
    g = EN.Graph(raw_outputs(model), xs[0], {"x": {2: hh, 3: ww}}, ["pixel_values"], OUTPUTS, NETWORK, "dynamo",
                 check=xs[1:], props={CLASSES_KEY: json.dumps(classes)}, patch=export_patch)
    return EN.export(g, path, source)


def _bounded_attention(model: Any, block: int = 1024) -> None:
    """Bound the 2x CPU detector's temporary tensors without resizing the input.

    Deformable attention samples the full feature maps independently at each query.
    Keep the original sampling and reduction over all levels and points for each query.
    Only partition the query axis. This applies to this instance, never to an export.
    """
    import torch
    from transformers.models.deformable_detr.modeling_deformable_detr import MultiScaleDeformableAttention

    def bounded(original: Any) -> Any:
        def forward(*args: Any) -> Any:
            # Transformers passes four shared feature-map inputs followed by these three arguments.
            sampling_locations, attention_weights, step = args[4:]
            if sampling_locations.shape[1] <= block:
                return original(*args)
            pairs = zip(sampling_locations.split(block, 1), attention_weights.split(block, 1), strict=True)
            return torch.cat([original(*args[:4], loc, weight, step)
                              for loc, weight in pairs], dim=1).contiguous()
        return forward

    for layer in model.modules():
        if isinstance(layer, MultiScaleDeformableAttention):
            layer.forward = bounded(layer.forward)


class Detector:
    """The network loaded once; detect(rgb) -> (xyxy, scores, labels) as numpy, in the input array's pixels. The
    torch engine (Detector(...)): the checkpoint (CKPT) through transformers on DEVICE; the onnx engine
    (Detector.from_onnx): an ONNX file through onnxruntime on the CPU, its class names from the file. Both engines
    share preprocess and postprocess. info["engine"] records which ran (cuneiform.engines.record for onnx)."""
    sess: Any                                   # the onnx engine's onnxruntime session (from_onnx)

    def __init__(self, device: str = "cpu", strict_fp32: bool = False, test_scale: Sequence[int] = TEST_SCALE,
                 max_per_img: int = MAX_PER_IMG, ckpt: Path | None = None, check_sha: bool = True) -> None:
        if device != "cpu" and not re.fullmatch(r"cuda(:\d+)?", device):
            raise ValueError(f"device {device!r}: cpu, cuda or cuda:N")
        self.device, self.test_scale, self.max_per_img = device, tuple(test_scale), max_per_img
        self.engine = "torch"
        import torch
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise DetrHFError("cuda asked for and torch sees no CUDA device (no fallback to cpu)")
            torch.backends.cudnn.allow_tf32 = not strict_fp32
            torch.backends.cuda.matmul.allow_tf32 = False
        elif strict_fp32:
            raise ValueError("strict_fp32 is for cuda (the CPU path is fp32 already)")
        self.precision = "fp32" if device == "cpu" or strict_fp32 else "fp32+tf32conv"
        self.model, self.classes, self.info = load_model(ckpt, device, check_sha=check_sha)
        if device == "cpu" and max(self.test_scale) > max(TEST_SCALE):
            _bounded_attention(self.model)
        self.info["engine"] = "torch"
        got = next(self.model.parameters()).device
        if got.type != device.split(":")[0]:
            raise DetrHFError(f"the model is on {got}, not {device}")

    @classmethod
    def from_onnx(cls, onnx: Path | str, cpu: Any, test_scale: Sequence[int] = TEST_SCALE,
                  max_per_img: int = MAX_PER_IMG) -> Detector:
        """The onnx engine: the ONNX file ONNX (export_onnx) run by onnxruntime with CPU (cuneiform.engines.CPU); a
        missing file or one of another network stops (engines.EngineError)."""
        from cuneiform import engines as EN
        self = cls.__new__(cls)
        self.device, self.test_scale, self.max_per_img = "cpu", tuple(test_scale), max_per_img
        self.engine, self.precision = "onnx", "fp32"
        self.sess = EN.session(onnx, cpu)
        self.classes = json.loads(EN.check_source(self.sess, onnx, NETWORK, None)[CLASSES_KEY])
        self.info = EN.record(onnx, self.sess)
        return self

    def raw(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The network's (logits (Q, C), pred_boxes (Q, 4), scores (Q, C)) of one preprocessed image X (1, 3, h, w),
        float32 numpy; the scores are the engine's own sigmoid of the logits (on the model's device for PyTorch)."""
        if self.engine == "onnx":
            lg, bx, sc = self.sess.run(list(OUTPUTS), {"pixel_values": x})
            return lg[0], bx[0], sc[0]
        import torch
        with torch.inference_mode():
            out = self.model(pixel_values=torch.from_numpy(x).to(self.device))
            lg = out.logits[0].float()
            return lg.cpu().numpy(), out.pred_boxes[0].float().cpu().numpy(), lg.sigmoid().cpu().numpy()

    def detect(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, hw, sf = preprocess(rgb, self.test_scale)
        _, boxes, scores = self.raw(x)
        return postprocess(scores, boxes, hw, sf, self.max_per_img)
