"""A pretrained ConvNeXt-T trunk for FaceCTC (IDEAS I-081, reopened 2026-12-01): encoder "cnxt".

What it is. ConvNeXt-T (Liu et al. 2022, "A ConvNet for the 2020s", arXiv 2201.03545) cut after its third stage, so it
ends at 384 channels and height / 16, then a channels-first LayerNorm and a 1x1 convolution to FaceCTC's 4w = 256
channels: the grid and width of the line-CRNN trunk, so FaceCTC's heads (hrnn, vrnn, fc) continue unchanged and every
reader (flatten_cells, decode_lines' row / column mapping, FaceCTC.grid) is as for "cnn".

The grid (H/16 x W/4). ConvNeXt's 4x4 stem already gives H/4 x W/4. Its two later downsamplings (2x2 convolutions of
stride 2) keep stride 2 in height and stride 1 in width, and every later width tap is dilated by the width stride the
pretrained network had there (the atrous trick of DeepLab, Chen et al. 2017): stage 2's 7x7 depthwise convolutions and
the third downsampling dilate width by 2, stage 3's by 4. So each output column is the pretrained network's own
feature computed at a 4-px shift of the input: the receptive fields are the pretrained ones (not the tall, narrow
fields a plain height-only stride gives, as the R50 trunk of r50face has), and the columns 0, 4, 8, ... are exactly what
the pretrained ConvNeXt computes at its native H/16 x W/16 (tests/recog/test_cnxface.py checks it against a native
re-implementation). Cost: about the CNN trunk's multiply-adds per cell (stage 3 runs at 4x its native positions).

Why ConvNeXt V1 and not V2 or a ViT. Every ConvNeXt V1 operation is local (depthwise convolution, a per-position
LayerNorm and MLP), so a cell's features depend only on its receptive field, as with the CNN trunk: training (faces
padded together in a batch) and reading (face_infer reads one face at a time) see the same features. ConvNeXt V2's
GRN and a ViT's global attention mix every position of the padded image, so the same face would read differently
in and out of a batch. A ViT's 14-16 px patches are also far coarser than the 4-px columns CTC needs.

Grey input. The stem's RGB filters are folded into one grey filter exactly: on FaceCTC's input x = (g - .5) / .25 (g
the grey value in [0, 1], facectc.batch) the folded stem computes what the pretrained stem computes on the grey image
copied to three channels and normalised with ImageNet's per-channel mean and std (fold_grey_stem).

Weights. ENCODER_INIT (train_face.py) names the checkpoint; by default WEIGHTS (the official ImageNet-22k ConvNeXt-T,
checked by its SHA-256). load_pretrained takes its downsample_layers 0-2 and stages 0-2 (the fourth stage, the final
norm and the 22k-class head are not used); the 1x1 projection and its norm are new. LR: the pretrained part trains at
ENCODER_LR x LR_SCALE (pretrained_params), the projection at the heads' rate (train_face.py).

Memory. Training checkpoints each ConvNeXt block (torch.utils.checkpoint, non-reentrant): a block's activations are
recomputed in the backward pass instead of being kept, at about one more forward pass of the trunk. Numerically the
same function (no randomness in a block: stochastic depth is off). batch_memory.py measures the factor with it.

Which kernel runs the depthwise convolutions (DW_KERNEL; the I-081 profile, 2026-12-02). The first stage-1 run
(mp-face-20) trained at ~2 s/step, not the predicted 0.18, and its process grew to 41 GB of host memory, while the same
data on the cnn trunk ran at 0.12 s/step. Training pads every batch to its own size, so nearly every step is a new
input shape. PyTorch sends a depthwise convolution whose input or weight is channels_last to cuDNN, and cuDNN 9.19
(torch 2.11) spends 0.3-1.9 s of host time per new shape on each 7x7 depthwise convolution (forward and backward;
dilated or not, bf16 or fp32) and keeps the plans (PyTorch caches up to 10,000): measured on the GPU per convolution,
against 2-9 ms for the stem, the downsamplings, the projection and the cnn trunk's 3x3 convolutions, and 3 ms for the
same depthwise convolution on PyTorch's own CUDA depthwise kernel, which needs no plan (its step at a repeated shape is
also as fast or faster: 3.1 ms against cuDNN's 1.9-29 ms). DW_KERNEL:
  "native": the depthwise convolutions on NCHW-contiguous input and weight, so PyTorch runs its own kernel. The
            weight needs nchw_weight: after train_face's net.to(channels_last) its strides read as channels_last even
            though .contiguous() leaves it alone, which sends the convolution back to cuDNN (a first try of this mode
            on the GPU ran at 2.8 s/step for that reason);
  "cudnn":  as nn.Conv2d on the channels_last tensors, the first run's form (kept for encoder_shape_probe.py).
The same function (tests/recog/test_cnxface.py: equal to rounding, forward and every gradient); the weights and face.pt keys
are the same in both. python -m cuneiform.encoder_shape_probe measures both on the GPU with a new shape every step.

Sizes (IDEAS I-403, the encoder capacity probe; train_face ENCODER_SIZE, default t). SIZES holds each size's first
three stages and its official ImageNet-22k checkpoint (facebookresearch/ConvNeXt, dl.fbaipublicfiles.com/convnext/,
each pinned by SHA-256 and size): t ConvNeXt-T (96 / 192 / 384 channels, 3 / 3 / 9 blocks), s ConvNeXt-S (the same
channels, 3 / 3 / 27 blocks: stage 3 three times as deep), b ConvNeXt-B (128 / 256 / 512, 3 / 3 / 27). Every size
uses the same grid, atrous dilations, grey stem, projection to the heads' channels, checkpointing and LRs; only the
stages' widths and depths and the weights file differ. A model dir records a size other than t in arch.json
("encoder_size"; facectc.load_model builds it); t's files are as before I-403. DIMS, DEPTHS and WEIGHTS are t's.

Other inits (IDEAS I-406, the encoder init probe). INITS holds pretrained checkpoints of a size other than its official
ImageNet-22k file, each pinned by SHA-256 and named by its path: ENCODER_INIT=data/<its path> loads it (load_pretrained
and pinned_sha recognise the path; an INITS file is always checked by its SHA-256 and its config.json). dinov3-t: Meta's
DINOv3 ConvNeXt-T (pretrained on the LVD-1689M web images, the DINOv3 README; Hugging Face facebook/dinov3-convnext-tiny-pretrain-lvd1689m, in
transformers' DINOv3ConvNext key layout). Its block is ConvNeXt V1's exactly (transformers' modeling_dinov3_convnext,
5.24.1: 7x7 depthwise convolution, channels-last LayerNorm eps 1e-6, Linear 4x, exact GELU, Linear, a per-channel
layer scale named gamma, residual; no GRN; the stem a 4x4 stride-4 convolution then a channels-first LayerNorm, each
later downsampling a channels-first LayerNorm then a 2x2 stride-2 convolution), so it is a weights-only swap:
hf_dinov3_to_official renames every tensor to the official names one to one (dinov3_to_trunk checks that stages 0-2
are each read exactly once and only the fourth stage and the final norm are left over), and the stem is folded to grey
with the init's own input normalisation (Init.mean / std: for the LVD-1689M weights ImageNet's, the DINOv3 README's
LVD-1689M transform). tests/recog/test_cnxface_dinov3.py checks the trunk built from the file against transformers'
DINOv3ConvNextModel built from its config.json (no network) on the aligned columns of stage 3. A model trained from
another init has the same architecture and face.pt keys (arch.json is unchanged); meta.json "lineage" records the
init's path (evalsets.EXTERNAL_WEIGHTS lists it)."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint
from cuneiform.errors import ConfigError, MissingInputError, StaleArtifactError

DIL = (1, 2, 4)                # each stage's width dilation: the pretrained width stride there over 4 px
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
X_SCALE, X_SHIFT = 0.25, 0.5   # facectc.batch: x = (g - X_SHIFT) / X_SCALE, g in [0, 1]
DW_KERNELS = ("native", "cudnn")
DW_KERNEL = "native"           # which kernel runs the depthwise convolutions (the module docstring); one source of truth
ENCODER_LR = 1e-4              # the pretrained part's peak LR (x LR_SCALE): ConvNeXt's dense-task fine-tuning rate
# (UperNet / Mask R-CNN fine-tunes of ConvNeXt-T in Liu et al. 2022 use AdamW at 1e-4), a third of the CNN trunk's
# 3e-4 continuation rate; the projection and the heads keep train_face's 5e-4. OneCycleLR's warm-up (10% of the run,
# from max / 25) is the warm-up: 2.4 epochs on mp-face-00's schedule.


class Weights(TypedDict):
    path: str                   # under the data root (cuneiform.paths.data_root)
    url: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class Size:
    dims: tuple[int, int, int]      # the first three stages' channels (the fourth stage is not used)
    depths: tuple[int, int, int]    # their blocks
    weights: Weights                # the official ImageNet-22k checkpoint


_URL = "https://dl.fbaipublicfiles.com/convnext/"
# s and b downloaded 2026-12-02 (I-403), each SHA-256 that of a second, independent download of the same URL.
SIZES = {
    "t": Size((96, 192, 384), (3, 3, 9), Weights(
        path="ext/weights/convnext/convnext_tiny_22k_224.pth", url=_URL + "convnext_tiny_22k_224.pth",
        sha256="b2b2153ae940daa9d60bd75e0ed5065b8ec60bda247941c43bfeaad638068781", bytes=178521685)),
    "s": Size((96, 192, 384), (3, 3, 27), Weights(
        path="ext/weights/convnext/convnext_small_22k_224.pth", url=_URL + "convnext_small_22k_224.pth",
        sha256="4f20d49d1ea09942ec456b0ba3981d558676016ef5a682d3f5f95744460d8374", bytes=265112135)),
    "b": Size((128, 256, 512), (3, 3, 27), Weights(
        path="ext/weights/convnext/convnext_base_22k_224.pth", url=_URL + "convnext_base_22k_224.pth",
        sha256="b007c30d8173f247df47699bd991f534d0ba5284c49929ac71444f7d82d8cfcf", bytes=439924487)),
}
DIMS, DEPTHS, WEIGHTS = SIZES["t"].dims, SIZES["t"].depths, SIZES["t"].weights   # ConvNeXt-T's (I-081)


@dataclass(frozen=True)
class Init:
    """A pretrained checkpoint of SIZE in another key LAYOUT than the official files (IDEAS I-406): its weights file
    (pinned by SHA-256), the config.json beside it that must match the trunk's block, the input normalisation its RGB
    stem was trained with (folded into the grey stem) and its licence file (under the data root)."""
    size: str
    weights: Weights
    layout: str                             # "hf-dinov3": transformers' DINOv3ConvNext names (hf_dinov3_to_official)
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    licence: str


_DINOV3_T = "ext/weights/dinov3/convnext-tiny-pretrain-lvd1689m/"
# dinov3-t: downloaded by the owner 2026-12-02 after accepting Meta's DINOv3 License (SOURCE.json beside it). Its mean
# and std: the DINOv3 README (github.com/facebookresearch/dinov3, read 2026-12-02): "For models using the LVD-1689M
# weights (pretrained on web images), please use the following transform", mean (0.485, 0.456, 0.406), std (0.229,
# 0.224, 0.225), ImageNet's (the gated repository's preprocessor_config.json was not downloaded).
INITS = {
    "dinov3-t": Init("t", Weights(
        path=_DINOV3_T + "model.safetensors", url="https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
        sha256="bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2", bytes=111299216),
        layout="hf-dinov3", mean=IMAGENET_MEAN, std=IMAGENET_STD, licence=_DINOV3_T + "LICENSE.md"),
}


def named_init(path: str | Path) -> str | None:
    """The INITS name of a weights path (data/<its path>, absolute or relative, either separator), else None."""
    p = str(path).replace("\\", "/")
    return next((k for k, v in INITS.items() if p == v.weights["path"] or p.endswith("/" + v.weights["path"])), None)


def check_size(size: str) -> str:
    if size not in SIZES:
        raise ValueError(f"ConvNeXt size {size!r}: expected one of {tuple(SIZES)}")
    return size


def recorded_size(arch: dict[str, Any], where: object) -> str:
    """The size a model dir's arch.json (ARCH, read from WHERE) records: "encoder_size", else t (every model before
    I-403; train_face records a size only when it is not t). A size on a non-cnxt model, or an unknown one, stops."""
    v = arch.get("encoder_size", "t")
    if v not in SIZES or (v != "t" and arch.get("encoder") != "cnxt"):
        raise ConfigError(subject=str(where), reason=f"encoder_size {v!r} (one of {tuple(SIZES)}, other than t for "
                                                     "encoder cnxt only)", setting="encoder_size")
    return v


def pinned_sha(init: str, size: str) -> str | None:
    """The SHA-256 train_face checks for a trunk init file: an INITS file's pin (its size must be SIZE), SIZE's pin
    when INIT is that size's file (by name), else None (a file the run names on purpose)."""
    if (n := named_init(init)) is not None:
        if INITS[n].size != check_size(size):
            raise ConfigError(reason=f"ENCODER_INIT {init} is {n}, a ConvNeXt-{INITS[n].size.upper()}: not for "
                                     f"ENCODER_SIZE={size}", setting="ENCODER_INIT")
        return INITS[n].weights["sha256"]
    w = SIZES[check_size(size)].weights
    return w["sha256"] if Path(init).name == Path(w["path"]).name else None


class LayerNorm2d(nn.Module):
    """ConvNeXt's channels-first LayerNorm (over C of B,C,H,W; eps 1e-6), named weight / bias as the official code."""
    def __init__(self, c: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c)); self.bias = nn.Parameter(torch.zeros(c)); self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return Fn.layer_norm(x.permute(0, 2, 3, 1), self.weight.shape, self.weight, self.bias,
                             self.eps).permute(0, 3, 1, 2)


def check_dw_kernel(mode: str) -> str:
    if mode not in DW_KERNELS:
        raise ValueError(f"depthwise kernel {mode!r}: expected one of {DW_KERNELS}")
    return mode


def nchw_weight(w: torch.Tensor) -> torch.Tensor:
    """A depthwise weight (C, 1, k, k) as a view with NCHW strides. net.to(channels_last) gives it strides
    (k*k, 1, k, 1), which are both contiguous and channels_last (the size-1 dimension's stride is free), so
    .contiguous() returns it unchanged and PyTorch still reads it as channels_last and sends the convolution to cuDNN;
    the same bytes viewed through a flat reshape carry the plain NCHW strides (k*k, k*k, k, 1). No copy."""
    return w.reshape(-1).view(w.shape)


class Block(nn.Module):
    """A ConvNeXt block (official parameter names): 7x7 depthwise convolution, LayerNorm, Linear 4x, GELU, Linear,
    layer scale gamma, residual. `dil` dilates the depthwise convolution in width only (the module docstring), run on
    the kernel `dw_kernel` names (DW_KERNELS)."""
    def __init__(self, dim: int, dil: int = 1, dw_kernel: str = DW_KERNEL) -> None:
        super().__init__()
        self.dil, self.dw_kernel = dil, check_dw_kernel(dw_kernel)
        self.dwconv = nn.Conv2d(dim, dim, 7, padding=(3, 3 * dil), dilation=(1, dil), groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim); self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def dw(self, x: torch.Tensor) -> torch.Tensor:
        """The depthwise convolution, dilated (1, dil), on self.dw_kernel (the same function on both)."""
        if self.dw_kernel == "cudnn":
            return self.dwconv(x)
        c = self.dwconv
        return Fn.conv2d(x.contiguous(), nchw_weight(c.weight), c.bias, c.stride, c.padding, c.dilation, c.groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x).permute(0, 2, 3, 1)
        y = self.pwconv2(Fn.gelu(self.pwconv1(self.norm(y))))
        return x + (self.gamma * y).permute(0, 3, 1, 2)


class Down(nn.Module):
    """ConvNeXt's downsampling (LayerNorm, then a 2x2 convolution of stride 2) with stride 1 and dilation `dil` in
    width; the input is padded by `dil` zero columns on the right so the width is kept."""
    def __init__(self, cin: int, cout: int, dil: int) -> None:
        super().__init__()
        self.dil = dil
        self.norm = LayerNorm2d(cin)
        self.conv = nn.Conv2d(cin, cout, 2, stride=(2, 1), dilation=(1, dil))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(Fn.pad(self.norm(x), (0, self.dil)))


class CnxTrunk(nn.Module):
    """ConvNeXt stages 1-3 of SIZE (SIZES: t, s, b) at H/16 x W/4 (the module docstring), then LayerNorm and a 1x1
    projection to out_ch."""
    def __init__(self, out_ch: int = 256, ckpt: bool = True, dw_kernel: str | None = None, size: str = "t") -> None:
        super().__init__()
        dw_kernel = DW_KERNEL if dw_kernel is None else dw_kernel    # read when built: DW_KERNEL is the one source
        self.ckpt, self.dw_kernel, self.size = ckpt, check_dw_kernel(dw_kernel), check_size(size)
        dims, depths = SIZES[size].dims, SIZES[size].depths
        self.stem = nn.Conv2d(1, dims[0], 4, 4)
        self.stem_norm = LayerNorm2d(dims[0])
        self.downs = nn.ModuleList([Down(dims[i - 1], dims[i], DIL[i - 1]) for i in (1, 2)])
        self.stages = nn.ModuleList([nn.Sequential(*[Block(dims[i], DIL[i], dw_kernel) for _ in range(depths[i])])
                                     for i in range(3)])
        self.proj = nn.Sequential(LayerNorm2d(dims[2]), nn.Conv2d(dims[2], out_ch, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """The third stage's output (B, C3, H/16, W/4; C3 = 384 for t and s, 512 for b), before the projection."""
        x = self.stem_norm(self.stem(x))
        for i, st in enumerate(self.stages):
            if i:
                x = self.downs[i - 1](x)
            assert isinstance(st, nn.Sequential)         # self.stages holds Sequentials (ModuleList is untyped)
            for blk in st:
                x = checkpoint(blk, x, use_reentrant=False) if self.ckpt and self.training and torch.is_grad_enabled() \
                    else blk(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x))

    def pretrained_params(self) -> list[nn.Parameter]:
        """The parameters load_pretrained fills (stem, downsamplings, stages): trained at ENCODER_LR x LR_SCALE."""
        return [p for n, p in self.named_parameters() if not n.startswith("proj.")]

    def new_params(self) -> list[nn.Parameter]:
        """The projection (its LayerNorm and 1x1 convolution), new: trained at the heads' rate."""
        return list(self.proj.parameters())


def fold_grey_stem(w: torch.Tensor, b: torch.Tensor, mean: tuple[float, ...] = IMAGENET_MEAN,
                   std: tuple[float, ...] = IMAGENET_STD) -> tuple[torch.Tensor, torch.Tensor]:
    """The pretrained RGB stem (w: out,3,k,k; b: out) as a grey stem (out,1,k,k; out) on FaceCTC's input x: for every
    grey image g, stem_grey((g - .5) / .25) == stem_rgb(((g - mean_c) / std_c)_c) (the normalisation the weights were
    trained with: ImageNet's for the official files, an INITS entry's own)."""
    if w.shape[1] != 3:
        raise ValueError(f"fold_grey_stem: the stem has {w.shape[1]} input channels, expected 3 (RGB)")
    m = torch.tensor(mean, dtype=w.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=w.dtype).view(1, 3, 1, 1)
    wg = (w * X_SCALE / s).sum(1, keepdim=True)
    bg = b + (w * (X_SHIFT - m) / s).sum((1, 2, 3))
    return wg, bg


def official_to_trunk(sd: dict[str, torch.Tensor], size: str = "t", mean: tuple[float, ...] = IMAGENET_MEAN,
                      std: tuple[float, ...] = IMAGENET_STD) -> dict[str, torch.Tensor]:
    """The trunk's state dict (all but proj.*) from an official ConvNeXt checkpoint's of SIZE (facebookresearch/ConvNeXt
    names: downsample_layers.i.j, stages.i.j.*), the stem folded to grey with the weights' MEAN and STD. A missing or
    misshaped key stops."""
    out = {}
    w, b = fold_grey_stem(sd["downsample_layers.0.0.weight"], sd["downsample_layers.0.0.bias"], mean, std)
    out["stem.weight"], out["stem.bias"] = w, b
    out["stem_norm.weight"], out["stem_norm.bias"] = sd["downsample_layers.0.1.weight"], sd["downsample_layers.0.1.bias"]
    for i in (1, 2):
        for a, k in (("norm", "0"), ("conv", "1")):
            for t in ("weight", "bias"):
                out[f"downs.{i - 1}.{a}.{t}"] = sd[f"downsample_layers.{i}.{k}.{t}"]
    depths = SIZES[check_size(size)].depths
    deeper = [i for i in range(3) if f"stages.{i}.{depths[i]}.gamma" in sd]
    if deeper:                                     # a deeper size's file would otherwise load its first blocks only
        raise KeyError(f"the checkpoint has more blocks in stage(s) {deeper} than ConvNeXt-{size.upper()}'s {depths}")
    for i in range(3):
        for j in range(depths[i]):
            for k in ("gamma", "dwconv.weight", "dwconv.bias", "norm.weight", "norm.bias", "pwconv1.weight",
                      "pwconv1.bias", "pwconv2.weight", "pwconv2.bias"):
                out[f"stages.{i}.{j}.{k}"] = sd[f"stages.{i}.{j}.{k}"]
    return out


_HF_BLOCK = {"depthwise_conv": "dwconv", "layer_norm": "norm", "pointwise_conv1": "pwconv1", "pointwise_conv2": "pwconv2"}
_HF_KEY = re.compile(r"(?:stages\.(\d+)\.downsample_layers\.([01])\.(weight|bias)"
                     r"|stages\.(\d+)\.layers\.(\d+)\.(?:(gamma)|(\w+)\.(weight|bias))"
                     r"|layer_norm\.(weight|bias))")


def hf_dinov3_to_official(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A transformers DINOv3ConvNext state dict (keys as the Hugging Face file holds them, or with DINOv3ConvNextModel's
    "model." prefix) renamed to the official ConvNeXt V1 names, one to one; any other key stops (KeyError).
    stages.i.downsample_layers.j -> downsample_layers.i.j (stage 0: the stem convolution then its LayerNorm; stages
    1-3: the LayerNorm then the 2x2 convolution, both as the official file orders them); stages.i.layers.j.
    {depthwise_conv, layer_norm, pointwise_conv1, pointwise_conv2, gamma} -> stages.i.j.{dwconv, norm, pwconv1,
    pwconv2, gamma}; the final layer_norm -> norm."""
    out = {}
    for k, v in sd.items():
        m = _HF_KEY.fullmatch(k.removeprefix("model."))
        if m is None or (m.group(7) is not None and m.group(7) not in _HF_BLOCK):
            raise KeyError(f"not a DINOv3ConvNext key: {k}")
        i, j, t, si, sj, gamma, mod, mt, nt = m.groups()
        name = (f"downsample_layers.{i}.{j}.{t}" if i is not None else f"norm.{nt}" if nt is not None
                else f"stages.{si}.{sj}.gamma" if gamma else f"stages.{si}.{sj}.{_HF_BLOCK[mod]}.{mt}")
        if name in out:
            raise KeyError(f"two DINOv3ConvNext keys for {name}")
        out[name] = v
    return out


class _Reads(dict):
    """A state dict that records which keys were read (dinov3_to_trunk's every-tensor-once check)."""
    def __init__(self, *a: dict[str, torch.Tensor]) -> None:
        super().__init__(*a); self.read: list[str] = []

    def __getitem__(self, k: str) -> torch.Tensor:
        self.read.append(k)
        return super().__getitem__(k)


def dinov3_to_trunk(sd: dict[str, torch.Tensor], size: str, mean: tuple[float, ...], std: tuple[float, ...]
                    ) -> dict[str, torch.Tensor]:
    """The trunk's state dict from a DINOv3 ConvNeXt file (hf_dinov3_to_official, then official_to_trunk with the
    init's MEAN and STD). Every tensor of stages 0-2 (stem, downsamplings 1-2, blocks) is read exactly once and only the
    fourth stage (its downsampling and blocks) and the final norm are left over; anything else stops (KeyError)."""
    off = _Reads(hf_dinov3_to_official(sd))
    out = official_to_trunk(off, size, mean, std)
    twice = sorted({k for k in off.read if off.read.count(k) > 1})
    left = sorted(set(off) - set(off.read))
    extra = [k for k in left if not k.startswith(("stages.3.", "downsample_layers.3.", "norm."))]
    if twice or extra:
        raise KeyError(f"DINOv3 ConvNeXt file: tensors read twice {twice[:3]}, unused outside stage 4 {extra[:3]}")
    return out


def check_hf_config(cfg: dict[str, Any], size: str) -> None:
    """A DINOv3ConvNext config.json against the trunk's block (IDEAS I-406): model type, SIZE's first three stages'
    widths and depths, LayerNorm eps 1e-6, exact GELU, no drop path. Any difference stops (ValueError)."""
    want = {"model_type": "dinov3_convnext", "hidden_sizes[:3]": list(SIZES[size].dims),
            "depths[:3]": list(SIZES[size].depths), "layer_norm_eps": 1e-6, "hidden_act": "gelu",
            "drop_path_rate": 0.0, "num_channels": 3}
    got = {"model_type": cfg.get("model_type"), "hidden_sizes[:3]": list(cfg.get("hidden_sizes", []))[:3],
           "depths[:3]": list(cfg.get("depths", []))[:3], "layer_norm_eps": cfg.get("layer_norm_eps"),
           "hidden_act": cfg.get("hidden_act"), "drop_path_rate": cfg.get("drop_path_rate"),
           "num_channels": cfg.get("num_channels")}
    bad = {k: (got[k], v) for k, v in want.items() if got[k] != v}
    if bad:
        raise ValueError(f"the DINOv3 config does not match ConvNeXt-{size.upper()}'s trunk block (got, want): {bad}")


def check_init_config(weights: Path, size: str) -> None:
    """The config.json beside an INITS weights file, checked against SIZE's trunk block (check_hf_config). A missing or
    mismatching config stops (ValueError)."""
    f = Path(weights).parent / "config.json"
    if not f.is_file():
        raise ValueError(f"{f} missing: an INITS file is loaded only with the config it was saved with")
    check_hf_config(json.loads(f.read_text(encoding="utf-8")), size)   # Hugging Face's config, not cuneiform.ondisk's


def _init_state(path: Path, init: str, size: str) -> dict[str, torch.Tensor]:
    """The trunk's state dict from the INITS file INIT at PATH (its layout, config.json and normalisation; IDEAS
    I-406). A layout without a loader or a config that does not match stops."""
    it = INITS[init]
    if it.layout != "hf-dinov3":
        raise ConfigError(reason=f"ConvNeXt weights {path} ({init}): no loader for layout {it.layout!r}")
    try:
        check_init_config(path, size)
    except ValueError as e:
        raise ConfigError(subject=f"ConvNeXt weights {path} ({init})", reason=str(e)) from None
    from safetensors.torch import load_file
    return dinov3_to_trunk(load_file(str(path), device="cpu"), size, it.mean, it.std)


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_weights(size: str = "t") -> Path:
    """SIZE's weights file (SIZES) under the data root (cuneiform.paths.data_root)."""
    from cuneiform.paths import data_root as dataroot
    return dataroot.data_dir() / SIZES[check_size(size)].weights["path"]


PINNED = "pinned"   # load_pretrained's default: the SHA-256 SIZES pins for the trunk's size


def load_pretrained(trunk: CnxTrunk, path: Path, sha256: str | None = PINNED) -> list[str]:
    """Load a ConvNeXt checkpoint of the trunk's size into the trunk; returns the keys left at their initialisation
    (the projection). An official file (official_to_trunk), or an INITS file named by its path (IDEAS I-406: its own
    layout, normalisation and config.json; its SHA-256 always checked against its pin). A missing file, a file whose
    SHA-256 is not `sha256` (PINNED: the size's or the INITS entry's pinned one; None: not checked, for a file the
    caller names on purpose), an INITS file of another size, a config.json that does not match the block, or a key or
    shape mismatch (another size's file) stops."""
    path = Path(path)
    init = named_init(path)
    it = INITS[init] if init is not None else None
    if it is not None and it.size != trunk.size:
        raise ConfigError(reason=f"ConvNeXt weights {path} are {init}, a ConvNeXt-{it.size.upper()}: not the "
                                 f"{trunk.size} trunk")
    w = it.weights if it is not None else SIZES[trunk.size].weights
    sha256 = w["sha256"] if sha256 == PINNED else sha256
    if it is not None and sha256 != w["sha256"]:
        raise ConfigError(reason=f"ConvNeXt weights {path} ({init}) are checked by their pinned SHA-256 only, not "
                                 f"{sha256}")
    if not path.is_file():
        raise MissingInputError(reason=f"ConvNeXt weights {path} missing ({w['url']}; scripts/ext/README or the I-081 "
                                       "/ I-403 / I-406 card)", path=str(path))
    if sha256 is not None and file_sha256(path) != sha256:
        raise StaleArtifactError(reason=f"ConvNeXt weights {path}: SHA-256 is not the pinned {sha256}", path=str(path))
    try:
        if init is not None:                          # I-406: an INITS file
            sd = _init_state(path, init, trunk.size)
        else:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            sd = official_to_trunk(ck.get("model", ck), trunk.size)
        res = trunk.load_state_dict(sd, strict=False)
    except (KeyError, RuntimeError) as e:
        raise ConfigError(reason=f"ConvNeXt weights {path} do not fit the {trunk.size} trunk: {str(e)[:300]}") from None
    if res.unexpected_keys or any(not k.startswith("proj.") for k in res.missing_keys):
        raise ConfigError(reason=f"ConvNeXt weights {path}: keys do not fit the trunk: {res.unexpected_keys[:3]} "
                                 f"{[k for k in res.missing_keys if not k.startswith('proj.')][:3]}")
    return sorted(res.missing_keys)


def _arch_json(mdir: str | Path) -> tuple[dict[str, Any], Path]:
    """A model dir's arch.json ({} when it has none) and its path."""
    from cuneiform import ondisk_files as ODF
    return ODF.ModelArch.of(mdir), Path(mdir) / "arch.json"


def dir_size(mdir: str | Path) -> dict[str, Any]:
    """FaceCTC's encoder_size argument for a model dir (IDEAS I-403): {} for t (arch.json without "encoder_size": every
    model before I-403), else {"encoder_size": its size} (recorded_size); facectc.load_model passes it."""
    return size_kwargs(recorded_size(*_arch_json(mdir)))


def size_kwargs(size: str, enc: str = "cnxt", finit: str | Path | None = None) -> dict[str, Any]:
    """FaceCTC's (and arch.json's) encoder_size argument for ENCODER_SIZE SIZE (IDEAS I-403): {} for t (every model as
    before), else {"encoder_size": SIZE}. A size other than t on another encoder than cnxt, or a cnxt face init FINIT of
    another size (a size change is a new trunk: start it from the size's pretrained file with a cnn face init's heads),
    stops."""
    if size != "t" and enc != "cnxt":
        raise ConfigError(reason=f"ENCODER_SIZE={size} is defined for ENCODER=cnxt only (this run: {enc})",
                          setting="ENCODER_SIZE")
    if finit is not None and _arch_json(finit)[0].get("encoder", "cnn") == enc and             dir_size(finit).get("encoder_size", "t") != size:
        raise ConfigError(reason=f"face_init_dir {finit} is another ConvNeXt size than ENCODER_SIZE={size}: a size "
                                 "change is a new trunk (start it from its pretrained file with a cnn face init's "
                                 "heads)", setting="ENCODER_SIZE")
    return {"encoder_size": check_size(size)} if size != "t" else {}
