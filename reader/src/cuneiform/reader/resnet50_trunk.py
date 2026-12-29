"""A ResNet-50 trunk for FaceCTC (IDEAS I-081): the eBL Deformable DETR backbone (ImageNet ResNet-50, fine-tuned on
eBL photos at lr x.1 with frozen BN) cut to FaceCTC's output grid, H/16 x W/4.

Standard ResNet-50 strides would give H/16 x W/16; here layer2 and layer3 stride (2, 1), so the width stays at /4,
as the CTC sequence needs (several cells per sign). `depth` 3 keeps layer1-3 (1,024 channels at H/16), depth 2 keeps
layer1-2 and halves the height with a (2, 1) max-pool (512 channels). A 1x1 projection maps to FaceCTC's 4w = 256
channels, so the heads (hrnn, vrnn, fc) of an existing FaceCTC continue unchanged.
Grayscale input: conv1's RGB filters are summed into one channel (the faces are grayscale; FaceCTC's input
normalisation (x/255 - .5)/.25 is close to ImageNet's per-channel (x - .45)/.226).
Parameter names follow torchvision/mmdet (conv1, bn1, layerN.i.convK/bnK, downsample.0/1), so
`load_detr(trunk, state_dict)` takes the `backbone.*` keys of data/ext/ebl_detr_weights/detr173_slim.pth.
Cost (bf16 train step on real OB faces, a quarter-size batch, RTX 5070 shared with an inference job): line-CRNN
trunk 76 ms, depth 3 ~190-220 ms (channels-last), depth 2 37 ms; peak memory x1.2 / x.8 of the CNN's."""
import torch
import torch.nn as nn


class Bottleneck(nn.Module):
    def __init__(self, cin: int, mid: int, stride: int | tuple[int, int] = 1) -> None:
        super().__init__()
        cout = mid * 4
        self.conv1 = nn.Conv2d(cin, mid, 1, bias=False); self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, stride, 1, bias=False); self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, cout, 1, bias=False); self.bn3 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idt = x if self.downsample is None else self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        return self.relu(self.bn3(self.conv3(y)) + idt)


def _layer(cin: int, mid: int, n: int, stride: int | tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(Bottleneck(cin, mid, stride), *[Bottleneck(mid * 4, mid) for _ in range(n - 1)])


class R50Trunk(nn.Module):
    def __init__(self, out_ch: int = 256, depth: int = 3) -> None:
        super().__init__()
        self.depth = depth
        self.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool2d(3, 2, 1)       # H/4, W/4
        self.layer1 = _layer(64, 64, 3, 1)                                              # 256 ch
        self.layer2 = _layer(256, 128, 4, (2, 1))                                       # H/8, 512 ch
        if depth == 3:
            self.layer3 = _layer(512, 256, 6, (2, 1))                                   # H/16, 1024 ch
        else:
            self.pool3 = nn.MaxPool2d((2, 1))
        c = 1024 if depth == 3 else 512
        self.proj = nn.Sequential(nn.Conv2d(c, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        # ~1.5x faster bf16 training on the RTX 5070 (bench 2026-11-24): what self.to(memory_format=channels_last) does
        # (each 4-D or 5-D parameter and buffer converted), spelled through _apply as Module.to is, because torch's
        # typed overloads of Module.to omit the memory_format keyword its parser takes
        self._apply(lambda t: t.to(memory_format=torch.channels_last) if t.dim() in (4, 5) else t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer2(self.layer1(x))
        x = self.layer3(x) if self.depth == 3 else self.pool3(x)
        return self.proj(x).contiguous()


def load_detr(trunk: R50Trunk, sd: dict) -> list[str]:
    """Load the `backbone.*` weights of an mmdet checkpoint state_dict; conv1's RGB filters summed to grayscale.
    Returns the trunk keys left at their initialisation (the projection; layer3 when depth is 2 is simply unused)."""
    own = trunk.state_dict()
    new = {}
    for k, v in sd.items():
        if not k.startswith("backbone."):
            continue
        k = k[len("backbone."):]
        if k == "conv1.weight":
            v = v.sum(1, keepdim=True)
        if k in own and own[k].shape == v.shape:
            new[k] = v
    trunk.load_state_dict(new, strict=False)
    return sorted(set(own) - set(new))

