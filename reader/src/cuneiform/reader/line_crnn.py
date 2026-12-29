"""Line recogniser: CRNN + CTC over OSL sign names.

Input: grey line strip, height 64, variable width. Output: per-column distribution over
sign vocabulary + blank. Greedy and lexicon/LM-constrained beam decoding live in decode.py.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from cuneiform.lineseg import Prepared

H = 64


class Block(nn.Module):
    def __init__(self, i: int, o: int, stride: int = 1) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(o)
        self.sk = (nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
                   if (i != o or stride != 1) else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(self.b2(self.c2(y)) + self.sk(x))


class CRNN(nn.Module):
    def __init__(self, n_out: int, w: int = 64) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, w // 2, 3, 1, 1, bias=False), nn.BatchNorm2d(w // 2), nn.ReLU(),
            nn.MaxPool2d(2, 2),                                         # 32 x W/2
            Block(w // 2, w), Block(w, w),
            nn.MaxPool2d(2, 2), Block(w, 2 * w), Block(2 * w, 2 * w),   # 16 x W/4
            Block(2 * w, 4 * w), Block(4 * w, 4 * w), nn.MaxPool2d((2, 1)),  # 8
            Block(4 * w, 4 * w), Block(4 * w, 4 * w), nn.MaxPool2d((2, 1)),  # 4
        )
        self.rnn = nn.LSTM(4 * w * 4, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(512, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: B,1,64,W
        f = self.cnn(x)                        # B,C,4,W/4
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        y, _ = self.rnn(f)
        return self.fc(y)                      # B,T,V


def load_model(path: Path, n_out: int, device: str) -> CRNN:
    """A trained line model (its crnn.pt at PATH) on DEVICE, in eval mode."""
    net = CRNN(n_out).to(device)
    net.load_state_dict(torch.load(path, map_location=device))
    return net.eval()


def augment(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    # horizontal stretch, vertical jitter, contrast/brightness, blur, noise, erasing
    sx = random.uniform(0.8, 1.25)
    img = cv2.resize(img, (max(16, int(w * sx)), h))
    if random.random() < 0.5:
        dy = random.randint(-4, 4)
        M = np.array([[1, 0, 0], [0, random.uniform(0.9, 1.1), dy]], dtype=np.float32)
        img = cv2.warpAffine(img, M, (img.shape[1], h), borderMode=cv2.BORDER_REPLICATE)
    a, b = random.uniform(0.7, 1.3), random.uniform(-25, 25)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255)
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 1.5))
    if random.random() < 0.3:
        img = img + np.random.normal(0, 6, img.shape)
    if random.random() < 0.3:
        x0 = random.randint(0, max(0, img.shape[1] - 20)); ww = random.randint(5, 20)
        img[:, x0:x0 + ww] = img.mean()
    return np.clip(img, 0, 255).astype(np.uint8)


def to_tensor_batch(imgs: list[np.ndarray], max_w: int = 1000) -> tuple[torch.Tensor, list[int]]:
    ws = [min(max_w, im.shape[1]) for im in imgs]
    W = max(ws)
    W += (-W) % 4
    x = np.zeros((len(imgs), 1, H, W), np.float32)
    for i, full in enumerate(imgs):
        im = full[:, :max_w]
        x[i, 0, :, :im.shape[1]] = im / 255.0
        x[i, 0, :, im.shape[1]:] = im.mean() / 255.0
    return torch.from_numpy((x - 0.5) / 0.25), [w // 4 for w in ws]


def greedy(logits: torch.Tensor, lengths: Sequence[int] | torch.Tensor) -> list[list[tuple[int, float]]]:
    """Returns per item: list of (token_id, conf) after CTC collapse."""
    p = logits.softmax(-1)
    best = p.argmax(-1)
    out: list[list[tuple[int, float]]] = []
    for b in range(p.shape[0]):
        seq, prev, confs = [], 0, []
        for t in range(lengths[b]):
            k = int(best[b, t])
            if k not in (prev, 0):
                seq.append(k); confs.append(float(p[b, t, k]))
            elif k == prev and k != 0 and confs:
                confs[-1] = max(confs[-1], float(p[b, t, k]))
            prev = k
        out.append(list(zip(seq, confs)))
    return out


def ink_confidence(net: nn.Module, strips: list[np.ndarray], device: str = "cuda") -> list[float]:
    """Per strip: mean max non-blank probability over frames where the model sees ink (P(blank) < .5).
    0.0 for strips with no ink frames."""
    x, lens = to_tensor_batch(strips)
    with torch.no_grad():
        pr = net(x.to(device)).float().softmax(-1).cpu()
    out = []
    for b in range(pr.shape[0]):
        p = pr[b, :lens[b]]
        ink = p[:, 0] < 0.5
        out.append(float(p[:, 1:].max(-1).values[ink].mean()) if ink.any() else 0.0)
    return out


def select_n(net: nn.Module, face_bgr: np.ndarray, max_n: int | None = None, device: str = "cuda",
             prep: Prepared | None = None) -> tuple[int | None, dict[int, float]]:
    """Model-selected line count (FINDINGS §29): cut the face with each candidate n and keep the n whose
    strips the CRNN reads with the highest mean ink confidence. Returns (best_n, {n: score}).
    prep: a lineseg.Prepared(face_bgr); one deskew/profile serves every candidate n (identical result)."""
    from cuneiform import lineseg as L
    prep = prep if prep is not None else L.Prepared(face_bgr)
    _, _, _, prof = L.segment(face_bgr, prep=prep)
    est = L.estimate_n(prof)
    hi = max(est * 2, 6, max_n or 0)
    scores = {}
    for n in range(1, hi + 1):
        s, _, _ = L.strips(face_bgr, n=n, prep=prep)
        if len(s) == n:
            c = ink_confidence(net, s, device)
            scores[n] = sum(c) / len(c)
    return (max(scores, key=scores.__getitem__) if scores else None), scores
