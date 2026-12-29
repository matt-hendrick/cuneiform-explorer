"""Text-line segmentation on a tablet face (photo).

Cuneiform lines are horizontal bands of wedge texture separated by smoother bands (often with
a ruling). We compute a row profile of texture energy after deskewing and cut at valleys.

  segment(face, n=None)  -> list of (y0, y1) bands in deskewed coords + the deskewed face
  If n is given (training: gold line count), cut exactly n bands by DP over valley positions.
  If n is None, estimate n from profile peaks.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np


def _energy(gray: np.ndarray) -> np.ndarray:
    g = cv2.createCLAHE(3.0, (8, 8)).apply(gray).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    return np.abs(gx) - 0.5 * np.abs(gy)  # wedge strokes minus horizontal rulings/shadows


def _mask(gray: np.ndarray) -> np.ndarray:
    _, m = cv2.threshold(cv2.GaussianBlur(gray, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.erode(m, np.ones((15, 15), np.uint8)) > 0


def rotate(img: np.ndarray, ang: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def profile(gray: np.ndarray) -> np.ndarray:
    e = _energy(gray)
    m = _mask(gray)
    # use only the central 70% of the width (edges are curved/rounded)
    h, w = gray.shape
    x0, x1 = int(0.15 * w), int(0.85 * w)
    em = np.where(m, e, np.nan)[:, x0:x1]
    with warnings.catch_warnings():          # rows wholly outside the tablet mask are all-NaN by design;
        warnings.simplefilter("ignore", RuntimeWarning)   # their mean is NaN -> 0 ("no ink") just below
        p = np.nanmean(em, axis=1)
    p = np.nan_to_num(p, nan=0.0)
    k = max(3, int(h / 60) | 1)
    return cv2.GaussianBlur(p.reshape(-1, 1), (1, k), 0).ravel()


def ruling_profile(gray: np.ndarray) -> np.ndarray:
    """Row profile of long horizontal grooves (rulings / line gaps): |d/dy| opened with a
    horizontal kernel ~30% of the face width, so only long horizontal structures survive."""
    g = cv2.createCLAHE(3.0, (8, 8)).apply(gray).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    h, w = gray.shape
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, int(0.3 * w)), 1))
    op = cv2.morphologyEx(gy, cv2.MORPH_OPEN, k)
    m = _mask(gray)
    x0, x1 = int(0.1 * w), int(0.9 * w)
    r = np.where(m, op, 0)[:, x0:x1].mean(axis=1)
    kk = max(3, int(h / 120) | 1)
    return cv2.GaussianBlur(r.reshape(-1, 1), (1, kk), 0).ravel()


def deskew(gray: np.ndarray, max_ang: float = 3, step: float = 0.5) -> tuple[np.ndarray, float]:
    best, ba = -1, 0.0
    small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2)) if max(gray.shape) > 800 else gray
    for a in np.arange(-max_ang, max_ang + 1e-6, step):
        p = profile(rotate(small, a))
        v = float(np.var(np.diff(p)))
        if v > best:
            best, ba = v, a
    return rotate(gray, ba), ba


def _valleys(p: np.ndarray, min_gap: int) -> list[int]:
    out = []
    for i in range(1, len(p) - 1):
        if p[i] <= p[i - 1] and p[i] <= p[i + 1]:
            if not out or i - out[-1] >= min_gap:
                out.append(i)
            elif p[i] < p[out[-1]]:
                out[-1] = i
    return out


_EXTENT: dict[str, np.ndarray] = {}


def _text_extent(p: np.ndarray, frac: float = 0.25) -> tuple[int, int]:
    if "rows" in _EXTENT and len(_EXTENT["rows"]) == len(p):
        idx = np.where(_EXTENT["rows"])[0]
        if len(idx):
            return int(idx[0]), int(idx[-1])
    thr = p.min() + frac * (p.max() - p.min())
    idx = np.where(p > thr)[0]
    return (int(idx[0]), int(idx[-1])) if len(idx) else (0, len(p) - 1)


def cut_n(p: np.ndarray, n: int) -> list[tuple[int, int]]:
    """Choose n-1 cuts among valleys inside the text extent, maximising valley depth while
    keeping line heights regular (DP). Falls back to equal division."""
    top, bot = _text_extent(p)
    H = bot - top
    if n <= 1 or H < n * 4:
        return [(top, bot)]
    exp = H / n
    vals = [v for v in _valleys(p, max(2, int(exp * 0.35))) if top + exp * 0.4 < v < bot - exp * 0.4]
    pmax = p.max() + 1e-6
    if len(vals) < n - 1:
        cuts = [int(top + exp * i) for i in range(1, n)]
    else:
        # DP: pick n-1 of the valleys in order
        V = vals
        INF = 1e18
        m = len(V)
        cost = [[INF] * m for _ in range(n - 1)]
        back = [[-1] * m for _ in range(n - 1)]
        def seg_cost(h: float) -> float:
            return ((h - exp) / exp) ** 2
        for j in range(m):
            cost[0][j] = seg_cost(V[j] - top) + 2 * p[V[j]] / pmax
        for k in range(1, n - 1):
            for j in range(m):
                for i in range(j):
                    c = cost[k - 1][i] + seg_cost(V[j] - V[i]) + 2 * p[V[j]] / pmax
                    if c < cost[k][j]:
                        cost[k][j], back[k][j] = c, i
        best_j, best_c = -1, INF
        for j in range(m):
            c = cost[n - 2][j] + seg_cost(bot - V[j])
            if c < best_c:
                best_c, best_j = c, j
        cuts = []
        k, j = n - 2, best_j
        while k >= 0 and j >= 0:
            cuts.append(V[j]); j = back[k][j]; k -= 1
        cuts = sorted(cuts)
    edges = [top] + cuts + [bot]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def estimate_n(p: np.ndarray) -> int:
    top, bot = _text_extent(p)
    seg = p[top:bot + 1]
    if len(seg) < 10:
        return 1
    # dominant period via autocorrelation
    s = seg - seg.mean()
    ac = np.correlate(s, s, "full")[len(s) - 1:]
    lo, hi = max(4, len(s) // 16), max(5, len(s) // 2)
    period = lo + int(np.argmax(ac[lo:hi]))
    return max(1, round(len(seg) / period))


class Prepared:
    """The n-independent part of segment()/strips()/facectc.face_sample() for one face, computed once:
    deskew angle and deskewed grey, the line profile and the text-row mask; the rotated colour face and
    the CLAHE greys are built lazily. Passing it as prep= gives results identical to recomputing from the
    raw face each time (every step is a deterministic function of the face alone)."""

    def __init__(self, face_bgr: np.ndarray) -> None:
        self.face = face_bgr
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        self.dg, self.ang = deskew(gray)
        pt = profile(self.dg)
        r = ruling_profile(self.dg)
        nz = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-6)
        self.p = nz(pt) - 1.2 * nz(r)
        m = _mask(self.dg)
        cov = m.mean(axis=1)
        self.rows = cov > 0.5 * cov.max()
        self._dface = self._strip_grey = self.sample_grey = None

    @property
    def dface(self) -> np.ndarray:
        if self._dface is None:
            self._dface = rotate(self.face, self.ang)
        return self._dface

    @property
    def strip_grey(self) -> np.ndarray:
        if self._strip_grey is None:
            g = cv2.cvtColor(self.dface, cv2.COLOR_BGR2GRAY)
            self._strip_grey = cv2.createCLAHE(2.5, (8, 8)).apply(g)
        return self._strip_grey


def segment(face_bgr: np.ndarray, n: int | None = None,
            prep: Prepared | None = None) -> tuple[list[tuple[int, int]], np.ndarray, float, np.ndarray]:
    """prep: a Prepared(face_bgr) to reuse (identical output; the returned dface is then shared)."""
    P = prep if prep is not None else Prepared(face_bgr)
    _EXTENT["rows"] = P.rows
    p = P.p.copy()
    if n is None:
        n = estimate_n(p)
    bands = cut_n(p, n)
    return bands, P.dface, P.ang, p


def strips(face_bgr: np.ndarray, n: int | None = None, pad_frac: float = 0.15, height: int = 64,
           prep: Prepared | None = None) -> tuple[list[np.ndarray], list[tuple[int, int]], np.ndarray]:
    """Line strips resized to fixed height (grey). Returns list of arrays.
    prep: a Prepared(face_bgr) to reuse across calls on the same face (identical output)."""
    P = prep if prep is not None else Prepared(face_bgr)
    bands, dface, _, _ = segment(face_bgr, n, prep=P)
    g = P.strip_grey
    H = g.shape[0]
    out = []
    for y0, y1 in bands:
        pad = int((y1 - y0) * pad_frac)
        s = g[max(0, y0 - pad):min(H, y1 + pad)]
        if s.shape[0] < 4:
            continue
        w = max(8, int(s.shape[1] * height / s.shape[0]))
        out.append(cv2.resize(s, (w, height), interpolation=cv2.INTER_AREA))
    return out, bands, dface
