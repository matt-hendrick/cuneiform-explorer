"""The face reader's two engines (IDEAS I-546): PyTorch on face.pt (TorchFaceCTC), or onnxruntime on the CPU on its
ONNX export (OnnxFaceCTC), called alike: engine(x, sizes) -> (logits B,T,V, lengths) as float32 numpy, from the
input batch face_arrays.batch makes.

Each engine computes the per-cell logits (trunk, BiLSTMs, output layer: FaceCTC.cells, what the exported graph holds);
the flattening of the valid cells (face_arrays.flatten_cells) and everything after it (the decode, the LM beam) is the
same numpy code for both. The ONNX graph's input height and width are dynamic (face_arrays.batch cuts every sample to
multiples of 16 and 4). This module imports no PyTorch: the ONNX engine runs without it, and the PyTorch engine
imports it when it is made (load_engine). face_infer.py picks the engine with READER_ONNX (reader_onnx(),
load_engine()) and records it (engine_record())."""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.errors import ConfigError, CuneiformError, MissingInputError
from cuneiform import engines as EN
from cuneiform.reader import face_arrays as FA

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from cuneiform.reader.face_ctc import FaceCTC

NETWORK = "face-ctc"
ENV = "READER_ONNX"
THREADS_ENV = "OMP_NUM_THREADS"     # the ONNX engine's CPU threads (onnx_threads): the variable PyTorch reads them from
SIZES = ((256, 512), (64, 40), (336, 1200))     # the export's example input (h, w), then the sizes it is checked at


def export_onnx(net: FaceCTC, path: str | Path, source: str | Path,
                sizes: Sequence[tuple[int, int]] = SIZES) -> dict[str, Any]:
    """NET (eval mode, loaded from the weights file SOURCE) as an ONNX file at PATH (cuneiform.engines.export, the
    torchscript route: the BiLSTMs as ONNX LSTM ops), height and width dynamic: exported at SIZES[0], checked to run
    at the others. The graph: x (1, C, H, W) -> per-cell logits "cells" (1, H/16, W/4, V)."""
    import torch
    import torch.nn as nn

    class CellsNet(nn.Module):
        def __init__(self, n: FaceCTC) -> None:
            super().__init__()
            self.net = n

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net.cells(self.net.cnn(x))

    stem = next(m for m in net.cnn.modules() if isinstance(m, nn.Conv2d))   # every trunk's first module is its stem
    xs = [(torch.randn(1, stem.in_channels, *hw),) for hw in sizes]
    g = EN.Graph(CellsNet(net).eval(), xs[0], {"x": {2: "h", 3: "w"}}, ["x"], ["cells"], NETWORK, "torchscript",
                 check=xs[1:])
    return EN.export(g, path, source)


class TorchFaceCTC:
    """The PyTorch engine: NET (face_ctc.FaceCTC, eval mode) on DEVICE; on cuda in bfloat16 autocast, as every GPU read
    (bf16: the logits are bfloat16 values, which LOGP_CACHE stores as their 16 bits)."""
    def __init__(self, net: FaceCTC, device: str) -> None:
        self.net, self.device, self.bf16 = net, device, device == "cuda"

    def __call__(self, x: np.ndarray, sizes: Sequence[tuple[int, int]]) -> tuple[np.ndarray, list[int]]:
        import torch
        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.bf16):
            y = self.net.cells(self.net.cnn(torch.from_numpy(x).to(self.device)))
        return FA.flatten_cells(y.float().cpu().numpy(), sizes)


class OnnxFaceCTC:
    """The ONNX engine: the ONNX file PATH run by onnxruntime with CPU (cuneiform.engines.CPU); a batch of one
    sample. SHA1: the SHA-1 of the weights the file must have been exported from (None: not checked)."""
    bf16 = False

    def __init__(self, path: str | Path, sha1: str | None, cpu: EN.CPU) -> None:
        self.sess = EN.session(path, cpu)
        EN.check_source(self.sess, path, NETWORK, sha1)
        self.info = {**EN.record(path, self.sess), "threads": cpu.threads}   # threads can move the last bits

    def __call__(self, x: np.ndarray, sizes: Sequence[tuple[int, int]]) -> tuple[np.ndarray, list[int]]:
        if x.shape[0] != 1:
            raise ValueError(f"the ONNX face reader takes one sample at a time, not {tuple(x.shape)}")
        return FA.flatten_cells(self.sess.run(["cells"], {"x": x})[0], sizes)


def reader_onnx() -> str | None:
    """READER_ONNX: the ONNX file face_infer reads with (None: PyTorch). With LOGP_CACHE it stops: the cache holds the
    PyTorch engine's posteriors (evaluation only)."""
    v = os.environ.get(ENV) or None
    if v is not None and os.environ.get("LOGP_CACHE") not in (None, ""):
        raise ConfigError(reason=f"{ENV} with LOGP_CACHE: the cache holds the PyTorch engine's posteriors (evaluation "
                                 "only)", setting=ENV)
    return v


def onnx_threads() -> int:
    """The ONNX engine's intra-op threads: OMP_NUM_THREADS, the variable PyTorch takes its CPU threads from (the
    portable read sets it from --threads); unset or not a positive number stops (rule 4: no machine-dependent
    default)."""
    v = os.environ.get(THREADS_ENV, "")
    if not v.isdigit() or int(v) < 1:
        raise ConfigError(reason=f"{ENV} needs {THREADS_ENV} (the CPU threads onnxruntime runs with), not {v!r}",
                          setting=THREADS_ENV)
    return int(v)


def engine_settings(onnx: str | Path | None) -> tuple[str, EN.CPU]:
    """face_infer's device and CPU settings for its engine: the ONNX engine on the cpu with OMP_NUM_THREADS threads
    (onnx_threads); PyTorch on cuda when a GPU is visible, else the cpu (tests), with PyTorch's threads."""
    if onnx is not None:
        return "cpu", EN.CPU(onnx_threads())
    import torch
    return ("cuda" if torch.cuda.device_count() else "cpu"), EN.CPU(torch.get_num_threads())


SHA1_ENV = "READER_SHA1"     # face.pt's SHA-1 when an ONNX-only portable release ships no face.pt (IDEAS I-586)


def reader_sha1(mdir: str | Path, onnx: str | Path | None) -> str:
    """The SHA-1 of the reader's weights: MDIR's face.pt; for the ONNX engine (ONNX given) of a model folder shipped
    without face.pt (an ONNX-only portable release, IDEAS I-586) READER_SHA1, which the portable read takes from the
    release's manifest. With both, they must agree; with neither, it stops."""
    face, given = Path(mdir) / "face.pt", os.environ.get(SHA1_ENV) or None
    if face.is_file():
        sha = EN.sha1_file(face)
        if given is not None and given != sha:
            why = f"{SHA1_ENV}={given[:10]}, but {face} is SHA-1 {sha[:10]}"
            if onnx is not None:
                why += (". Portable periods can share weights. Run 'cuneiform setup --verify' and repair "
                        "the shared PyTorch pack with 'cuneiform setup --from PACK_FOLDER_OR_URL'.")
            raise ConfigError(reason=why, setting=SHA1_ENV)
        return sha
    if onnx is None:
        raise MissingInputError(reason=f"{face} missing: PyTorch reads face.pt (the ONNX engine, READER_ONNX, reads "
                                       "without it)", path=str(face))
    if given is None:
        raise MissingInputError(reason=f"{face} missing: give the SHA-1 of the weights {onnx} was exported from in "
                                       f"{SHA1_ENV}", path=str(face))
    return given


def load_engine(mdir: str | Path, n_out: int, device: str, onnx: str | Path | None,
                cpu: EN.CPU) -> TorchFaceCTC | OnnxFaceCTC:
    """The reader of model dir MDIR on its engine: face_ctc.load_model on DEVICE (PyTorch) when ONNX is None, else
    the ONNX file ONNX on the CPU (CPU), checked to be an export of the weights reader_sha1 names (MDIR's face.pt, or
    READER_SHA1); the same guards (a label prior stops)."""
    if onnx is None:
        from cuneiform.reader import face_ctc as F
        return TorchFaceCTC(F.load_model(mdir, n_out, device), device)
    if device != "cpu":
        raise ConfigError(reason=f"the ONNX engine runs on the cpu, not {device}")
    if FA.model_prior(mdir) is not None:
        raise ConfigError(reason=f"{mdir} was trained with a label prior (CTC_PRIOR): its read path was removed (IDEAS "
                                 "I-259)", setting="CTC_PRIOR")
    try:
        return OnnxFaceCTC(onnx, reader_sha1(mdir, onnx), cpu)
    except EN.EngineError as e:
        raise CuneiformError(reason=str(e)) from None


def engine_record(net: object) -> dict[str, Any]:
    """What config.json records of the engine: {"engine": the ONNX file's record} when NET is the ONNX engine, else
    nothing (PyTorch, as every config before I-546)."""
    return {"engine": net.info} if isinstance(net, OnnxFaceCTC) else {}
