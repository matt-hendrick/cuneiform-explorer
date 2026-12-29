"""face_infer's LOGP_CACHE entries (evaluation only; IDEAS I-360, I-453): one region's model output at one line count,
with the SHA-1 of the model (face.pt and vocab.json) and of the exact input sample, and the device that computed it.

An entry is read only when all three match (else the run stops: no cache mixes posteriors), so a read from the cache
decodes the very numbers the read that filled it decoded. The output is stored in its own precision: a GPU read's
bfloat16 (autocast) as its 16 bits, exact and half the disk of float32 (I-453: a val set's cache is GBs); float32
otherwise. LOGP_CACHE_DEVICE (I-453) names the device of the stored entries when it is not the reading process's (a
GPU read's cache decoded by CPU workers): the read is then read-only, and a region missing from the cache stops.
Numpy only (IDEAS I-546): the engines hand over float32 numpy logits; a bfloat16 read's values are exact in float32,
and their upper 16 bits are the bfloat16 bits stored (the same bytes as PyTorch's view of the bfloat16 tensor)."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
from cuneiform.errors import ConfigError, MissingInputError, StaleArtifactError

if TYPE_CHECKING:
    from typing import Any
    from pathlib import Path

ENV = "LOGP_CACHE_DEVICE"


def device_env(cache: str | None) -> str | None:
    """LOGP_CACHE_DEVICE as set (None: entries carry the reading process's device); it needs LOGP_CACHE."""
    dev = os.environ.get(ENV)
    if dev is not None and cache in (None, ""):
        raise ConfigError(reason=f"{ENV} names the device of LOGP_CACHE's posteriors: set LOGP_CACHE", setting=ENV)
    if dev is not None and dev not in ("cuda", "cpu"):
        raise ConfigError(subject=f"{ENV}={dev!r}", reason="cuda or cpu", setting=ENV)
    return dev


def read(f: Path, sha1: str | None, sample_sha1: str, device: str) -> tuple[np.ndarray, int, int]:
    """(the float32 output, its length, its grid width) of entry F, which must be for SHA1, SAMPLE_SHA1 and DEVICE."""
    z = np.load(f)
    if str(z["model_sha1"]) != sha1 or str(z["sample_sha1"]) != sample_sha1 or str(z["device"]) != device:
        raise StaleArtifactError(subject=f"LOGP_CACHE {f}", reason="made for another model (face.pt, vocab.json), input "
                                                                   f"sample or device ({z['device']}, not {device}); not "
                                                                   "mixing posteriors", path=str(f))
    y = z["y"]
    if "ydtype" in z.files and str(z["ydtype"]) == "bfloat16":      # stored as its 16 bits
        y = (y.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return y, int(z["len"]), int(z["wq"])


def refuse_miss(f: Path, cache_device: str | None) -> None:
    """A region missing from a read-only cache (LOGP_CACHE_DEVICE set) stops: nothing is computed on this device."""
    if cache_device is not None:
        raise MissingInputError(reason=f"LOGP_CACHE {f} missing: with {ENV}={cache_device} every region's posteriors "
                                       "must come from the cache (the read that filled it covered other regions, "
                                       "inputs or line counts)", path=str(f))


def write(f: Path, y: np.ndarray, meta: dict[str, Any], bf16: bool) -> np.ndarray:
    """Store the float32 output Y as entry F (atomically) with META (len, wq, model_sha1, sample_sha1, device) and
    return it, the copy the filling read decodes, so it and the reads from the cache decode the same numbers. BF16: Y's
    values are bfloat16 (a GPU read's autocast), stored as their 16 bits; one that is not stops."""
    y = np.ascontiguousarray(y, np.float32)
    bits = y.view(np.uint32)
    if bf16 and (bits & 0xFFFF).any():
        raise ValueError("LOGP_CACHE: bfloat16 output with values bfloat16 cannot hold")
    ys = (bits >> 16).astype(np.uint16).view(np.int16) if bf16 else y
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, y=ys, ydtype="bfloat16" if bf16 else "float32", **meta)
    tmp.replace(f)
    return y
