"""What a training checkpoint records, read without torch: train_face.py's OUT_DIR/state.pt (written after every
epoch, removed at the end; a run stopped at a gate, STOP_AFTER, keeps it and has no meta.json yet).

state.pt is a torch zip archive whose <name>/data.pkl holds the checkpoint dict: the weights and optimiser state as
tensors (left unloaded here: every torch object is a placeholder and no storage is read) and the plain records beside
them: "ep" (the epochs done), "best" (the best val SER so far), "hist" ({epoch: val SER}), "lineage" (what meta.json
"lineage" will hold: data dirs with fingerprints, inits, encoder_init, exclusions, ancestors), "val_pids", "keep",
"periods", "blank_init" and the options a resume must match. The registry reads it for a model that is still
training or stopped at a gate (registry.model_tables: lineage source "state.pt"), so the viewer and reg.py show its
recipe instead of "unknown" (2026-12-02: mp-face-20, the I-081 ConvNeXt trunk, between its gates).

Only plain Python values and the torch classes (as placeholders) are unpickled: anything else stops (StateError)."""
from __future__ import annotations

import builtins
import collections
import io
import pickle
import zipfile
from pathlib import Path

# the records read (the rest, the weights, optimiser, scheduler and RNG state, are dropped)
RECORDS = ("ep", "best", "hist", "lineage", "val_pids", "sel_pids", "keep", "keep_epochs", "keep_from", "periods",
           "period_balance", "period_hist", "blank_init", "channels_last", "batch_shape", "masking", "augment", "wildcard_ctc",
           "collapse_guard", "intermediate_ctc")
_PLAIN = {("collections", "OrderedDict"): collections.OrderedDict,
          **{("builtins", n): getattr(builtins, n)
             for n in ("set", "frozenset", "tuple", "list", "dict", "slice", "complex", "bytearray")}}


class StateError(ValueError):
    """state.pt cannot be read as a train_face checkpoint (not a torch zip, no data.pkl, or a class not expected)."""


class _Torch:
    """A torch object (a tensor, storage, size, device): not loaded."""

    def __init__(self, *_a: object, **_k: object) -> None:
        pass

    def __call__(self, *_a: object, **_k: object) -> _Torch:
        return _Torch()

    def __setstate__(self, _state: object) -> None:
        pass


class _Reader(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if module == "torch" or module.startswith("torch."):
            return _Torch()
        if (module, name) in _PLAIN:
            return _PLAIN[(module, name)]
        raise pickle.UnpicklingError(f"unexpected class {module}.{name}")

    def persistent_load(self, _pid: object) -> None:  # strict-ok: unused-member pickle's hook: a tensor's storage, never read
        return None


def read(path: Path | str) -> dict:
    """The checkpoint's records (RECORDS present in it) of state.pt at PATH."""
    p = Path(path)
    try:
        with zipfile.ZipFile(p) as z:
            pk = [n for n in z.namelist() if n.endswith("/data.pkl") and n.count("/") == 1]
            if len(pk) != 1:
                raise StateError(f"{p}: no single <name>/data.pkl in the archive ({len(pk)} found)")
            st = _Reader(io.BytesIO(z.read(pk[0]))).load()   # the pickle entry only (small); tensors stay unread
    except (zipfile.BadZipFile, pickle.UnpicklingError, EOFError) as e:
        raise StateError(f"{p}: not a train_face checkpoint ({e})") from None
    if not isinstance(st, dict):
        raise StateError(f"{p}: the checkpoint is a {type(st).__name__}, not a dict")
    return {k: st[k] for k in RECORDS if k in st}
