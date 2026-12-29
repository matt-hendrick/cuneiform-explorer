"""The per-epoch weight files of a train_face.py run (KEEP_EPOCHS=k: IDEAS I-063, checkpoint averaging; I-374): each
epoch's weights as OUT_DIR/face_ep{N}.pt, only the last k kept on disk, listed in meta.json ("keep_epochs",
"epoch_files"; "keep_epochs_from" when keeping started at a resume) for scripts/recog/average_checkpoints.py. They
only save files: the weights trained are the same with or without them (tests/recog/test_checkpoint_averaging.py). A resume
needs the k its state.pt was written with, except that a state.pt written without KEEP_EPOCHS may be resumed with it
(a later stage of a job split at its gates, I-374): the files then start at the resumed epoch."""
from __future__ import annotations

from typing import Any, TYPE_CHECKING
from cuneiform.errors import CheckFailedError, ConfigError, StaleArtifactError

if TYPE_CHECKING:
    from pathlib import Path


def gate_record(verdict: dict[str, Any], model: str) -> dict[str, Any]:
    """I-454 records two state hashes together. A partial pair never supplies a readable endpoint."""
    if verdict.get("card") != "I-454":
        return verdict.get("checkpoint") or {}
    pair = verdict.get("checkpoints") or {}
    if verdict.get("verdict") != "EPOCH THREE READY" or len(pair) != 2:
        return {}
    if any(c.get("model") != m or c.get("epoch") != 3 or not c.get("sha256") for m, c in pair.items()):
        return {}
    return pair.get(model, {})


def parse_keep_epochs(v: str | None, epochs: int) -> int:
    """KEEP_EPOCHS (IDEAS I-063): unset -> 0 (off); otherwise an integer in [1, epochs]. Anything else stops."""
    if v is None:
        return 0
    try:
        k = int(v)
    except ValueError:
        raise ConfigError(subject=f"KEEP_EPOCHS={v!r}", reason="expected an integer number of epochs",
                          setting="KEEP_EPOCHS") from None
    if not 1 <= k <= epochs:
        raise ConfigError(subject=f"KEEP_EPOCHS={v!r}", reason=f"must be between 1 and the {epochs} training epochs",
                          setting="KEEP_EPOCHS")
    return k


def epoch_file(out: Path, ep: int) -> Path:
    return out / f"face_ep{ep}.pt"


def kept_epoch_files(out: Path) -> dict[int, Path]:
    """{epoch: path} of the face_ep{N}.pt files in out."""
    got = {}
    for f in out.glob("face_ep*.pt"):
        n = f.stem[len("face_ep"):]
        if n.isdigit():
            got[int(n)] = f
    return got


def kept_range(last: int, k: int, first: int = 1) -> list[int]:
    """The epochs whose files KEEP_EPOCHS=K leaves after epoch LAST: max(FIRST, LAST-K+1) .. LAST (FIRST: the first
    epoch whose file was written). One rule for the pruning below and for a reader of a stopped run's files
    (average_checkpoints.py on a run ended at its gate, I-399)."""
    return list(range(max(first, last - k + 1), last + 1))


def prune_epoch_files(out: Path, last: int, k: int, first: int = 1) -> list[int]:
    """Delete face_ep{N}.pt for N <= last - k and for N > last (a later epoch's file left by a run killed before its
    state.pt was written); return the epochs left, which must be exactly max(first, last-k+1) .. last (stops
    otherwise). FIRST: the first epoch whose file was written (a run that started keeping at a resume, I-374)."""
    for e, f in kept_epoch_files(out).items():
        if e <= last - k or e > last:
            f.unlink()
    left = sorted(kept_epoch_files(out))
    want = kept_range(last, k, first)
    if left != want:
        raise CheckFailedError(subject=f"KEEP_EPOCHS={k}", reason=f"{out} holds epoch files {left} after epoch {last}, "
                                                                 f"expected {want}", check="agreement")
    return left


def resume_keep_from(state: dict[str, Any], out: Path, keep_k: int, start: int) -> int:
    """The first epoch whose file is kept, for a resume after epoch START of a state.pt (STATE) with KEEP_EPOCHS=KEEP_K:
    the state's own (1, or its "keep_from"); START + 1 when the state was written without KEEP_EPOCHS and this run
    sets it (I-374: keeping starts here, printed); stops when the state was written with another k (or with one and
    this run sets none). Then checks the files on disk against it (prune_epoch_files)."""
    st_k = state.get("keep_epochs", 0)
    if st_k == 0 and keep_k:
        first = start + 1
        print(f"KEEP_EPOCHS={keep_k}: state.pt was written without it; the epoch files start at epoch {first} "
              "(recorded in meta.json keep_epochs_from)", flush=True)
    elif st_k != keep_k:
        raise StaleArtifactError(reason=f"{out}/state.pt was written with another KEEP_EPOCHS: rerun with the same "
                                        "settings", path=f"{out}/state.pt")
    else:
        first = state.get("keep_from", 1)
    if keep_k:
        prune_epoch_files(out, start, keep_k, first)   # drops a file of an epoch the kill cut short; checks the rest
    return first


def state_fields(keep_k: int, first: int) -> dict[str, int]:
    """What state.pt records of KEEP_EPOCHS (nothing when off), so a resume keeps the same files."""
    return {"keep_epochs": keep_k, **({"keep_from": first} if first > 1 else {})} if keep_k else {}


def meta_fields(out: Path, epochs: int, keep_k: int, first: int, hist: dict[int, float]) -> dict[str, Any]:
    """What meta.json records of KEEP_EPOCHS at the end of training (nothing when off): k, the first epoch kept when
    keeping started at a resume, and the files left on disk (epoch, file, its val SER), checked."""
    if not keep_k:
        return {}
    return {"keep_epochs": keep_k, **({"keep_epochs_from": first} if first > 1 else {}),
            "epoch_files": [{"epoch": e, "file": epoch_file(out, e).name, "ser": hist.get(e)}
                            for e in prune_epoch_files(out, epochs, keep_k, first)]}
