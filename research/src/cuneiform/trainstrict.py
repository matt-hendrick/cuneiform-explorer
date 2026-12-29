"""TRAIN_STRICT (IDEAS I-476, an experiment for the next trunk, I-472; unset: train_face as before): two silent drops of
train_face made explicit, neither changing the data or the loss.

  v1  (a) the val (or selection) SER of the epoch-end pass counts a gold sign outside the model's vocabulary as an
          error whatever the model emits: the reference is the gold sign names (strict_ref), not their vocabulary ids,
          so the hypothesis's <unk> never matches a gold <unk> (before: evaluate() compared ids, and <unk> = <unk>
          counted as read; the final scorer, score.py, compares names and never matched it). KEEP=best, the epoch gates
          and meta.json epoch_ser / period_ser read the strict SER; the lenient one is recorded beside it
          ("lenient_ser", "lenient_period_ser"), so a gate against a control trained without TRAIN_STRICT can be
          read like for like. I-476 measured the gap's bound on W's val split (val <unk> signs / val signs): at most
          .0008 in any period (OB), MB 0.
      (b) CTCLoss(zero_infinity=True) zeroes the loss of a face whose target needs more frames than its grid holds
          (its target length plus one blank between each adjacent equal pair, against (h // 16) x (w // 4) at the
          jittered, 16 x 4-cropped size), so the face trains nothing that step. Kept (a random jitter draw is no reason
          to stop a run), but counted before the loss, per epoch (faces, target signs), logged on the epoch line and
          recorded in meta.json "train_strict" "ctc_unalignable". I-476 measured W's training faces: none unalignable
          at the stored size, one NA face (K.4175 obverse, 54 px wide) in 2.6% of its jitter draws.
RESUME needs the same setting (state.pt "train_strict_version"; "train_strict" carries the counts). Recorded in meta.json "train_strict" and recipe env."""
from __future__ import annotations

from typing import TYPE_CHECKING

from cuneiform.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    import torch

VERSIONS = ("v1",)
NL = "<nl>"                 # facectc.NL (not imported: this module stays free of torch)


class StrictError(ValueError):
    """An unknown TRAIN_STRICT value, or a RESUME under another (rule 4: stop, never run another behaviour quietly)."""


def parse(v: str | None) -> str | None:
    """TRAIN_STRICT's value: None (unset: off) or a version of VERSIONS."""
    if v is None or v == "":
        return None
    if v not in VERSIONS:
        raise StrictError(f"TRAIN_STRICT={v!r}: expected one of {VERSIONS} (or unset)")
    return v


def setting(v: str | None) -> str | None:
    """parse for a script's start: an unknown value stops it (SystemExit with the reason)."""
    try:
        return parse(v)
    except StrictError as e:
        raise ConfigError(reason=str(e), setting="TRAIN_STRICT") from None


def strict_ref(signs: Sequence[str]) -> list[str]:
    """The reference of a face's strict SER: its gold sign names, <nl> left out (line breaks are ignored, as in the
    lenient count). A sign outside the vocabulary stays its own name, which no hypothesis token equals."""
    return [s for s in signs if s != NL]


def ctc_min_frames(ids: Sequence[int]) -> int:
    """The fewest frames CTC needs for target IDS: its length plus one blank between each adjacent equal pair."""
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


def frames(h: int, w: int) -> int:
    """FaceCTC's frames for a batch entry of valid size h x w (facectc.flatten_cells)."""
    return max(1, h // 16) * max(1, w // 4)


def unalignable(targets: Sequence[Sequence[int]], sizes: Sequence[tuple[int, int]]) -> list[int]:
    """The batch positions whose target needs more frames than the face's grid holds (CTC's loss is infinite there,
    and zero_infinity makes it 0)."""
    return [i for i, (t, (h, w)) in enumerate(zip(targets, sizes)) if ctc_min_frames(list(t)) > frames(h, w)]


class Counts:
    """One run's TRAIN_STRICT record: per epoch the unalignable training faces (and their target signs, <nl> not
    counted) and the lenient val SER beside the strict one (overall and per period); state.pt carries it across a
    RESUME."""

    def __init__(self, version: str, nl_id: int, state: dict[str, Any] | None = None) -> None:
        self.version, self.nl_id = version, nl_id
        st = state or {}
        self.unalignable: dict[int, dict[str, int]] = dict(st.get("ctc_unalignable", {}))
        self.lenient_ser: dict[int, float] = dict(st.get("lenient_ser", {}))
        self.lenient_period_ser: dict[int, dict[str, float]] = dict(st.get("lenient_period_ser", {}))
        self._faces = self._signs = 0
        self._val: dict[str, list[int]] = {}         # "all" and each period: [lenient edits, reference signs]

    def batch(self, targets: Sequence[Sequence[int]], sizes: Sequence[tuple[int, int]]) -> None:
        for i in unalignable(targets, sizes):
            self._faces += 1
            self._signs += sum(int(x) != self.nl_id for x in targets[i])

    def val(self, d_lenient: int, row: dict[str, Any], hyp: Sequence[str]) -> int:
        """One val face: its lenient edit count D_LENIENT kept for the record; the strict count returned."""
        ref = strict_ref(row["signs"])
        for k in ("all", *([row["period"]] if "period" in row else [])):
            e = self._val.setdefault(k, [0, 0]); e[0] += d_lenient; e[1] += len(ref)
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(ref, list(hyp))

    def end_epoch(self, ep: int) -> str:
        """Closes epoch EP's counts (the CTC count, and the lenient SER when a val pass ran); the epoch line's note."""
        self.unalignable[ep] = {"faces": self._faces, "signs": self._signs}
        note = f"; CTC-unalignable {self._faces} faces ({self._signs} signs; loss zeroed)"
        if self._val:
            ser = {k: e / max(1, n) for k, (e, n) in sorted(self._val.items())}
            self.lenient_ser[ep] = ser.pop("all")
            if ser:
                self.lenient_period_ser[ep] = ser
            note += f"; strict SER (a gold <unk> is never read; lenient {self.lenient_ser[ep]:.3f})"
        self._faces = self._signs = 0
        self._val = {}
        return note

    def record(self) -> dict[str, object]:
        return {"version": self.version, "ctc_unalignable": self.unalignable, "lenient_ser": self.lenient_ser,
                "lenient_period_ser": self.lenient_period_ser}


# ---- train_face's calls: each a no-op when TRAIN_STRICT is unset (counts None), so its main gains no branch --------
def counts(version: str | None, nl_id: int, state: dict[str, Any] | None = None) -> Counts | None:
    """The run's Counts (STATE: state.pt's "train_strict" on a RESUME), or None when TRAIN_STRICT is unset."""
    return Counts(version, nl_id, state) if version not in (None, "") else None


def count_batch(c: Counts | None, targets: Sequence[torch.Tensor], sizes: Sequence[tuple[int, int]]) -> None:
    """A training batch's unalignable faces (TARGETS: train_face's tensors)."""
    if c is not None:
        c.batch([t.tolist() for t in targets], sizes)


def val_distance(c: Counts | None, d: int, row: dict[str, Any], hyp: Sequence[str]) -> int:
    """The edit count evaluate() adds for a val face: D (lenient) when unset, else the strict count."""
    return d if c is None else c.val(d, row, hyp)


def epoch_note(c: Counts | None, ep: int) -> str:
    return "" if c is None else c.end_epoch(ep)


def state_field(c: Counts | None) -> dict[str, object]:
    """state.pt's entries ({} when unset): the version (train_face's RESUME compares "train_strict_version" with
    TRAIN_STRICT, as its other settings) and the record."""
    return {} if c is None else {"train_strict_version": c.version, "train_strict": c.record()}


def meta_field(c: Counts | None) -> dict[str, dict[str, object]]:
    """meta.json's entry ({} when unset)."""
    return {} if c is None else {"train_strict": c.record()}
