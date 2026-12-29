"""Each val tablet's counts and decodes per epoch (the owner, 2026-12-13; IDEAS I-626): train_face's epoch-end val pass
writes, beside meta.json, OUT_DIR/val_counts.json and OUT_DIR/val_decodes/, so two runs on the same val split can be
compared at any epoch with a paired tablet bootstrap (paired_lines: reg.py epochs A B --paired), and a later metric (line-level
omissions and insertions, numerals, names, sign F1, error overlap, subsets defined later) recomputed for any epoch,
without checkpoints. A diagnostic: always written, it holds the pass's own results and changes no draw, loss or weight;
the pass's per-period SER (meta.json "period_ser") is summed from the same counts.

val_counts.json: {"version", "run" (an id drawn at the run's fresh start, kept in state.pt), "finished" (set with the
last epoch's counts, just before meta.json is written), "from_epoch" (the first epoch held: after 1 when a resumed
state.pt had no files of its own, e.g. one written before them), "split": {pids_sha1, tablets, scored (val | selection),
val_from, val_split_from, ser (lenient, or the TRAIN_STRICT setting the edits were counted under)}, "vocab_sha1" (of
the vocabulary's itos, vocab.json with <blank> and <unk> first), "fields": FIELDS, "epochs": {epoch: {pid: [errors,
reference, period, sub, ins, del]}}}. errors and reference are the SER's own (edits of the decoded signs against the
target's, line breaks ignored; summed over the tablet's faces); period is the row's PERIODS name, null in a
single-period run; sub, ins and del split the lenient edit distance (one minimal alignment of the same sequences:
reference signs read as another, signs read where the reference has none, reference signs not read), so they sum to
errors except under TRAIN_STRICT.
val_decodes/ep{N}.parquet: one row per val face row (pid, file: the face set's image name, dir: its data dir's place in
DATA_DIR[,EXTRA_DIR ...], band: its FACE_BANDS band, 0 for an unbanded face; lines: the greedy decode the SER is
computed from, as vocab ids, one list per decoded line); val_decodes/gold.parquet the same for the targets the SER
counts against (the face's signs as the trainer encodes them, <unk> for a sign outside the vocabulary, split at <nl>).
Each parquet's metadata holds the run id and vocab_sha1. Under TRAIN_STRICT the counts are the strict ones, which the
stored decodes against the stored targets do not reproduce (the lenient SER they do, line breaks ignored).

Each epoch is written atomically after the val pass, before state.pt (the parquets first, then the JSON), so a killed
run keeps every epoch it has passed. A resume keeps the epochs up to its state's only from the files of the same run
(its state.pt's id; a later epoch, written before the kill reached state.pt, is dropped and recounted); a fresh start,
a resume of a state.pt from before the files, or a run with no val split removes another run's files rather than adopt
them. A model dir whose meta.json is not the files' run's (an unfinished run in a reused OUT_DIR) stops read()."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from cuneiform.errors import CheckFailedError, ConfigError, CuneiformError, MissingInputError, StaleArtifactError
from cuneiform.ondisk_vocab import VocabFile

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

FILE = "val_counts.json"
DECODES = "val_decodes"
VERSION = 1
FIELDS = ["errors", "reference", "period", "sub", "ins", "del"]
KEY = ["pid", "file", "dir", "band"]   # a val face row
STATE_KEY = "val_counts_run"       # state.pt's copy of the run id


def split_record(pids: set[str], scored: str, val_from: str, split_from: dict[str, Any] | None,
                 ser: str) -> dict[str, Any]:
    """The scored split's identity and the SER's kind: two runs compare only when pids_sha1 and ser agree."""
    return {"pids_sha1": hashlib.sha1("\n".join(sorted(pids)).encode()).hexdigest(), "tablets": len(pids),
            "scored": scored, "val_from": val_from, "val_split_from": split_from or None, "ser": ser}


def vocab_sha1(itos: list[str]) -> str:
    return hashlib.sha1(json.dumps(itos).encode()).hexdigest()


def clear(out: Path) -> None:
    """No earlier run's files left behind."""
    (Path(out) / FILE).unlink(missing_ok=True)
    if (Path(out) / DECODES).exists():
        shutil.rmtree(Path(out) / DECODES)     # a file held open stops the run here, before any epoch
    for p in Path(out).glob(f"{FILE}.tmp*"):
        p.unlink()


def _replace(tmp: Path, path: Path) -> None:
    for i in range(120):               # Windows: a reader holding the file open refuses the rename for a while
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 119:
                raise
            time.sleep(0.5)


def _epoch_of(p: Path) -> int | None:
    m = re.fullmatch(r"ep(\d+)\.parquet", p.name)
    return int(m.group(1)) if m else None


def face_key(r: dict[str, Any]) -> tuple[str, str, int, int]:
    """A val row's KEY: an unbanded row is band 0."""
    return str(r["pid"]), str(r["file"]), int(r["dir"]), int(r["band_of"][0]) if "band_of" in r else 0


class Recorder:
    """The run's files. SPLIT: split_record (no tablet: nothing is recorded and earlier files go); ITOS: the vocabulary;
    RESUME: (the state's epoch, its run id: None for a fresh start or a state.pt from before the files, which draws a
    new id); the epochs up to that epoch are kept only when the files are that run's. EPOCHS: the run's last epoch."""

    def __init__(self, out: Path, split: dict[str, Any], itos: list[str], resume: tuple[int, str | None], epochs: int) -> None:
        import pyarrow  # noqa: F401  (here, so a broken install stops the run before its first epoch)
        start, run = resume
        self.path, self.dec, self.itos, self.epochs = Path(out) / FILE, Path(out) / DECODES, itos, epochs
        self.stoi, self.nl = {t: i for i, t in enumerate(itos)}, itos.index("<nl>")
        self.run, self.on = run or uuid.uuid4().hex, split["tablets"] > 0
        self.faces: list[tuple[Any, ...]] = []         # the current pass: (key, decoded lines, target ids) per face row
        self.tabs: dict[str, list[Any]] = {}           # and FIELDS per tablet
        self.rec: dict[str, Any] = {"version": VERSION, "run": self.run, "finished": False, "from_epoch": start + 1,
                                    "split": split,
                                    "vocab_sha1": vocab_sha1(itos), "fields": FIELDS, "epochs": {}}
        has = run is not None and start > 0 and self.path.exists()
        old = json.loads(self.path.read_text(encoding="utf-8")) if has else None
        if not (self.on and old is not None and old.get("run") == run):
            clear(out)
            if self.on:
                self.dec.mkdir(exist_ok=True)
            return
        if (old["split"]["pids_sha1"], old["split"]["ser"], old["vocab_sha1"]) != (
                split["pids_sha1"], split["ser"], self.rec["vocab_sha1"]):
            raise StaleArtifactError(reason=f"{self.path} was written by this run for another val split, SER or "
                                            f"vocabulary ({old['split']}): this resume has {split}",
                                     path=str(self.path))
        self.rec["epochs"] = {e: c for e, c in old["epochs"].items() if int(e) <= start}
        self.rec["from_epoch"] = old["from_epoch"]
        self._save()                                   # the dropped epochs leave the JSON before their parquets go
        self.dec.mkdir(exist_ok=True)
        for p in [*self.dec.glob("*"), *self.path.parent.glob(f"{FILE}.tmp*")]:
            if ".tmp" in p.name or (_epoch_of(p) or 0) > start:
                p.unlink()

    def face(self, row: dict[str, Any], lines: list[list[tuple[str, float]]], tgt: list[int]) -> list[str]:
        """Note a val face row's decode and target; its decoded signs, line breaks ignored (the SER's hypothesis)."""
        self.faces.append((face_key(row), [[self.stoi[s] for s, _ in line] for line in lines], tgt))
        return [s for line in lines for s, _ in line]

    def count(self, row: dict[str, Any], d: int, ref: list[str], hyp: list[str]) -> int:
        """Add a face row's SER edits D of HYP against REF (both line breaks ignored) to its tablet, with the lenient
        alignment's substitutions, insertions and deletions; D."""
        from rapidfuzz.distance import Levenshtein
        t = self.tabs.setdefault(str(row["pid"]), [0, 0, row.get("period"), 0, 0, 0])
        tags = [o.tag for o in Levenshtein.editops(ref, hyp)]
        for i, v in ((0, d), (1, len(ref)), (3, tags.count("replace")), (4, tags.count("insert")),
                     (5, tags.count("delete"))):
            t[i] += v
        return d

    def period_ser(self) -> dict[str, float]:
        """The current pass's SER per PERIODS period (empty in a single-period run), sorted by period."""
        pe: dict[str, list[int]] = {}
        for e, n, p, *_sid in self.tabs.values():
            if p is not None:
                s = pe.setdefault(p, [0, 0])
                s[0] += e
                s[1] += n
        return {p: e / max(1, n) for p, (e, n) in sorted(pe.items())}

    def _write(self, rows: list[tuple[Any, ...]], path: Path) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        cols = list(zip(*rows)) if rows else [[]] * 5
        t = pa.table({**{k: list(c) for k, c in zip(KEY, cols[:4])},
                      "lines": pa.array(list(cols[4]), pa.list_(pa.list_(pa.int32())))})
        t = t.replace_schema_metadata({"run": self.run, "vocab_sha1": self.rec["vocab_sha1"]})
        tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
        pq.write_table(t, tmp, compression="zstd")
        _replace(tmp, path)

    def add(self, epoch: int) -> None:
        """Write the current pass as EPOCH's (nothing without a val split) and start the next."""
        if not self.on:
            return
        rows = sorted(self.faces, key=lambda x: x[0])
        if not (self.dec / "gold.parquet").exists():
            gold = []
            for k, _h, tgt in rows:
                lines: list[list[int]] = [[]]
                for i in tgt:
                    lines.append([]) if i == self.nl else lines[-1].append(i)
                gold.append((*k, lines))
            self._write(gold, self.dec / "gold.parquet")
        self._write([(*k, h) for k, h, _t in rows], self.dec / f"ep{epoch}.parquet")
        self.rec["epochs"][str(epoch)] = dict(sorted(self.tabs.items()))
        self.rec["finished"] = epoch == self.epochs
        self._save()
        self.faces, self.tabs = [], {}

    def _save(self) -> None:
        tmp = self.path.with_name(f"{FILE}.tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.rec, separators=(",", ":")), encoding="utf-8", newline="\n")
        _replace(tmp, self.path)


def read(model_dir: Path | str) -> dict[str, Any]:
    """A run's val_counts.json; a missing one, or one beside a meta.json of another run, stops (rule 4)."""
    d = Path(model_dir)
    if not (d / FILE).exists():
        raise MissingInputError(subject=str(model_dir), reason=f"no {FILE} (trained before per-tablet val counts, or "
                                                               "no val split)", path=str(d / FILE))
    rec = json.loads((d / FILE).read_text(encoding="utf-8"))
    if (d / "meta.json").exists() and not rec["finished"]:
        from . import ondisk as OD
        if OD.ModelMeta.read(d / "meta.json").as_dict().get("failed"):
            raise CuneiformError(subject=str(model_dir), reason=f"the run failed (meta.json \"failed\"): its {FILE} "
                                                                f"stops at its last epoch")
        raise StaleArtifactError(subject=str(model_dir), reason=f"{FILE} is an unfinished run's, its meta.json an "
                                                                "earlier run's (a reused OUT_DIR)", path=str(d / FILE))
    return rec


def same_split(a: dict[str, Any], b: dict[str, Any]) -> str | None:
    """Why two runs' files cannot be paired (None: they can)."""
    if a["split"]["pids_sha1"] != b["split"]["pids_sha1"]:
        return f"the val splits differ ({a['split']} vs {b['split']})"
    if a["split"]["ser"] != b["split"]["ser"]:
        return f"the SERs were counted differently ({a['split']['ser']} vs {b['split']['ser']})"
    return None


def decodes(model_dir: Path | str, epoch: int) -> pd.DataFrame:
    """One epoch's decodes joined to the gold, as sign names: a DataFrame (pid, file, dir, band, hyp, ref), hyp and ref
    a list of lines, each a list of sign names. The run's vocab.json must be the one the files were written with; a
    missing file or epoch stops."""
    import pyarrow.parquet as pq
    d, rec = Path(model_dir), read(model_dir)
    itos = ["<blank>", "<unk>"] + VocabFile.read(d / "vocab.json")
    if vocab_sha1(itos) != rec["vocab_sha1"]:
        raise StaleArtifactError(reason=f"{d}/vocab.json is not the vocabulary {DECODES} was written with",
                                 path=f"{d}/vocab.json")
    ep = d / DECODES / f"ep{epoch}.parquet"
    if not ep.exists():
        raise MissingInputError(subject=str(d), reason=f"no {DECODES}/ep{epoch}.parquet", path=str(ep))
    names = lambda ls: [[itos[i] for i in line] for line in ls]  # noqa: E731
    h = pq.read_table(ep).to_pandas()
    g = pq.read_table(d / DECODES / "gold.parquet").to_pandas()
    m = h.merge(g, on=KEY, suffixes=("_hyp", "_ref"))
    if len(m) != len(h) or len(m) != len(g) or m.duplicated(KEY).any():
        raise CheckFailedError(subject=str(d), reason=f"epoch {epoch}'s face rows are not the gold's one to one",
                               check="agreement")
    return cast("pd.DataFrame", m.assign(hyp=m.lines_hyp.map(names), ref=m.lines_ref.map(names))[[*KEY, "hyp", "ref"]])


def _rate(t: np.ndarray) -> float | None:
    return float(t[0] / t[1]) if t[1] else None


def paired_models(models_dir: Path | str, names: list[str], epoch: int | None = None,
                  periods: str | None = None) -> list[str]:
    """paired_lines of two models named under MODELS_DIR (reg.py epochs A B --paired), PERIODS comma-separated."""
    if len(names) != 2:
        raise ConfigError(reason=f"a paired comparison takes exactly two models, not {len(names)}")
    dirs = [Path(models_dir) / m for m in names]
    for m, d in zip(names, dirs):
        if not d.is_dir():
            raise MissingInputError(subject=str(m), reason=f"no such model under {models_dir}", path=str(d))
    return paired_lines(*dirs, epoch, periods.split(",") if periods is not None else None)


def paired_lines(a_dir: Path | str, b_dir: Path | str, epoch: int | None = None,
                 periods: list[str] | None = None) -> list[str]:
    """Two runs' val SER at one epoch (None: every epoch both files hold), paired by tablet: SER(A) - SER(B) with a 95%
    paired tablet-bootstrap interval (the same resampled tablets on both sides; formulafree.paired_diff, 2,000
    resamples, seed 0), overall and per period (PERIODS; none given: every period present when there are several).
    One line per epoch and period. It stops when either run lacks the file or the epoch (or the runs share no epoch),
    when the runs' val splits or SER kinds differ, or when an epoch's tablets, or a tablet's reference count or period,
    differ (other faces or targets). The interval covers tablet sampling only, not the spread between training runs;
    epoch N of two runs with different epoch counts sits at different points of their one-cycle schedules."""
    a, b = read(a_dir), read(b_dir)
    why = same_split(a, b)
    if why is not None:
        raise CheckFailedError(reason=f"{a_dir} and {b_dir} cannot be paired: {why}", check="agreement")
    if epoch is None:
        eps = sorted(set(a["epochs"]) & set(b["epochs"]), key=int)
        if not eps:
            raise CheckFailedError(reason=f"{a_dir} and {b_dir} share no epoch in {FILE} "
                                          f"({', '.join(a['epochs']) or 'none'} and {', '.join(b['epochs']) or 'none'})",
                                   check="agreement")
    else:
        eps = [str(epoch)]
        for d, r in ((a_dir, a), (b_dir, b)):
            if eps[0] not in r["epochs"]:
                raise MissingInputError(subject=str(d), reason=f"no epoch {epoch} in {FILE} (it holds "
                                                               f"{', '.join(r['epochs']) or 'none'})",
                                        path=str(Path(d) / FILE))
    return [ln for ep in eps for ln in _epoch_lines(ep, a["epochs"][ep], b["epochs"][ep], periods)]


def _epoch_lines(ep: str, ca: dict[str, list[Any]], cb: dict[str, list[Any]], periods: list[str] | None) -> list[str]:
    """paired_lines' lines of one epoch, CA and CB its counts in the two runs."""
    import numpy as np
    from .formulafree import paired_diff
    if set(ca) != set(cb):
        raise CheckFailedError(subject=f"epoch {ep}", reason=f"the runs scored different tablets ({len(ca)} and "
                                                            f"{len(cb)})", check="agreement",
                               ids=tuple(sorted(set(ca) ^ set(cb))))
    pids = sorted(ca)
    other = [p for p in pids if ca[p][1] != cb[p][1] or ca[p][2] != cb[p][2]]
    if other:
        raise CheckFailedError(subject=f"epoch {ep}", reason=f"{len(other)} tablets have another reference or period "
                                                            f"in the two runs (other faces or targets, e.g. "
                                                            f"{other[:3]}): the runs did not score the same data",
                               check="agreement", ids=tuple(other))
    have = sorted({ca[p][2] for p in pids if ca[p][2] is not None})
    if periods is not None and set(periods) - set(have):
        raise ConfigError(reason=f"no tablets of {sorted(set(periods) - set(have))} (periods present: "
                                 f"{have or 'none'})")
    out = []
    for name in ["all", *(periods if periods is not None else have if len(have) > 1 else [])]:
        sub = [p for p in pids if name == "all" or ca[p][2] == name]
        A = np.array([ca[p][:2] for p in sub], float)
        B = np.array([cb[p][:2] for p in sub], float)
        if not A[:, 1].sum():
            raise CuneiformError(subject=f"epoch {ep} {name}", reason="no reference sign, no SER")
        d, lo, hi, dropped = paired_diff(B, A, _rate)        # stat(second) - stat(first): SER(A) - SER(B)
        out.append(f"epoch {ep} {name}: SER A {_rate(A.sum(0)):.4f}, B {_rate(B.sum(0)):.4f}; A - B {d:+.4f} "
                   f"[{lo:+.4f}, {hi:+.4f}] over {len(sub)} tablets"
                   + (f" ({dropped} resamples with no reference sign left out)" if dropped else ""))
    return out
