"""What a DETR_DIR holds: plain detector output, or detector output with the sparse faces re-detected (IDEAS I-118).

The eBL detector (scripts/ext/ebl_detr_hf.py) writes one <stem>.json per face crop, each recording the
`test_scale` it ran at and its `score_thr`. Sparse-face re-detection (scripts/ext/sparse_redetect.py, FINDINGS §86
item 24) replaces the box file of each face with < 3 boxes by a re-run at twice the resolution when that one reaches
3 boxes, in a separate directory <OUT_DIR>_up2, and writes RECORD there saying what it did.

summarize(DETR_DIR) reads the box files themselves (not the directory name), so a read (scripts/recog/face_infer.py
records it in config.json) and a comparison (scripts/metrics/paired_ci.py) can tell which kind of input a run used.
kind(summary) is the string two arms must share to read alike; a re-detection made on cuda names its device there
(IDEAS I-310), so a cuda re-detection and a cpu one never pass as the same input unawares.

Each box file records the detector backend that wrote it (IDEAS I-334): "transformers" (scripts/ext/ebl_detr_hf.py,
the port in cuneiform.detr_hf: DETECTOR, the one backend that detects since I-493 removed the WSL route) or, in the
folders written before, "mmdet-wsl" (df9c0b00b4:scripts/ext/ebl_detr_infer.py in WSL); a file without the field was
written before I-334, by the WSL route, and counts as mmdet-wsl. Those folders still read, as files. summarize() counts them; kind() names a backend other than
mmdet-wsl, so two arms read from different backends never pass as the same input unawares (the string of every input
made by WSL stays as it was). The transformers backend also records the engine that ran it (IDEAS I-546): "engine"
"torch" or {"engine": "onnx", ...} (cuneiform.engines.record); a file without it ran on PyTorch. summarize() counts
them ("engines", only when an ONNX engine ran) and kind() names it, so the two engines' boxes never pass as one input
unawares.

Each box file records the checkpoint that made it (IDEAS I-389): "checkpoint_sha1", the SHA-1 of the weights file
(scripts/ext/ebl_detr_hf.py hashes the data root's ext/ebl_detr_weights/detr173_slim.pth; the WSL route hashed its
copy of the same file), and "checkpoint", its path. A read takes only boxes of the pinned checkpoint, CKPT_SHA1: checkpoint() (and summarize(), strict) stop on a box
file made by another checkpoint or recording none.

The folders written before I-389 are never rewritten: fee9c038fc:scripts/ext/detr_ckpt_backfill.py added one file
to each, STAMP (checkpoint.stamp: JSON, named so that no reader of <stem>.json box files takes it), which holds the SHA-1 of every box
file it covers. A stamp says either "established" (the pinned checkpoint, shown by re-detecting a sample of the folder
with it: "how") or "unknown" (it could not be shown: "reason"; owner's decision 2026-12-02, for the two folders the
backfill could not establish, nb_cdli_test and nb_ebl_val). A box file without its own record is taken only when a
stamp covers it unchanged; one changed or added since the stamp stops a read.

UNKNOWN_RULE (where the pin is checked, so every read sees it): a folder stamped unknown may be read, and the read
states it (summarize()/checkpoint() return "checkpoint_unknown", face_infer prints it and records it in config.json);
it is not regenerated now, but the next read of its set regenerates it with the pinned checkpoint first and reads the
new folder.

redetect_device() says which device the re-detection runs on (IDEAS I-310): --device, else RECIPE_REDETECT_DEVICE,
else the current recipe's REDETECT_DEVICE (one value in every period; recipefile.redetect_device_of reads it). No default.
Every detector pass that makes boxes (sparse_redetect.py full and run, the job library's detector steps) runs
DETECTOR (IDEAS I-334's switch, adopted with F-0141 and made unconditional by I-493: no recipe key, no --backend).

A finished whole-folder pass (sparse_redetect.py full) writes DONE (DEVICE.txt) into its folder: "<device> <backend>"
(since I-334's dispatch); a folder whose DEVICE.txt holds the device alone ("cuda") was finished before it, by the WSL
route, and reads as mmdet-wsl (as a box file without "backend" does). full_record() reads it, write_full_record()
writes it; every step that reuses a finished folder checks the backend it expects (another stops). A re-detection's
RECORD records its backend too ("backend", merge since I-334's dispatch; a record without it predates it and was
WSL's); the box files themselves say it either way (folder_backends).

Strict (the default, for reads): a box file without test_scale, several test scales without RECORD (a hand-merged
directory), or a directory that no longer matches its RECORD stops with DetrInputError. strict=False (for describing
old runs) reports such a directory instead of stopping."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

RECORD = "redetect.json"            # written by sparse_redetect.py merge into <OUT_DIR>_up2
PREPARED = "prepared.json"          # sparse_redetect.py redetect's record in <OUT_DIR>_sparse_ts1600 (IDEAS I-559)
MIN_BOXES = 3                       # face_infer's rule: fewer boxes and the box scale is not used
BASE_SCALE = (1333, 800)            # the detector's default --test-scale
REDETECT_SCALE = (2666, 1600)       # the re-detection's (§86 item 24)
DEVICES = ("cpu", "cuda")           # sparse_redetect.py --device (scripts/ext/ebl_detr_hf.py --device; I-310)
BACKENDS = ("mmdet-wsl", "transformers")   # the detector's "backend" field (IDEAS I-334)
WSL_BACKEND = BACKENDS[0]           # what a box file without "backend" (before I-334) was written by
DETECTOR = BACKENDS[1]              # the backend every detector pass runs (I-493: the WSL route is gone)
# a box folder's name by the backend that fills it (box_dir): the WSL folders keep their names; a set detected again by
# transformers goes to <folder>_trf (its re-detection to <folder>_trf_up2), never into a folder of record (F-0141)
BOX_SUFFIX = {"mmdet-wsl": "", "transformers": "_trf"}
DEVICE_ENV = "RECIPE_REDETECT_DEVICE"   # what `recipe.py env <period> read` assigns (recipe key REDETECT_DEVICE)
DONE = "DEVICE.txt"                 # sparse_redetect.py full's record of a finished folder: "<device> <backend>"
CKPT_FIELD = "checkpoint_sha1"      # the box file's record of the detector's weights (IDEAS I-389)
CKPT_SHA1 = "7ba7893b60009c42230946840b598c4d36d28530"   # detr173_slim.pth: the file detr_hf.CKPT_SHA256 pins (the
#                                     data root's copy and WSL's ~/ebl_detr/model one; the backfill's check)
STAMP = "checkpoint.stamp"          # the backfill's record of a folder written before I-389 (not *.json)
STAMP_STATUS = ("established", "unknown")
UNKNOWN = "checkpoint_unknown"      # what a read records when a folder's stamp says "unknown"
UNKNOWN_RULE = ("the detector checkpoint of these boxes is unknown (owner 2026-12-02: read with that stated, not "
                "regenerated now): regenerate the folder with the pinned checkpoint before the next read of its set "
                "and read the new folder")


class DetrInputError(Exception):
    pass


def scale_name(ts: Sequence[int]) -> str:
    return f"{ts[0]}x{ts[1]}"


def box_files(d: Path) -> list[Path]:
    return sorted(f for f in Path(d).glob("*.json") if f.name != RECORD)


def read_stamp(d: Path | str) -> dict[str, Any] | None:
    """Folder D's STAMP (the backfill's), checked, or None when it has none; a malformed one stops."""
    p = Path(d) / STAMP
    if not p.exists():
        return None
    st = json.loads(p.read_text(encoding="utf-8"))
    ok = (isinstance(st, dict) and st.get("status") in STAMP_STATUS and isinstance(st.get("files"), dict)
          and (st.get(CKPT_FIELD) == CKPT_SHA1 and st.get("how") if st.get("status") == "established"
               else st.get(CKPT_FIELD) is None and st.get("reason")))
    if not ok:
        raise DetrInputError(f"{p.as_posix()}: not a checkpoint stamp of the pinned checkpoint {CKPT_SHA1} "
                             f"(status {STAMP_STATUS}, files, and how or reason)")
    return st


def file_status(j: dict[str, Any], name: str, sha1: str, st: dict[str, Any] | None) -> str:
    """"pinned" (its own record), "stamped" (an established stamp covers it), "unknown" (an unknown stamp does), or
    why the box file J (NAME, its bytes' SHA1) is not of the pinned checkpoint."""
    got = j.get(CKPT_FIELD)
    if got is not None:
        return "pinned" if got == CKPT_SHA1 else f"made by checkpoint {got}, not the pinned {CKPT_SHA1} (detr_inputs.CKPT_SHA1)"
    if st is None or name not in st["files"]:
        return ("records no detector checkpoint and no checkpoint stamp covers it (written before I-389: "
                "fee9c038fc:scripts/ext/detr_ckpt_backfill.py)")
    if st["files"][name] != sha1:
        return f"changed since the folder's {STAMP} was written (its SHA-1 differs)"
    return "stamped" if st["status"] == "established" else "unknown"


def _loaded(d: Path) -> list[tuple[Path, dict[str, Any], str]]:
    out = []
    for f in box_files(d):
        b = f.read_bytes()
        out.append((f, json.loads(b.decode("utf-8")), hashlib.sha1(b).hexdigest()))
    return out


def _ckpt(d: Path, loaded: list[tuple[Path, dict[str, Any], str]]) -> tuple[dict[str, Any], str | None]:
    """(the checkpoint record of folder D's box files LOADED, why they are not all of the pinned checkpoint or of
    an unknown-stamped folder, or None). The record: {"checkpoint_sha1": CKPT_SHA1 when every file is the pinned
    checkpoint's, else None; "files", "stamped" (the files a stamp establishes) and, when a stamp says unknown,
    "checkpoint_unknown": {"files", "reason", "rule": UNKNOWN_RULE}}."""
    st = read_stamp(d)
    n: Counter[str] = Counter()
    bad: dict[str, list[str]] = {}
    for f, j, h in loaded:
        s = file_status(j, f.name, h, st)
        if s in ("pinned", "stamped", "unknown"):
            n[s] += 1
        else:
            bad.setdefault(s, []).append(f.name)
    rec = {CKPT_FIELD: CKPT_SHA1 if loaded and not n["unknown"] and not bad else None, "files": len(loaded),
           "stamped": n["stamped"]}
    if n["unknown"] and st is not None:              # (an unknown file always has its stamp)
        rec[UNKNOWN] = {"files": n["unknown"], "reason": st["reason"], "rule": UNKNOWN_RULE}
    err = None
    if bad:
        err = (f"{d.as_posix()}: box files not of the pinned detector checkpoint: "
               + "; ".join(f"{len(v)} {why} (e.g. {v[0]})" for why, v in sorted(bad.items())))
    return rec, err


def _unknown_of(ck: dict[str, Any], err: str | None) -> dict[str, Any]:
    return {UNKNOWN: ck[UNKNOWN]} if UNKNOWN in ck and not err else {}


def unknown_line(where: str, rec: dict[str, Any]) -> str | None:
    """The line a read prints for the checkpoint record REC of the box folder WHERE: None unless a stamp says
    unknown."""
    u = rec.get(UNKNOWN)
    if not u:
        return None
    return (f"{where}: detector checkpoint UNKNOWN for {u['files']} of {rec['files']} box files ({u['reason']}); "
            f"{u['rule']}")


def describe(s: dict[str, Any]) -> str:
    """What a read prints of its DETR_DIR summary S: kind(S), and the checkpoint UNKNOWN line when a stamp says so."""
    line = unknown_line("DETR_DIR", s)
    return kind(s) + (f"; {line}" if line else "")


def config_record(ck: dict[str, Any] | None) -> dict[str, Any]:
    """What config.json records of a box folder's checkpoint() CK (None: no folder): its SHA-1, why it is unknown when
    a stamp says so, and the backends that wrote its box files ("detr_backends", since I-334's dispatch; None with no
    folder: paired_ci.py's detector guard compares it) ("envelope"; "object_route" in reads made before I-599)."""
    ck = ck or {}
    return {"detr_checkpoint_sha1": ck.get(CKPT_FIELD), **({"detr_" + UNKNOWN: ck[UNKNOWN]} if ck.get(UNKNOWN) else {}),
            "detr_backends": ck.get("backends")}


def backends_of(loaded: Sequence[tuple[Path, dict[str, Any], str]]) -> dict[str, int]:
    """{backend: box files} of the box files LOADED (a file without "backend" counts as WSL_BACKEND); a backend not
    in BACKENDS stops (DetrInputError)."""
    n: Counter[str] = Counter()
    for f, j, _ in loaded:
        b = j.get("backend", WSL_BACKEND)
        if b not in BACKENDS:
            raise DetrInputError(f"{f}: detector backend {b!r}, not one of {BACKENDS}")
        n[b] += 1
    return dict(sorted(n.items()))


def box_dir(folder: str, backend: str) -> str:
    """The detector output folder of BACKEND for the folder named FOLDER (BOX_SUFFIX): FOLDER itself for mmdet-wsl,
    FOLDER_trf for transformers. An unknown backend stops (KeyError)."""
    return folder + BOX_SUFFIX[backend]


def folder_backends(d: Path | str) -> dict[str, int]:
    """{backend: box files} of box folder D (backends_of)."""
    return backends_of(_loaded(Path(d)))


def backend_tag(backends: Mapping[str, int] | None) -> str:
    """The backend part of a detector-input string: "" when every file is WSL_BACKEND's or none is recorded (the
    string of every input before I-334 stays as it was), else "; backend <b>[+<b>]" (kind(), and paired_ci.py's
    guard of the envelope and object folders)."""
    other = [b for b in (backends or {}) if b != WSL_BACKEND]
    return f"; backend {'+'.join(sorted(backends or {}))}" if other else ""


def checkpoint(detr_dir: Path | str) -> dict[str, Any]:
    """The checkpoint record (_ckpt) of the box folder DETR_DIR (ENVELOPE_DETR_DIR: the folder
    summarize() is not run on), after checking every box file is the pinned checkpoint's (its own record or an
    established stamp) or stamped unknown (UNKNOWN_RULE). Any other stops (DetrInputError). A folder with no box file
    holds no boxes to check: {"checkpoint_sha1": None, "files": 0, "stamped": 0} (a read that needs a file from it
    stops on the missing file)."""
    d = Path(detr_dir)
    loaded = _loaded(d)
    rec, err = _ckpt(d, loaded)
    if err:
        raise DetrInputError(err)
    return {**rec, "backends": backends_of(loaded)}


def input_checkpoints(dirs: dict[str, str | None]) -> dict[str, dict[str, Any] | None]:
    """{variable: checkpoint() of its folder, or None when the variable names no folder} for the box folders DIRS
    {variable: folder or None} a read takes besides DETR_DIR (ENVELOPE_DETR_DIR); a folder of
    another or no checkpoint stops (DetrInputError naming the variable). A folder stamped unknown is printed
    (unknown_line), so the read states it (UNKNOWN_RULE)."""
    out: dict[str, dict[str, Any] | None] = {}
    for var, d in dirs.items():
        try:
            ck = checkpoint(d) if d else None
        except DetrInputError as e:
            raise DetrInputError(f"{var}: {e}") from None
        line = unknown_line(var, ck) if ck else None
        if line:
            print(line, flush=True)
        out[var] = ck
    return out


def _redetect_problem(d: Path, rec: dict[str, Any] | None, scales: Counter[str], files: int) -> str | None:
    """Why folder D's re-detection record REC does not describe its box files (FILES, at SCALES), or None."""
    up = sum(n for s, n in scales.items() if s != scale_name(BASE_SCALE))
    if rec is None and len(scales) > 1:
        return (f"{d.as_posix()} mixes test scales {dict(scales)} but has no {RECORD}: a hand-merged re-detection. "
                f"Rebuild it with scripts/ext/sparse_redetect.py merge <base OUT_DIR>")
    if rec is not None and (rec["files"] != files or len(rec["replaced"]) != up):
        return (f"{d.as_posix()} changed after sparse_redetect.py merge wrote {RECORD} ({rec['files']} files, "
                f"{len(rec['replaced'])} re-detected; now {files} and {up}): run the merge again")
    return None


def summarize(detr_dir: Path | str, strict: bool = True) -> dict[str, Any]:
    d = Path(detr_dir)
    loaded = _loaded(d)
    if not loaded:
        raise DetrInputError(f"{d.as_posix()} holds no detector output")
    scales, thr, engines = Counter(), Counter(), Counter()
    for f, j, _ in loaded:
        if "test_scale" not in j:
            raise DetrInputError(f"{f} does not record its test_scale: detect it again (scripts/ext/sparse_redetect.py full)")
        scales[scale_name(j["test_scale"])] += 1
        thr[j.get("score_thr")] += 1
        e = j.get("engine", "torch")
        engines[e["engine"] if isinstance(e, dict) else e] += 1
    backends = backends_of(loaded)
    rec = json.loads((d / RECORD).read_text(encoding="utf-8")) if (d / RECORD).exists() else None
    ck, ckpt_err = _ckpt(d, loaded)
    out = {"dir": d.as_posix(), "files": len(loaded), "test_scales": dict(sorted(scales.items())),
           "score_thr": sorted(thr, key=str), "sparse_redetect": rec is not None, "backends": backends,
           CKPT_FIELD: None if ckpt_err else ck[CKPT_FIELD], **_unknown_of(ck, ckpt_err),
           **({"engines": dict(sorted(engines.items()))} if set(engines) - {"torch"} else {})}
    problem = ckpt_err or _redetect_problem(d, rec, scales, len(loaded))
    if problem:
        if strict:
            raise DetrInputError(problem)
        out["problem"] = problem
    if rec is not None:
        out["redetect"] = {k: rec[k] for k in ("base_dir", "redetect_dir", "test_scale", "min_boxes")}
        for k in ("device", "precision"):                # since I-310
            if k in rec:
                out["redetect"][k] = rec[k]
        out["sparse_faces"], out["redetected_faces"] = len(rec["sparse"]), len(rec["replaced"])
    return out


def kind(s: dict[str, Any]) -> str:
    """What two arms must share to read alike: plain output at one scale, or a re-detection and its parameters."""
    thr = ",".join(map(str, s["score_thr"]))
    by = backend_tag(s.get("backends"))                 # a summary before I-334: all WSL
    if s.get("engines"):                                # an ONNX engine ran (I-546)
        by += f"; engine {'+'.join(sorted(s['engines']))}"
    if s.get("sparse_redetect"):
        r = s["redetect"]
        dev = str(r.get("device") or "")
        # a cpu re-detection keeps the string of every read before I-310 (all of them ran on cpu)
        on = f" on {dev} ({r.get('precision')})" if dev.startswith("cuda") else ""
        return (f"sparse faces re-detected (< {r['min_boxes']} boxes, at {scale_name(r['test_scale'])}{on}; "
                f"score_thr {thr}{by})")
    if len(s["test_scales"]) > 1:
        return f"mixed test scales {s['test_scales']} without a record (score_thr {thr}{by})"
    return f"detector output at {next(iter(s['test_scales']))} (score_thr {thr}{by})"


# The parts of what two arms must share (kind): paired_ci's ALLOW_DETR_DIFF waives named parts (IDEAS I-618), so a
# job meaning to compare two engines still stops on a re-detection it did not mean
PARTS = ("redetect", "scale", "score_thr", "backend", "engine")


def parts(s: dict[str, Any]) -> dict[str, str]:
    """kind(S) by PARTS: two summaries have one kind exactly when every part is the same."""
    out = {"score_thr": ",".join(map(str, s["score_thr"])), "backend": backend_tag(s.get("backends")),
           "engine": f"engines {'+'.join(sorted(s['engines']))}" if s.get("engines") else "torch"}
    if s.get("sparse_redetect"):
        r = s["redetect"]
        dev = str(r.get("device") or "")
        on = f" on {dev} ({r.get('precision')})" if dev.startswith("cuda") else ""
        return {"redetect": f"sparse faces (< {r['min_boxes']} boxes){on}", "scale": scale_name(r["test_scale"]),
                **out}
    sc = s["test_scales"]
    return {"redetect": "none", "scale": f"mixed {sc} without a record" if len(sc) > 1 else str(next(iter(sc))), **out}


def redetect_device(explicit: str | None = None, env: Mapping[str, str] | None = None, *,
                    recipe: Callable[[], tuple[str, str]]) -> tuple[str, str]:
    """(device, where it came from) of the sparse re-detection (scripts/ext/sparse_redetect.py run; IDEAS I-310):
    EXPLICIT (its --device), else the environment's RECIPE_REDETECT_DEVICE (`recipe.py env <period> read`), else
    RECIPE(), the current recipe's REDETECT_DEVICE as the caller resolves it (recipefile.redetect_device_of: one value
    in every period, else ValueError), called only when needed. A device other than cpu / cuda stops (ValueError):
    there is no default device, and cuda never falls back to cpu (the detector stops when cuda is not usable). The
    recipe is the caller's to read (IDEAS I-417, cut C3): this module sits below the recipe and imports none of it."""
    env = os.environ if env is None else env
    if explicit is not None:
        dev, src = explicit, "--device"
    elif env.get(DEVICE_ENV):
        dev, src = env[DEVICE_ENV], DEVICE_ENV
    else:
        dev, src = recipe()
    if dev not in DEVICES:
        raise ValueError(f"re-detection device {dev!r} ({src}): cpu or cuda")
    return dev, src


def full_record(d: Path | str) -> tuple[str, str] | None:
    """(device, backend) of a folder sparse_redetect.py full finished (its DONE file), or None when it has none. A
    DONE holding the device alone was written before I-334's dispatch, by the WSL route (WSL_BACKEND). Anything else
    stops (DetrInputError)."""
    p = Path(d) / DONE
    if not p.is_file():
        return None
    parts = p.read_text(encoding="utf-8").split()
    dev, back = (parts[0], WSL_BACKEND) if len(parts) == 1 else (parts[0], parts[1]) if len(parts) == 2 else ("", "")
    if dev not in DEVICES or back not in BACKENDS:
        raise DetrInputError(f"{p.as_posix()}: {parts}, not '<device> <backend>' (devices {DEVICES}, backends "
                             f"{BACKENDS})")
    return dev, back


def write_detector_record(path: Path, text: str, *, newline: str | None = None) -> None:
    """Resume reads existing records before detection. Publish only closed files, leaving a .part if killed."""
    pending = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline=newline, dir=path.parent,
                                         suffix=".part", delete=False) as stream:
            pending = Path(stream.name)
            stream.write(text)
        pending.replace(path)
    except BaseException:
        if pending is not None:
            pending.unlink(missing_ok=True)
        raise


def write_full_record(d: Path | str, device: str, backend: str) -> None:
    """Write folder D's DONE, "<device> <backend>" (full_record reads it)."""
    if device not in DEVICES or backend not in BACKENDS:
        raise ValueError(f"{device!r} {backend!r}: a device of {DEVICES} and a backend of {BACKENDS}")
    write_detector_record(Path(d) / DONE, f"{device} {backend}\n", newline="\n")
