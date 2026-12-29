"""Re-detect sparse faces at twice the resolution (IDEAS I-095 (d), I-118; FINDINGS §86 item 24): a step of every
read job with NSCALE=detr.

The eBL detector resizes each crop to a short side of 800 px; on some faces it then finds < 3 signs and face_infer
falls back to the heuristic line count, which can be far off on a readable face (P387403: 2 lines against 17). Run at
`--test-scale 2666 1600`, the detector finds >= 3 signs on about half of those faces, and their box scale is closer
to the gold line count than the heuristic's. Reading OB val this way: +.003 F1, mostly P387403; ob-genres-val neutral.

The backend (IDEAS I-334): every detector pass of this script (run's re-detection, full) runs the transformers port,
scripts/ext/ebl_detr_hf.py in this Python (detr_inputs.DETECTOR; I-493 removed the WSL route, mmdet-wsl, whose box
folders still read). One folder is one backend: a base folder, a kept re-detection or a finished `full` folder of
another backend stops (no mixing, no silent reuse; WSL boxes are reproduced at a commit before I-493).
A read job calls, after the detector has run on the crops (IN_DIR -> OUT_DIR):
  run     [--device cpu|cuda] IN_DIR OUT_DIR
                            prepare, the detector on the sparse crops only, then merge. Read with
                            DETR_DIR=OUT_DIR_up2. With no sparse face the detector is not called and the merge still
                            records it.
                            The device (IDEAS I-310): --device, else RECIPE_REDETECT_DEVICE (`recipe.py env <period>
                            read`), else benchmark/current_recipe.json REDETECT_DEVICE (one value in every period;
                            cuda.detr_inputs.redetect_device). No default; cuda never falls back to cpu: the detector
                            stops when cuda is not usable (no GPU, too little free VRAM), and another GPU detector
                            blocks startup (as does an unidentified detector or an output conflict). Re-detections already in the re-detection directory are
                            kept, whatever made them (--skip-existing: a rebuilt _up2 equals the one reads used); only
                            missing ones are made on the device, and with none missing no detector starts. Missing
                            ones on another device than the kept ones' stop before the detector runs (check_one_device:
                            the message names both ways on: --device the set's device, or the directory moved away),
                            and so do base boxes or kept re-detections of another backend. The merge records the
                            device and precision the files report (redetect.json device, precision, devices) and the
                            backend (redetect.json backend), and stops on a cuda re-detection mixed with another device
                            or precision, or on base boxes or re-detections of another backend (delete the
                            re-detection directory to redo it on one).
The steps, for a job that runs the detector itself:
  prepare [--sparse-dir D] IN_DIR OUT_DIR
                            copy the crops of IN_DIR whose OUT_DIR box file holds < 3 boxes to IN_DIR_sparse, or D (a
                            crop that changed since an earlier prepare also loses its stale re-detection; D: a second
                            detector output of the same crops keeps its own sparse crops, IDEAS I-334)
  merge   OUT_DIR           OUT_DIR_up2 = OUT_DIR with each sparse face's box file replaced by its OUT_DIR_sparse_ts1600
                            file when that one holds >= 3 boxes, and OUT_DIR_up2/redetect.json recording what was done
                            (face_infer copies the summary into the run's config.json; paired_ci.py compares it:
                            a cuda re-detection reads as another input than a cpu one, detr_inputs.kind).
A box file missing from OUT_DIR, a sparse crop without a re-detection, or a re-detection of a different image size,
test scale or score threshold stops the step (no silent fallback).
The detector at its own scale over a whole crop folder (the plain boxes OUT_DIR that `run` starts from; IDEAS I-308,
as jobs/2026-11-28_i231-na-zeroshot.sh ran it inline):
  full    IN_DIR OUT_DIR
                            the detector on cuda (RECIPE_DETR_DEVICE) at score .3, --skip-existing (a killed run
                            resumes), then a check that every crop has its box file, none is extra and every one is the
                            backend's, and OUT_DIR/DEVICE.txt "cuda <backend>" (detr_inputs.full_record; "cuda" alone:
                            a WSL folder finished before I-334's dispatch). A folder finished on cuda by the backend is
                            left as it is; one finished by another backend stops. A detector already running
                            (ebl_detr_hf.py) stops it (not a second beside it).
Both detector passes (run's re-detection at 2x, full's base scale) go through one set of detector flags
(detector_flags) and one call (hf_detector).
On the CPU before a GPU job (IDEAS I-559: the CPU re-detection out of the GPU's slot; the I-544 backlog reads):
  seed    IN_DIR OUT_DIR --from SRC_IN SRC_OUT
                            OUT_DIR gets SRC_OUT's box file of every crop of IN_DIR byte-identical (SHA-1) to SRC_IN's
                            crop of that name. SRC_OUT must be a finished cuda pass of the backend (DEVICE.txt, read by
                            detr_inputs.full_record), and each file copied a cuda box file of the backend at score .3
                            (copied whole: its "image" names the crop it was made from). On 2026-12-12, all 7,789 Ur III
                            crops that i544_ur3 shares byte for byte with selftrain_pool_v1_ur3_vf0 had the same boxes
                            from both cuda passes. With every crop covered, OUT_DIR gets DEVICE.txt "cuda <backend>";
                            otherwise FULL_RUNNING.txt, and `full` detects the rest on cuda (--skip-existing). Each call
                            appends a line to OUT_DIR/SEEDED.txt.
  redetect [--device cpu|cuda] IN_DIR OUT_DIR
                            run's re-detection over the crops that have their base box file now (the others wait for
                            `full`). It records OUT_DIR_sparse_ts1600/prepared.json (detr_inputs.PREPARED: the base
                            files counted, the sparse faces, the device, the backend) and merges as run does when no
                            crop lacks its base file. `run` later re-detects only the sparse faces of the crops `full`
                            added (--skip-existing).
usage: sparse_redetect.py run [--device cpu|cuda] IN_DIR OUT_DIR | prepare IN_DIR OUT_DIR | merge OUT_DIR |
       full IN_DIR OUT_DIR | seed IN_DIR OUT_DIR --from SRC_IN SRC_OUT | redetect [--device cpu|cuda] IN_DIR OUT_DIR"""
from typing import Any
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from cuneiform.errors import CheckFailedError, ConfigError, CuneiformError, MissingInputError, StaleArtifactError
from cuneiform.detr_inputs import (DETECTOR, DEVICES, MIN_BOXES, PREPARED, RECORD, REDETECT_SCALE,
                                   WSL_BACKEND, DetrInputError, box_files, folder_backends, full_record,
                                   redetect_device, scale_name, write_detector_record, write_full_record)
from cuneiform.paths.data_root import REPO as ROOT
from cuneiform.settings import feature_flags as FF

HF_BACKEND = DETECTOR                # scripts/ext/ebl_detr_hf.py: the one backend every pass runs (I-493)


def _recipe_device() -> tuple[str, str]:
    """The current recipe's REDETECT_DEVICE, read only when no --device or RECIPE_REDETECT_DEVICE names one."""
    from cuneiform import recipefile as RF
    return RF.redetect_device_of(ROOT)


SCORE_THR = 0.3          # as every read's detector run (jobs/*: --score-thr 0.3); merge checks the base matches
CPU_THREADS = 4          # the CPU re-detection's torch threads (as since jobs/2026-11-25_detr-upscale.sh)
UNRECORDED = "unrecorded"   # a 2x file written before the detector recorded its device (I-187): every one of them
                            # ran --device cpu (jobs/2026-11-25_detr-upscale.sh, then this script), so it counts as cpu


def boxes(f: Path) -> int:
    return len(json.loads(f.read_text(encoding="utf-8"))["boxes"])


def sparse_dir(in_dir: Path, out_dir: Path) -> Path:
    """Where OUT_DIR's sparse crops go: beside IN_DIR, named after OUT_DIR (<crops>_sparse when the box folder has the
    crops' name, as every WSL folder; a second box folder of the same crops, transformers' <crops>_trf, keeps its own
    <crops>_trf_sparse and never rewrites the first's)."""
    return in_dir.parent / f"{out_dir.name}_sparse"


def redo_dir(out_dir: Path) -> Path:
    return Path(f"{out_dir}_sparse_ts{REDETECT_SCALE[1]}")


def merged_dir(out_dir: Path) -> Path:
    return Path(f"{out_dir}_up2")


def _sha(f: Path) -> str:
    return hashlib.sha1(f.read_bytes()).hexdigest()


def prepare(in_dir: Path, out_dir: Path, sparse: Path | None = None, partial: bool = False) -> list[str]:
    """SPARSE: where the sparse crops go (default sparse_dir(IN_DIR); --sparse-dir: a second detector output of the
    same crops, IDEAS I-334's transformers arm, keeps its own and never rewrites the first's). PARTIAL (redetect): a
    crop without its base box file is left for later instead of stopping the step."""
    sparse, redo = sparse or sparse_dir(in_dir, out_dir), redo_dir(out_dir)
    sparse.mkdir(parents=True, exist_ok=True)
    got = []
    for crop in sorted(in_dir.glob("*.jpg")):
        bf = out_dir / f"{crop.stem}.json"
        if not bf.exists():
            if partial:
                continue
            raise MissingInputError(reason=f"{bf} missing: run the detector on {in_dir} first", path=str(bf))
        if boxes(bf) < MIN_BOXES:
            dst = sparse / crop.name
            if not dst.exists() or _sha(dst) != _sha(crop):
                shutil.copy(crop, dst)
                (redo / f"{crop.stem}.json").unlink(missing_ok=True)     # a re-detection of the old crop is stale
            got.append(crop.stem)
    for old in sparse.glob("*.jpg"):                                     # no longer sparse (or no longer a crop)
        if old.stem not in got:
            old.unlink()
    return got


def devices_of(recs: list[dict[str, Any]], where: Path | str = "the re-detection directory") -> dict[str, Any]:
    """{device, precision, devices} of the re-detection files RECS (the sparse faces'): devices counts "<device>
    <precision>" ("unrecorded" for a file before I-187, counted as cpu); device / precision the one value, None with no
    file. A cuda re-detection mixed with another device or precision stops: a read could not say which device made
    its boxes."""
    n = Counter(f"{r['device']} {r.get('precision')}" if r.get("device") else UNRECORDED for r in recs)
    fam = {k.split()[0].split(":")[0] if k != UNRECORDED else "cpu" for k in n}
    if len(fam) > 1 or ("cuda" in fam and len(n) > 1):
        raise CheckFailedError(reason=f"the re-detections in {where} come from {dict(n)}: one device and precision "
                                      "per set. Move the files of the device the set should not have out of it and run "
                                      "again with `--device` the set's device, or move the whole directory away and "
                                      "run again to re-detect every sparse face on one", check="agreement")
    if not n:
        return {"device": None, "precision": None, "devices": {}}
    known = [k for k in n if k != UNRECORDED]
    dev, prec = (known[0].split(" ", 1) if len(known) == 1 else ("cpu", "fp32" if not known else "mixed"))
    return {"device": dev, "precision": prec, "devices": dict(sorted(n.items()))}


def one_backend(base: Counter[str], made: Counter[str], out_dir: Path, backend: str | None) -> str | None:
    """The one backend of OUT_DIR's box files (BASE) and its sparse faces' re-detections (MADE), each {backend: files}
    (a file without "backend" is WSL's); several, or another than BACKEND (the pass's, when given), stop: one DETR_DIR
    is one detector (IDEAS I-334). No file at all: BACKEND."""
    seen = set(base) | set(made)
    if len(seen) > 1 or (backend is not None and seen - {backend}):
        raise CheckFailedError(subject=str(out_dir),
                               reason=f"base boxes of {dict(base)}, re-detections of {dict(made)}"
                               + (f", this pass runs {backend}" if backend is not None else "") + ": one detector "
                               "backend per set (detect the base again with the backend, or delete the re-detection "
                               "directory and run again)", check="agreement")
    return next(iter(seen)) if seen else backend


def _redetection(r: Path, bf: Path, base: dict[str, Any]) -> dict[str, Any]:
    """The re-detection R of the sparse face whose base box file BF holds BASE: it must exist and have seen the same
    crop (image size) at REDETECT_SCALE and SCORE_THR; anything else stops."""
    if not r.exists():
        raise MissingInputError(reason=f"{r} missing: the sparse face {bf.stem} was not re-detected", path=str(r))
    rj = json.loads(r.read_text(encoding="utf-8"))
    if (rj.get("width"), rj.get("height")) != (base.get("width"), base.get("height")):
        raise StaleArtifactError(reason=f"{r} saw a {rj.get('width')}x{rj.get('height')} image, {bf} a "
                                        f"{base.get('width')}x{base.get('height')} one: not the same crop; delete {r} "
                                        "and re-run", path=str(r))
    if rj.get("test_scale") != list(REDETECT_SCALE) or rj.get("score_thr") != SCORE_THR:
        raise StaleArtifactError(subject=str(r), reason=f"test_scale {rj.get('test_scale')}, score_thr "
                                                        f"{rj.get('score_thr')}; expected {list(REDETECT_SCALE)}, "
                                                        f"{SCORE_THR}", path=str(r))
    return rj


def merge(out_dir: Path, requested: tuple[str, str] | None = None, backend: str | None = None) -> tuple[int, int]:
    """OUT_DIR_up2 and its record (module docstring); REQUESTED (device, where from), given by `run`, is recorded too
    (requested_device, device_from); a re-detection kept from before may have been made on another device: the record
    says which (device). BACKEND (`run`'s) must be every base file's and re-detection's (one_backend); the record
    names the one backend. An OUT_DIR that is missing or holds no box file stops (rule 4: never an empty _up2)."""
    redo, dst = redo_dir(out_dir), merged_dir(out_dir)
    if not out_dir.is_dir() or not box_files(out_dir):
        raise MissingInputError(subject=str(out_dir),
                                reason=f"{'no such folder' if not out_dir.is_dir() else 'no box file'}; run the "
                                       "detector first (nothing to merge)",
                                path=str(out_dir))
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.json"):                   # a derived directory: rebuilt whole, never partly stale
        old.unlink()
    sparse, replaced, made = [], [], []
    base_backends: Counter[str] = Counter()
    for bf in box_files(out_dir):
        base = json.loads(bf.read_text(encoding="utf-8"))
        base_backends[base.get("backend", WSL_BACKEND)] += 1
        if base.get("score_thr") != SCORE_THR:
            raise StaleArtifactError(subject=str(bf), reason=f"score_thr {base.get('score_thr')}, but the "
                                                             f"re-detection runs at {SCORE_THR}", path=str(bf))
        src = bf
        if len(base["boxes"]) < MIN_BOXES:
            sparse.append(bf.stem)
            r = redo / bf.name
            rj = _redetection(r, bf, base)
            made.append(rj)
            if len(rj["boxes"]) >= MIN_BOXES:
                src = r
                replaced.append(bf.stem)
        shutil.copy(src, dst / bf.name)
    back = one_backend(base_backends, Counter(r.get("backend", WSL_BACKEND) for r in made), out_dir, backend)
    dv = devices_of(made, redo)
    rec = {"script": "scripts/ext/sparse_redetect.py", "base_dir": out_dir.as_posix(), "redetect_dir": redo.as_posix(),
           "test_scale": list(REDETECT_SCALE), "min_boxes": MIN_BOXES, "score_thr": SCORE_THR,
           "files": len(box_files(out_dir)), "sparse": sparse, "replaced": replaced, **dv, "backend": back,
           "written": time.strftime("%Y-%m-%d %H:%M")}
    if requested is not None:
        rec["requested_device"], rec["device_from"] = requested
        if dv["device"] is not None and dv["device"] != requested[0]:
            print(f"note: {redo} holds re-detections made on {dv['device']} before ({dv['devices']}); kept, and "
                  f"recorded as {dv['device']} (requested {requested[0]})", flush=True)
    (dst / RECORD).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return len(sparse), len(replaced)


def detect_log(out_dir: Path) -> Path:
    """Where the detector's output goes: logs/<re-detection dir>.detr.log, never the calling job's log (IDEAS I-216:
    the WSL route's output once landed after the job's JOB_DONE; a log of its own keeps the job's end marker last)."""
    return ROOT / "logs" / f"{Path(out_dir).name}.detr.log"


def detector_flags(device: str, test_scale: tuple[int, int] | None = None) -> list[str]:
    """The detector flags of every pass of this script (ebl_detr_hf.py's): score .3, --skip-existing (a killed pass resumes); on cpu CPU_THREADS threads; TEST_SCALE for the
    re-detection (None: the detector's own scale). On cuda the detector stops when cuda is not usable (no GPU, < 4 GB
    free VRAM)."""
    if device not in DEVICES:
        raise ConfigError(subject=f"device {device!r}", reason="cpu or cuda")
    a = ["--score-thr", str(SCORE_THR), "--device", device]
    if device == "cpu":
        a += ["--threads", str(CPU_THREADS)]
    if test_scale is not None:
        a += ["--test-scale", str(test_scale[0]), str(test_scale[1])]
    return a + ["--skip-existing"]


def hf_argv(in_dir: Path, out_dir: Path, device: str, test_scale: tuple[int, int] | None = None) -> list[str]:
    """The transformers command: scripts/ext/ebl_detr_hf.py in this Python with detector_flags."""
    return [sys.executable, str(ROOT / "scripts" / "ext" / "ebl_detr_hf.py"), str(in_dir), "-o", str(out_dir),
            *detector_flags(device, test_scale)]


def _log_run(argv: list[str], log: Path, in_dir: Path, run: Callable[..., Any]) -> None:
    """Run ARGV with its output to LOG; a non-zero exit stops with the end of that log."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as f:
        r = run(argv, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        raise CuneiformError(reason=f"the detector exited {r.returncode} on {in_dir}; the end of {log}:\n"
                             + "\n".join(tail))


def _independent_cpu(cmd: list[str], out_dir: Path) -> bool:
    """Recognize only portable.read's explicit CPU command, including the sparse pass."""
    match cmd:
        case [_, script, "--device", "cpu", "--checkpoint", checkpoint, "--score-thr", "0.3",
              "--threads", threads, *scale, images, "-o", destination]:
            if (Path(script).name != "ebl_detr_hf.py" or not threads.isdecimal()
                    or scale not in ([], ["--test-scale", "2666", "1600"])
                    or not all(Path(p).is_absolute() for p in (checkpoint, images, destination))):
                return False
            try:
                other, ours = Path(destination).resolve(), out_dir.resolve()
            except (OSError, RuntimeError):
                return False
            return not (other.is_relative_to(ours) or ours.is_relative_to(other))
        case _:
            return False


def _detector_command(cmd: list[str]) -> bool:
    """Match a script argument even behind uv or torchless, never a substring of a shell command."""
    for arg in cmd:
        if arg.casefold() in ("-command", "-c", "/c"):
            return False  # shell or interpreter code; the detector runs as a separate process
        name = arg.strip('"').replace("\\", "/").rsplit("/", 1)[-1]
        if name.casefold() == "ebl_detr_hf.py":
            return True
    return False


def hf_running(out_dir: Path | None = None) -> list[int]:
    """List running detectors, omitting independent portable CPU reads when checking a CUDA output."""
    import os

    import psutil
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        cmd = p.info.get("cmdline") or []
        if (p.info.get("pid") != os.getpid() and _detector_command(cmd)
                and (out_dir is None or not _independent_cpu(cmd, out_dir))):
            out.append(int(p.info["pid"]))
    return out


def hf_detector(in_dir: Path, out_dir: Path, device: str, test_scale: tuple[int, int] | None = None,
                run: Callable[..., Any] = subprocess.run) -> None:
    """Run hf_argv in this Python, its output to detect_log(out_dir); a non-zero exit stops with the end of
    that log. On cuda stop before starting a conflicting detector."""
    if device == "cuda" and (pids := hf_running(out_dir)):
        raise CuneiformError(reason=f"an eBL detector (ebl_detr_hf.py, pid {pids}) is running: not starting a "
                                    "second")
    log = detect_log(out_dir)
    print(f"detector ({HF_BACKEND}, {device}) on {in_dir}: output in {log}", flush=True)
    _log_run(hf_argv(in_dir, out_dir, device, test_scale), log, in_dir, run)


def detect(in_dir: Path, out_dir: Path, device: str, run: Callable[..., Any] = subprocess.run) -> None:
    """The re-detection at REDETECT_SCALE on DEVICE (prepare has deleted the re-detections of crops that changed)."""
    hf_detector(in_dir, out_dir, device, REDETECT_SCALE, run=run)


def _backends(d: Path) -> dict[str, int]:
    """{backend: box files} of folder D ({} when it does not exist); a file of no known backend stops."""
    if not d.is_dir():
        return {}
    try:
        return folder_backends(d)
    except DetrInputError as e:
        raise ConfigError(reason=str(e)) from e


def full(in_dir: Path, out_dir: Path, run: Callable[..., Any] = subprocess.run) -> int:
    """The detector on cuda over every crop of IN_DIR (module docstring, `full`); returns the number of box files."""
    backend = HF_BACKEND
    try:
        done = full_record(out_dir)
    except DetrInputError as e:
        raise ConfigError(reason=str(e)) from e
    crops = {f.stem for f in in_dir.glob("*.jpg")}
    if not crops:
        raise MissingInputError(subject=str(in_dir), reason="no crops", path=str(in_dir))
    mark = out_dir / "FULL_RUNNING.txt"                # a resumable run of this step, not stale boxes of another
    if done is not None and done != ("cuda", backend):
        raise StaleArtifactError(reason=f"{out_dir} was finished by {done[1]} on {done[0]}; this pass runs {backend} "
                                        f"on cuda: boxes of another detector (detect into a new folder: earlier runs "
                                        f"name this one, so never rebuild it in place)", path=str(out_dir))
    if done is None:
        if any(out_dir.glob("*.json")) and not mark.is_file():
            raise StaleArtifactError(reason=f"{out_dir} holds box files but no DEVICE.txt and no FULL_RUNNING.txt: "
                                            "boxes of another run; move them away first", path=str(out_dir))
        had = _backends(out_dir)
        if set(had) - {backend}:                       # a killed run of another backend: never mixed in one folder
            raise StaleArtifactError(subject=str(out_dir), reason=f"a killed run left box files of {had}; this pass "
                                                                  f"runs {backend} (move them away first)",
                                     path=str(out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        mark.write_text(f"sparse_redetect.py full {backend}\n", encoding="utf-8")
        hf_detector(in_dir, out_dir, "cuda", run=run)
    got = {f.stem for f in out_dir.glob("*.json")}
    if crops != got:
        raise CheckFailedError(reason=f"detector output incomplete in {out_dir}: {len(crops - got)} crops without a "
                                      f"file, {len(got - crops)} extra", check="agreement", ids=tuple(sorted(crops ^ got)))
    back = _backends(out_dir)
    if back != {backend: len(got)}:
        raise StaleArtifactError(subject=str(out_dir), reason=f"box files of {back}, not all {backend}'s",
                                 path=str(out_dir))
    write_full_record(out_dir, "cuda", backend)
    mark.unlink(missing_ok=True)
    return len(got)


def _redetect_sparse(in_dir: Path, out_dir: Path, device: str, partial: bool) -> list[str]:
    """prepare, then the detector at 2x on the sparse crops; afterwards every sparse face must have its re-detection.
    Base boxes or kept re-detections of another backend stop before any detector time (merge would stop after it)."""
    backend = HF_BACKEND
    got = prepare(in_dir, out_dir, partial=partial)
    redo = redo_dir(out_dir)
    base = _backends(out_dir)
    if set(base) - {backend}:
        raise StaleArtifactError(subject=str(out_dir), reason=f"base boxes of {base}; this re-detection runs "
                                                              f"{backend}: one detector backend per set (detect the "
                                                              f"base again with {backend}, into a new folder)",
                                 path=str(out_dir))
    have = {s: json.loads((redo / f"{s}.json").read_text(encoding="utf-8")) for s in got
            if (redo / f"{s}.json").is_file()}
    kept = sorted({r.get("backend", WSL_BACKEND) for r in have.values()} - {backend})
    if kept:
        raise StaleArtifactError(reason=f"{redo} holds re-detections of {', '.join(kept)}; this re-detection runs "
                                        f"{backend}: one detector backend per set (move {redo} away and run again)",
                                 path=str(redo))
    missing = [s for s in got if s not in have]
    if missing:
        check_one_device(redo, list(have.values()), device, len(missing))
        detect(sparse_dir(in_dir, out_dir), redo, device)
        done = {f.stem for f in redo.glob("*.json")}
        if set(got) - done:
            raise CheckFailedError(reason=f"detector output incomplete: {len(set(got) - done)} of {len(got)} sparse "
                                          f"faces have no file in {redo}", check="agreement",
                                   ids=tuple(sorted(set(got) - done)))
    else:                                            # every sparse face re-detected already: no detector to start
        redo.mkdir(parents=True, exist_ok=True)
    return got


def _family(r: dict[str, Any]) -> str:
    """cpu or cuda: the device family of a re-detection file (a file from before I-187 ran on cpu)."""
    return str(r.get("device") or "cpu").split(":")[0]


def check_one_device(redo: Path, have: list[dict[str, Any]], device: str, missing: int) -> None:
    """Stop before the detector adds MISSING re-detections on DEVICE to REDO when the re-detections HAVE already there
    were made on another device: a set's sparse faces come from one device (devices_of), and the set's device stays
    the user's choice, said in the message."""
    fams = sorted({_family(r) for r in have} - {device})
    if fams:
        raise ConfigError(reason=f"{redo} holds {len(have)} re-detections made on {', '.join(fams)}; {missing} sparse "
                                 f"faces still need one, and this run would make them on {device}: one device per set. "
                                 "Either add them on the set's device with `sparse_redetect.py run --device "
                                 f"{fams[0]}` (a job states it as a deviation from the recipe's REDETECT_DEVICE), or "
                                 f"move {redo} away and run again to re-detect every sparse face on {device} (a read "
                                 "of the new boxes is a new input: compare it only with reads of its own boxes)")


def run(in_dir: Path, out_dir: Path, device: str, device_from: str) -> tuple[int, int]:
    _redetect_sparse(in_dir, out_dir, device, partial=False)
    return merge(out_dir, (device, device_from), HF_BACKEND)


def _seeded_already(out_dir: Path, src_out: Path) -> bool:
    """Whether OUT_DIR is finished on cuda by the detector (seed has nothing to do); otherwise checks that seeding may
    go on: OUT_DIR finished by another backend or device, SRC_OUT not a finished cuda pass of the detector, box files
    of another backend in OUT_DIR, or box files of another run (no FULL_RUNNING.txt) stop."""
    backend = HF_BACKEND
    try:
        done, src_done = full_record(out_dir), full_record(src_out)
    except DetrInputError as e:
        raise ConfigError(reason=str(e)) from e
    if done == ("cuda", backend):
        return True
    if done is not None:
        raise StaleArtifactError(reason=f"{out_dir} was finished by {done[1]} on {done[0]}; this pass seeds "
                                        f"{backend} boxes on cuda (move them away first)", path=str(out_dir))
    if src_done != ("cuda", backend):
        raise StaleArtifactError(subject=str(src_out), reason=f"DEVICE.txt {src_done}, so not a finished cuda pass "
                                                              f"of {backend} to seed from", path=str(src_out))
    had = _backends(out_dir)
    if set(had) - {backend}:
        raise StaleArtifactError(subject=str(out_dir), reason=f"a killed run left box files of {had}; this pass seeds "
                                                              f"{backend} (move them away first)", path=str(out_dir))
    if any(out_dir.glob("*.json")) and not (out_dir / "FULL_RUNNING.txt").is_file():
        raise StaleArtifactError(reason=f"{out_dir} holds box files but no DEVICE.txt and no FULL_RUNNING.txt: boxes "
                                        "of another run; move them away first", path=str(out_dir))
    return False


def seed(in_dir: Path, out_dir: Path, src_in: Path, src_out: Path) -> tuple[int, int]:
    """OUT_DIR's base box files from SRC_OUT for the crops byte-identical to SRC_IN's (module docstring, `seed`), all
    the detector's (seeding never mixes detectors); returns (box files copied now, crops still without one)."""
    backend = HF_BACKEND
    mark = out_dir / "FULL_RUNNING.txt"
    crops = sorted(in_dir.glob("*.jpg"))
    if not crops:
        raise MissingInputError(subject=str(in_dir), reason="no crops", path=str(in_dir))
    if _seeded_already(out_dir, src_out):
        return 0, 0
    out_dir.mkdir(parents=True, exist_ok=True)
    mark.write_text("sparse_redetect.py seed, then full\n", encoding="utf-8")
    copied = 0
    for crop in crops:
        dst, src, src_crop = out_dir / f"{crop.stem}.json", src_out / f"{crop.stem}.json", src_in / crop.name
        if dst.exists() or not (src.is_file() and src_crop.is_file()) or _sha(src_crop) != _sha(crop):
            continue
        j = json.loads(src.read_text(encoding="utf-8"))
        if (j.get("device") != "cuda" or j.get("score_thr") != SCORE_THR
                or j.get("backend", WSL_BACKEND) != backend):
            raise StaleArtifactError(subject=str(src), reason=f"device {j.get('device')}, score_thr "
                                                              f"{j.get('score_thr')}, backend "
                                                              f"{j.get('backend', WSL_BACKEND)}; seeding takes cuda "
                                                              f"boxes at {SCORE_THR} of {backend}", path=str(src))
        tmp = dst.with_suffix(".part")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        copied += 1
    left = sum(not (out_dir / f"{c.stem}.json").exists() for c in crops)
    with (out_dir / "SEEDED.txt").open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{copied} box files from {src_out.as_posix()} (crops identical to "
                f"{src_in.as_posix()}'s)\t{len(crops) - left} of {len(crops)} crops have their box file\n")
    if not left:
        write_full_record(out_dir, "cuda", backend)
        mark.unlink(missing_ok=True)
    return copied, left


def redetect(in_dir: Path, out_dir: Path, device: str, device_from: str) -> tuple[int, int]:
    """The re-detection before every base box file exists (module docstring, `redetect`); returns (sparse faces
    re-detected or kept, crops still without a base box file)."""
    backend = HF_BACKEND
    got = _redetect_sparse(in_dir, out_dir, device, partial=True)
    crops = sorted(in_dir.glob("*.jpg"))
    left = [c.stem for c in crops if not (out_dir / f"{c.stem}.json").exists()]
    made = {_family(json.loads((redo_dir(out_dir) / f"{s}.json").read_text(encoding="utf-8"))) for s in got}
    made_on = made.pop() if len(made) == 1 else device  # kept files of another device: the record names theirs
    rec = {"script": "scripts/ext/sparse_redetect.py redetect", "base_dir": out_dir.as_posix(),
           "crops": len(crops), "base_files": len(crops) - len(left), "sparse": got, "device": made_on,
           "device_from": device_from, "backend": backend, "written": time.strftime("%Y-%m-%d %H:%M")}
    write_detector_record(redo_dir(out_dir) / PREPARED, json.dumps(rec, indent=1))
    if not left:
        merge(out_dir, (device, device_from), backend)
    return len(got), len(left)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run", help="prepare, re-detect the sparse crops at 2x, merge")
    r.add_argument("--device", choices=DEVICES, help="the re-detection's device (default: none; the recipe's "
                   "REDETECT_DEVICE when not given, see the module docstring)")
    rd = sub.add_parser("redetect", help="run's re-detection over the crops with a base box file, before full")
    rd.add_argument("--device", choices=DEVICES, help="as run's --device")
    for name in ("run", "prepare", "full", "seed", "redetect"):
        q = {"run": r, "redetect": rd}.get(name) or sub.add_parser(name)
        if name == "prepare":
            q.add_argument("--sparse-dir", type=Path, help="where the sparse crops go (default <OUT_DIR's name>_sparse beside IN_DIR); for a "
                           "second detector output of the same crops (IDEAS I-334)")
        q.add_argument("in_dir", type=Path)
        q.add_argument("out_dir", type=Path)
        if name == "seed":
            q.add_argument("--from", dest="src", nargs=2, type=Path, required=True, metavar=("SRC_IN", "SRC_OUT"),
                           help="the crops and the finished cuda pass to copy box files from")
    sub.add_parser("merge").add_argument("out_dir", type=Path)
    return p


def _device(a: argparse.Namespace) -> tuple[str, str]:
    """run's and redetect's device and where it came from (module docstring, `run`)."""
    try:
        dev, src = redetect_device(a.device, recipe=_recipe_device)
    except ValueError as e:
        raise ConfigError(reason=str(e)) from e
    print(f"re-detection device: {dev} ({src})", flush=True)
    return dev, src


def main(argv: list[str] | None = None) -> None:
    a = _parser().parse_args(argv)
    FF.start("scripts/ext/sparse_redetect.py")     # a retired flag (RECIPE_DETR_BACKEND, I-493) set otherwise stops
    back = HF_BACKEND
    if a.step == "run":
        dev = _device(a)
        sparse, replaced = run(a.in_dir, a.out_dir, *dev)
        print(f"{merged_dir(a.out_dir)}: {replaced} of {sparse} sparse faces now have >= {MIN_BOXES} boxes "
              f"(re-detected at {scale_name(REDETECT_SCALE)} by {back}); read with DETR_DIR={merged_dir(a.out_dir)}")
    elif a.step == "redetect":
        dev = _device(a)
        sparse, left = redetect(a.in_dir, a.out_dir, *dev)
        print(f"{redo_dir(a.out_dir)}: {sparse} sparse faces re-detected at {scale_name(REDETECT_SCALE)} by {back}; "
              + (f"{left} crops wait for `full`, then `run`" if left else f"merged into {merged_dir(a.out_dir)}"))
    elif a.step == "seed":
        copied, left = seed(a.in_dir, a.out_dir, *a.src)
        print(f"{a.out_dir}: {copied} box files copied from {a.src[1]}; {left} crops left for `full` on cuda")
    elif a.step == "prepare":
        got = prepare(a.in_dir, a.out_dir, a.sparse_dir)
        print(f"{len(got)} sparse faces copied to {a.sparse_dir or sparse_dir(a.in_dir, a.out_dir)}")
    elif a.step == "full":
        n = full(a.in_dir, a.out_dir)
        print(f"{a.out_dir}: {n} crops detected on cuda by {back}")
    else:
        sparse, replaced = merge(a.out_dir)
        print(f"{merged_dir(a.out_dir)}: {replaced} of {sparse} sparse faces now have >= {MIN_BOXES} boxes")
