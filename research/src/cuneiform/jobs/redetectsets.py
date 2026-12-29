"""Box folders detected again by another detector backend, into new folders (IDEAS I-334, F-0141): REDETECT_SETS =
RedetectSets(...) in a spec file. The switch to transformers leaves every box folder of record WSL's; a read of the
recipe takes only the recipe's backend's boxes (detector.check_backend), so each set a job reads is detected again,
from its crops, into the folder detr_inputs.box_dir names for the backend (<folder>_trf), never in place: earlier
runs name the old folders.

Per NAME of the spec (crops data/ext/detr_in/NAME; the folder of record data/ext/detr_out/NAME; the new folder NEW =
box_dir(data/ext/detr_out/NAME, backend)):
  0  checks, every mode:
     a. the detector, detr_inputs.DETECTOR, is the spec's backend, and the recipe's
        REDETECT_DEVICE cuda (detector.redetect_device): the job makes the boxes the recipe's reads take
     b. the crops: data/ext/detr_in/NAME holds its *.jpg crops
     c. the wrong-detector check (target_problem): NEW, NEW_sparse_ts1600 and NEW_up2 are absent, or hold box files of
        the spec's backend only, NEW finished (DEVICE.txt) on cuda by it or not yet, NEW_up2's redetect.json of it:
        such a folder is this job's own pass (or a read's production step) begun earlier and resumed. Anything else
        stops: a folder of another backend under the new name is never rebuilt in place.
  -- --preflight ends here (the first GPU step).
  1  run mode: no python process on the GPU (gpufree.check).
  2  per NAME in the spec's order: `sparse_redetect.py full` over the crops into NEW (detector.full_detection: the
     recipe's backend on cuda, skipped when NEW is finished by it) and, for the names in `redetect`, `sparse_redetect.py
     run` into NEW_up2 (detector.redetect: the sparse faces, < 3 boxes, at 2x on the recipe's REDETECT_DEVICE, their
     crops in data/ext/detr_in/<NEW's name>_sparse; skipped when NEW_up2's redetect.json exists, then checked).
  3  per set of the specs in `check_inputs` (setinputs specs, the read inputs of the jobs that wait on these folders):
     testread.prepare_sets (every step only when missing: nothing left to build) and face_infer's own check of the
     read's inputs (setinputs.check_read, INPUTS_ONLY, on the CPU) with the recipe's read env.
  4  the verdict line and logs/<job>.verdict.json: per name the crops, NEW's and NEW_up2's box files by backend, the
     sparse faces.
Writes: the NEW folders, their sparse crops under data/ext/detr_in, logs/<crops>.detr.log, logs/<job>.verdict.json.
--rehearse: every check for real; the detector steps recorded, not run. --plan: the commands in order."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .. import detr_inputs as DI
from . import detector as DT
from . import flowend as FE
from . import gpufree as GF
from . import setinputs as SI
from . import spec as SP
from . import testread as TR

if TYPE_CHECKING:
    from pathlib import Path

    from .context import Ctx

DETR_IN, DETR_OUT = "data/ext/detr_in", "data/ext/detr_out"


class Preflight(Exception):
    """The preflight reached the first GPU step."""


@dataclass(frozen=True)
class RedetectSets:
    card: str
    title: str
    backend: str                         # the backend the new folders hold (detr_inputs.DETECTOR)
    plain: tuple[str, ...]               # names detected only (envelope crops: their reads take the plain boxes)
    redetect: tuple[str, ...]            # names detected, then their sparse faces re-detected at 2x (NEW_up2)
    check_inputs: tuple[str, ...]        # setinputs specs whose sets' inputs are checked at the end (step 3)
    estimate: str
    extra_env: dict[str, str] = field(default_factory=dict)

    def names(self) -> tuple[str, ...]:
        return self.redetect + self.plain

    def new(self, name: str) -> str:
        return DI.box_dir(f"{DETR_OUT}/{name}", self.backend)


def load(path: Path | str) -> RedetectSets | None:
    rs = getattr(SP.exec_file(path, "_redetectsets_spec"), "REDETECT_SETS", None)
    if rs is not None and not isinstance(rs, RedetectSets):
        raise ValueError(f"{path}: REDETECT_SETS is not a RedetectSets")
    bad = validate(rs) if rs is not None else []
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad))
    return rs


def validate(rs: RedetectSets) -> list[str]:
    bad = [] if rs.backend in DI.BACKENDS else [f"backend {rs.backend!r}: one of {DI.BACKENDS}"]
    if not bad and not DI.BOX_SUFFIX[rs.backend]:
        bad.append(f"{rs.backend}'s folders keep the names of record (detr_inputs.BOX_SUFFIX): nothing to detect anew")
    names = rs.names()
    bad += [] if len(set(names)) == len(names) and names else ["names: none, or one named twice"]
    bad += [f"{n!r}: a folder name, not a path" for n in names if "/" in n or "\\" in n or not n]
    return bad


def targets(rs: RedetectSets, name: str) -> tuple[str, ...]:
    """The folders the job writes for NAME: NEW, and with a re-detection NEW_sparse_ts1600 and NEW_up2."""
    new = rs.new(name)
    return (new, f"{new}_sparse_ts{DI.REDETECT_SCALE[1]}", f"{new}_up2") if name in rs.redetect else (new,)


def target_problem(root: Path, folder: str, backend: str) -> str | None:
    """Why the job may not write the box folder FOLDER (under ROOT) with BACKEND, or None: absent, or holding
    BACKEND's box files only, finished on cuda by BACKEND or not yet (DEVICE.txt), re-detected by BACKEND
    (redetect.json): a pass of the same detector, resumed. Box files, a finished record or a re-detection of another
    backend stop: the folder is never rebuilt in place (module doc, step 0c)."""
    d = root / folder
    if not d.is_dir():
        return None
    try:
        got, done = DI.folder_backends(d), DI.full_record(d)
    except DI.DetrInputError as e:
        return str(e)
    other = sorted(set(got) - {backend})
    if other:
        return f"{folder} exists with box files of {got}: not {backend}'s, never rebuilt in place"
    if done is not None and done != ("cuda", backend):
        return f"{folder} was finished by {done[1]} on {done[0]}, not {backend} on cuda: never rebuilt in place"
    rd = d / "redetect.json"
    if rd.is_file():
        rb = json.loads(rd.read_text(encoding="utf-8")).get("backend", DI.WSL_BACKEND)
        if rb != backend:
            return f"{folder}: re-detected by {rb} (redetect.json), not {backend}: never rebuilt in place"
    return None


def checks(ctx: Ctx, rs: RedetectSets) -> None:
    ctx.head("0 checks: the recipe, the crops, the target folders")
    back = DI.DETECTOR
    ctx.check(back == rs.backend, f"the detector is {back}, not the spec's {rs.backend}: the new folders would not be "
                                  "what the recipe's reads take")
    dev = DT.redetect_device(ctx)
    ctx.check(dev.startswith("cuda "), f"the recipe's REDETECT_DEVICE is {dev}, not cuda: this GPU job re-detects on "
                                       "cuda")
    crops = 0
    for name in rs.names():
        din = ctx.path(f"{DETR_IN}/{name}")
        n = len(list(din.glob("*.jpg"))) if din.is_dir() else 0
        ctx.check(n > 0, f"{DETR_IN}/{name}: no crops")
        crops += n
        for t in targets(rs, name):
            why = target_problem(ctx.root, t, rs.backend)
            if ctx.check(why is None, str(why)) and ctx.path(t).is_dir():
                ctx.say(f"  {t}: exists, {rs.backend}'s only: resumed")
    ctx.say(f"  {len(rs.names())} folders, {crops} crops; into the {rs.backend} folders (detr_inputs.box_dir)")


def detect(ctx: Ctx, rs: RedetectSets) -> None:
    ctx.head(f"2 the detector ({rs.backend}, cuda) over each folder's crops; the sparse faces at 2x")
    for name in rs.names():
        din, new = f"{DETR_IN}/{name}", rs.new(name)
        DT.full_detection(ctx, din, new, f"detector {name}")
        if name not in rs.redetect:
            continue
        if (ctx.path(f"{new}_up2") / "redetect.json").is_file():
            ctx.say(f"{new}_up2: re-detected already")
            DT.check_backend(ctx, f"{new}_up2")
        else:
            DT.redetect(ctx, [din, new], f"{new}_up2", f"sparse_redetect {name}")


def check_inputs(ctx: Ctx, rs: RedetectSets) -> None:
    ctx.head("3 the read inputs of the jobs that wait on these folders, as face_infer checks them")
    for spec in rs.check_inputs:
        for x in SI.load(ctx.path(spec)):
            n = len(ctx.cmds)
            TR.prepare_sets(ctx, [(x.code, x.prep)])
            if ctx.mode == "rehearse" and any(not c.ran for c in ctx.cmds[n:]):
                ctx.say(f"{x.tag} ({x.code}): checked by the run, after its folders are made")
                continue
            SI.check_read(ctx, x)


def counts(ctx: Ctx, rs: RedetectSets) -> dict[str, Any]:
    out = {}
    for name in rs.names():
        new = rs.new(name)
        rec: dict[str, Any] = {"crops": len(list(ctx.path(f"{DETR_IN}/{name}").glob("*.jpg"))), "folder": new,
                               "backends": DI.folder_backends(ctx.path(new))}
        if name in rs.redetect:
            rec["sparse"] = len(list(ctx.path(f"{new}_sparse_ts{DI.REDETECT_SCALE[1]}").glob("*.json")))
            rec["up2_backends"] = DI.folder_backends(ctx.path(f"{new}_up2"))
        out[name] = rec
    return out


def run(rs: RedetectSets, ctx: Ctx, path: str) -> dict[str, Any] | None:
    ctx.say(f"job {ctx.job} ({ctx.mode}): {rs.card}, {rs.title}")
    ctx.say(f"spec {path}; checkout {ctx.root}; estimate: {rs.estimate}")
    checks(ctx, rs)
    if ctx.preflight_only:
        raise Preflight
    ctx.head("1 the GPU alone")
    GF.check(ctx)
    detect(ctx, rs)
    check_inputs(ctx, rs)
    if ctx.mode != "run":
        return FE.finish(ctx, rs.card, path, {"verdict": "REHEARSED", "line": f"{len(rs.names())} folders"})
    got = counts(ctx, rs)
    bad = sorted(n for n, r in got.items() if set(r["backends"]) != {rs.backend}
                 or set(r.get("up2_backends", {rs.backend: 1})) != {rs.backend})
    ctx.check(not bad, f"folders not all {rs.backend}'s after the job: {bad}")
    line = (f"{rs.card}: {len(got)} folders detected again by {rs.backend} on cuda, "
            f"{sum(r['crops'] for r in got.values())} crops, {sum(r.get('sparse', 0) for r in got.values())} sparse "
            "faces re-detected at 2x; the read inputs of " + ", ".join(rs.check_inputs) + " pass face_infer's check")
    return FE.finish(ctx, rs.card, path, {"verdict": "DONE" if not bad else "INCOMPLETE", "line": line,
                                          "folders": got})


def main_run(rs: RedetectSets, ctx: Ctx, path: str) -> int:
    try:
        return FE.main_run(lambda: run(rs, ctx, path), ctx)
    except Preflight:
        return FE.preflight_report(ctx)
