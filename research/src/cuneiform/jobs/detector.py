"""The job library's eBL detector steps (IDEAS I-334, I-310): every step that makes boxes calls
scripts/ext/sparse_redetect.py (`full` over a crop folder, `run` for the sparse faces at 2x) with no --device, so the
script follows the recipe's REDETECT_DEVICE (the job's environment clears RECIPE_REDETECT_DEVICE, context.CLEARED);
every pass runs the one detector, detr_inputs.DETECTOR (transformers, in this Python; I-493 removed the WSL route).
This module resolves the device for the plan and checks the folders:

  redetect_device                      the recipe's re-detection device (a recipe that does not resolve to one value
                                       stops the job)
  full_detection                       `full` unless the folder is finished on cuda by the detector (its DEVICE.txt,
                                       detr_inputs.full_record); another backend's folder stops
  redetect                             `run`; a failed re-detection stops
  check_backend                        a box folder a step reuses holds the detector's files only
  recipe_box_dir                       a box folder's name for the detector (detr_inputs.box_dir)"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .. import detr_inputs as DI
from .. import recipefile as RF
from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    from .context import Ctx

LIB_ROOT = REPO                     # the recipe the steps' children read (steps.LIB_ROOT)
SPARSE_REDETECT = "scripts/ext/sparse_redetect.py"


def redetect_device(ctx: Ctx) -> str:
    """"<device> (<where from>)" of a `sparse_redetect.py run` step (IDEAS I-310): the library passes no --device, so
    the script follows the recipe's REDETECT_DEVICE (detr_inputs.redetect_device, recipefile.redetect_device_of), as
    resolved here for the plan; a recipe that does not resolve to one device stops the job."""
    try:
        dev, src = DI.redetect_device(env=ctx.base_env, recipe=lambda: RF.redetect_device_of(LIB_ROOT))
    except ValueError as e:
        ctx.stop(str(e))                 # run mode stops here; a rehearsal lists it and goes on
        return "no device: the recipe does not resolve"
    return f"{dev} ({src})"


def recipe_box_dir(folder: str) -> str:
    """The box folder FOLDER named for the detector (detr_inputs.box_dir: FOLDER_trf, so a set detected again goes to
    a new folder, never into the WSL folder of record)."""
    return DI.box_dir(folder, DI.DETECTOR)


def full_detection(ctx: Ctx, din: str, dout: str, what: str) -> None:
    """The eBL detector over the crop folder DIN into DOUT (`sparse_redetect.py full`, on cuda), unless DOUT is
    finished on cuda by it already. A DOUT finished by another backend or device stops: its boxes are not what the
    recipe's reads use (move it away, or name a folder of the detector's)."""
    back = DI.DETECTOR
    try:
        done = DI.full_record(ctx.path(dout))
    except DI.DetrInputError as e:
        ctx.stop(str(e))
        return
    if done == ("cuda", back):
        ctx.say(f"{dout}: detected on cuda by {back} already")
    elif done is not None:
        ctx.stop(f"{dout} was detected by {done[1]} on {done[0]}; the detector is {back} on cuda: boxes the "
                 "reads do not use (detect the set again into a new folder: earlier runs name this one, so never "
                 "rebuild it in place)")
    else:
        ctx.run([SPARSE_REDETECT, "full", din, dout], writes=f"{dout} (the eBL detector on cuda, {back})", what=what)


def redetect(ctx: Ctx, args: list[str], detr_dir: str, what: str, where: str | None = None) -> int | None:
    """`sparse_redetect.py run ARGS` (its crops and plain boxes, after any --device), writing DETR_DIR; a non-zero
    exit stops the job. WHERE: the device and where it comes from when ARGS name one (default: the recipe's,
    redetect_device). Returns the exit."""
    where = where or redetect_device(ctx)
    rc, _ = ctx.run([SPARSE_REDETECT, "run", *args], check=False,
                    writes=f"{detr_dir} ({DI.DETECTOR}, {where})", what=what)
    if rc is not None and rc != 0:
        ctx.stop(f"sparse re-detection into {detr_dir} failed (exit {rc})")
    return rc


def check_backend(ctx: Ctx, folder: str) -> bool:
    """A box folder a step reuses (a plain detector output or a re-detection's _up2) holds only the detector's box
    files (detr_inputs.folder_backends; a file without "backend" is WSL's). Another stops: a read of it would not be
    the recipe's detector (IDEAS I-334). A folder not on disk passes here (its caller checks that it exists)."""
    back = DI.DETECTOR
    d = ctx.path(folder)
    if not d.is_dir():
        return True
    try:
        got = DI.folder_backends(d)
    except DI.DetrInputError as e:
        ctx.stop(str(e))
        return False
    return ctx.check(set(got) <= {back}, f"{folder}: box files of {got}; the detector is {back} (detect the "
                                         "set again with it, into a new folder)")
