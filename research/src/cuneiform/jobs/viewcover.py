"""Before view_select.py select (testread.prepare_sets, a set's views chosen under the view filter): every tablet's
views are cut and every view crop has its eBL detector file, split from testread.py by purpose."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .. import evalsets as E
from .. import ondisk as OD

if TYPE_CHECKING:
    from .context import Ctx


def views_cover(ctx: Ctx, code: str, src: str, views_run: str, layout: set[str]) -> bool:
    """Before view_select.py select: every tablet of runs/_SRC outside LAYOUT has its views cut (VIEWS_RUN's crops,
    <pid>__v<k>_o.jpg) and every view crop its eBL detector file, as VIEW_SCORE=detr scores them. A gap stops here, in
    the rehearsal, and not part-way through the selection (trunk v2, 2026-12-01: na-val's CDLI photos, never cut into
    views, stopped it after 119 tablets because the spec had no layout rule for them)."""
    cfg = ctx.run_dir(views_run) / "config.json"
    tabs = ctx.run_dir(f"_{src}") / "tablets"
    if not (ctx.check(cfg.is_file(), f"runs/{views_run}/config.json missing (the views)")
            and ctx.check(tabs.is_dir(), f"runs/_{src} missing (view_select.py select's SRC)")):
        return False
    vname = E.recorded_path((OD.RunConfig.read(cfg).env or {})["FACES_DIR"]).name
    vin, vout = ctx.path(f"data/ext/detr_in/{vname}"), ctx.path(f"data/ext/detr_out/{vname}")
    crops = {f.stem for f in vin.glob("*__v*_o.jpg")} if vin.is_dir() else set()
    cut = {c.split("__v")[0] for c in crops}
    no_views = sorted({t.name for t in tabs.iterdir()} - layout - cut)
    no_boxes = sorted(c for c in crops if not (vout / f"{c}.json").is_file())
    ok = ctx.check(not no_views, f"{code}: {len(no_views)} tablets of runs/_{src} have no view crop in "
                                 f"data/ext/detr_in/{vname} (e.g. {no_views[:3]}): cut their views (view_select.py "
                                 "views) and run the detector on them, or name them in Prep.vs_layout if their photos "
                                 "keep the layout rule")
    return ctx.check(not no_boxes, f"{code}: {len(no_boxes)} view crops of data/ext/detr_in/{vname} have no detector "
                                   f"file in data/ext/detr_out/{vname} (e.g. {no_boxes[:3]})") and ok


# ---- reads and the pair ----------------------------------------------------------------------------------------------
