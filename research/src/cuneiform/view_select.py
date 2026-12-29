"""Choose the inscribed views of a photo by content, not by layout (IDEAS I-075).

imaging.segment_faces takes the two largest stacked views as obverse and reverse. On British Museum six-view photos of
thick fragments (left edge | face | right edge, one row per face) the edges can be the largest views, so the reader is
given blank clay. Here every view is read and the views with the most text are kept.

Two steps around one face_infer.py run:
  views  SRC NAME             every view of each runs/_SRC/tablets/<pid> photo (data/img/<pid>.jpg), as a one-face
                              pseudo-tablet <pid>__v<k>: crop data/ext/detr_in/<NAME>/<pid>__v<k>_o.jpg and source
                              folder runs/_<NAME>/tablets/<pid>__v<k>. Then read them, e.g.
                              FACES_DIR=data/ext/detr_in/<NAME> NSCALE=est face_infer.py MODEL _<NAME> <VIEWS_RUN>
  select SRC VIEWS_RUN NAME   per tablet, score each view by the sum of its sign confidences (the expected number of
                              correctly read signs, §65 calibration aside) and keep up to two views scoring >= MIN_TEXT (else the best view),
                              the upper one as obverse. Writes data/ext/detr_in/<NAME>/<pid>_<o|r>.jpg (the face_infer /
                              eBL DETR input) and runs/_<NAME>/tablets/<pid>, and reports how many tablets change faces.
VIEW_SCORE=detr scores a view instead by its eBL DETR sign boxes >= .3 (data/ext/detr_out/<views crops>/<pid>__v<k>_o.json),
keeps views with >= MIN_BOXES, and copies their DETR files to data/ext/detr_out/<NAME>/<pid>_<o|r>.json. The first
version (sign confidences at heuristic scale) read nothing on 742 of 1,028 NB views, so selection was near-blind (§83).
swap SRC VIEWS_RUN NAME (IDEAS I-075, opt-in; select is unchanged): keep the layout rule's faces (segment_faces) and
replace only an uninscribed one. A layout face is uninscribed when its view has < SWAP_LO eBL DETR boxes (>= .3, the
views' detector files as VIEW_SCORE=detr); it is replaced by the unchosen view with the most boxes among those with
>= SWAP_HI boxes and >= SWAP_AREA of the largest view's area (a face, not an edge or side); two uninscribed faces take
the two best such views, upper = obverse. With no such view the face is kept as it is (SWAP_DROP=1: listed absent,
"no inscribed view"). Kept faces are copied byte for byte from the read of record's crops and detector files,
BASE_FACES=<crop dir> and BASE_DETR=<detector dir> (both required), so only the replaced views differ; faces absent
there stay absent with their reason. Writes data/ext/detr_in/<NAME>/ (+ faces.json, swaps.json: every replacement),
data/ext/detr_out/<NAME>/ and runs/_<NAME>/tablets/<pid>.
LAYOUT_IDS=file (select, IDEAS I-231): tablets listed there (evalsets.id_list) keep the layout rule's faces instead,
copied byte for byte with their detector files from BASE_FACES=<crop dir> and BASE_DETR=<detector dir> (both required
then, and VIEW_SCORE=detr), as swap keeps its faces; their views are never scored. For a set mixing eBL photos (views
chosen) and CDLI photos (the layout rule, §83) that is read as one run.
The view filter (select, IDEAS I-330 / I-332, F-0138; always on since I-338; cuneiform.viewfilter): a view that is a
photographic artefact (colour chart, printed label or logo, the BM logo, a flat bar) is never a candidate; recorded in
faces.json's builder ("VIEW_FILTER=v0") and in view_filter.json beside the crops; with LAYOUT_IDS, BASE_FACES must be a
filtered layout set (build_crops.py). Only a declared legacy override (cuneiform.settings.feature_flags.LEGACY) turns it off.
The face-size rule (select, IDEAS I-353, F-0157; always on since 2026-12-01, adopted at the adopt-cheap tier; the
retired flag VIEW_FACE_SIZE is accepted only at v0): the best-scoring view is kept, and a second view scoring >= the
threshold must have at least viewfilter.FACE_AREA (.5) of the best view's area: on eBL photos an edge inked with the
museum number (BM.134827), a corner split off by a shadow (K.15261, K.9429) or the Yale collection's logo (YBC.9613)
can hold >= 5 boxes and was kept as a face. Recorded in faces.json's builder ("VIEW_FACE_SIZE=v0"). It was measured
on detector-scored views (VIEW_SCORE=detr, as the jobs that run select set it); the area test is the same under the confidence
score. Crop sets chosen before it (e.g. nb_ebl_val_seld_vf0, na_val_seld_vf0, nb_ebl_test_seld_vf0) are not rebuilt.
PHOTOS=dir: where the <pid>.jpg photos are (default data/img). Both steps write faces.json in their crop folder (every
face not written, with the reason; cuneiform.facecrops). A tablet without a photo stops the run.
usage: python -m cuneiform.view_select views SRC NAME | select SRC VIEWS_RUN NAME | swap SRC VIEWS_RUN NAME"""
from typing import Any
import json
import os
import shutil
import sys
from pathlib import Path

from cuneiform.errors import CheckFailedError, ConfigError, MissingInputError, StaleArtifactError
from cuneiform.paths import repo_files as AR
from cuneiform import facecrops as FC, imaging as I, predstore as PS, viewfilter as VF
from cuneiform.settings import feature_flags as FF
from cuneiform.evalsets import recorded_path
from cuneiform import ondisk as OD

PHOTOS = Path(os.environ.get("PHOTOS", "data/img"))   # OB val photos are data/train_ob/photos (its tablets are training-set photos)
MIN_TEXT = 3.0                                          # expected correct signs for a view to count as inscribed
MIN_BOXES = 5                                           # DETR sign boxes for a view to count as inscribed (about a line)
# swap (I-075), fixed before tuning and kept after the val-only sensitivity grid (4fd99a9e0e:scripts/studies/view_census.py --tune):
SWAP_LO = 3        # fewer boxes: the layout face is uninscribed (face_infer's own threshold for the heuristic scale)
SWAP_HI = MIN_BOXES  # a replacement holds at least about a line of signs
SWAP_AREA = 0.5    # and at least half the largest view's area: BM/CDLI edges and sides are ~.1-.45 of a face


def views(src: str, name: str) -> None:
    cs = FC.CropSet(f"data/ext/detr_in/{name.replace('-', '_')}", "scripts/data/view_select.py views")
    n = nv = 0
    for t in sorted((AR.run_dir(f"_{src}", ".") / "tablets").iterdir()):
        img = PHOTOS / f"{t.name}.jpg"
        if not img.exists():
            raise MissingInputError(reason=f"{img} missing: a tablet of runs/_{src} has no photo (set PHOTOS?)",
                                    path=str(img))
        im = I.load(img); n += 1
        for k, v in enumerate(I.segment_views(im)):
            cs.write(f"{t.name}__v{k}", "obverse", I.crop(im, v.box))
            cs.absent(f"{t.name}__v{k}", "reverse", "view pseudo-tablet: one photographed view, read as the obverse")
            (AR.run_dir(f"_{name}", ".") / "tablets" / f"{t.name}__v{k}").mkdir(parents=True, exist_ok=True); nv += 1
    cs.save()
    print(f"{name}: {n} photos, {nv} views")


def view_score(run_folder: Path, pid: str) -> float:
    """The summed sign confidence of the read of view PID in RUN_FOLDER; 0 when the view was not read."""
    if not PS.has(run_folder, pid):
        return 0.0
    return float(sum(c for ln in PS.pred(run_folder, pid)["lines"] for c in ln.get("sign_conf") or []))


def detr_score(json_file: Path) -> float:
    if not json_file.exists():   # a view the detector never saw is not a blank view (rule 4; IDEAS I-126 review)
        raise MissingInputError(reason=f"{json_file} missing: run the eBL detector on every view crop first",
                                path=str(json_file))
    return float(len(json.loads(json_file.read_text(encoding="utf-8"))["boxes"]))


def choose_views(im: Any, vs: list[Any], scores: list[float], thr: float, vfilter: str | None) -> tuple[list[int], dict[str, Any]]:
    """(the views select keeps, upper = obverse; the artefacts the view filter named, {"v<k>": kind}). With the view
    filter its one entry point, scored by the views; without it select_views (the face-size rule as this process
    runs it)."""
    face_size = VF.face_size_version()
    if vfilter in (None, ""):
        areas = [v.area for v in vs] if face_size not in (None, "") else None
        return VF.select_views(scores, [v.box[1] for v in vs], thr, None, areas), {}
    ch = VF.faces(im, scores=scores, thr=thr, version=vfilter, face_size=bool(face_size))
    if ch.views is None:
        raise CheckFailedError(reason="the view filter's scored path returned no view choice", check="invariant")
    kinds = [next((kd for b, kd in ch.artefacts if b == tuple(v.box)), None) for v in vs]
    return ch.views, {f"v{k}": kd for k, kd in enumerate(kinds) if kd not in (None, "")}


def select(src: str, views_run: str, name: str) -> None:
    vname = views_run_crops(views_run)
    vdir = Path(f"data/ext/detr_in/{vname}")
    try:
        vfilter = VF.version()
    except VF.ViewFilterError as e:
        raise ConfigError(reason=str(e)) from e
    face_size = VF.face_size_version()
    cs = FC.CropSet(f"data/ext/detr_in/{name.replace('-', '_')}", "scripts/data/view_select.py select"
                    + (f" ({VF.ENV}={vfilter})" if vfilter not in (None, "") else "")
                    + (f" ({VF.FACE_SIZE_ENV}={face_size})" if face_size not in (None, "") else ""))
    arts: dict[str, Any] = {}
    detr = FF.get("VIEW_SCORE") == "detr"
    dout = Path(f"data/ext/detr_out/{name.replace('-', '_')}")
    if detr:
        dout.mkdir(parents=True, exist_ok=True)
    changed = kept = one = n_layout = 0
    layout, lay = set(), None                  # LAYOUT_IDS: its tablets; (BASE_FACES, BASE_DETR, their manifest)
    if os.environ.get("LAYOUT_IDS") not in (None, ""):
        for v in ("BASE_FACES", "BASE_DETR"):
            if os.environ.get(v) in (None, ""):
                raise ConfigError(reason=f"LAYOUT_IDS needs {v} (the layout-rule crop / detector folder its tablets are "
                                         "copied from)", setting=v)
        if not detr:
            raise ConfigError(reason="LAYOUT_IDS needs VIEW_SCORE=detr: the copied faces carry their detector files",
                              setting="VIEW_SCORE")
        from cuneiform import evalsets as E
        layout = set(E.id_list(Path(os.environ["LAYOUT_IDS"])))
        base, bdet = Path(os.environ["BASE_FACES"]), Path(os.environ["BASE_DETR"])
        bman = FC.load_manifest(base)
        if vfilter not in (None, "") and f"{VF.ENV}={vfilter}" not in (bman.get("builder") or ""):
            raise ConfigError(reason=f"{VF.ENV}={vfilter} with LAYOUT_IDS: BASE_FACES must be a {VF.ENV}={vfilter} "
                                     f"layout set (build_crops.py {VF.ENV}={vfilter}); {base} was built by "
                                     f"{bman.get('builder')!r}", setting="BASE_FACES")
        unknown = layout - {t.name for t in (AR.run_dir(f"_{src}", ".") / "tablets").iterdir()}
        if unknown:
            raise ConfigError(reason=f"LAYOUT_IDS lists {len(unknown)} tablets runs/_{src} does not hold (e.g. "
                                     f"{sorted(unknown)[:3]})", setting="LAYOUT_IDS")
        lay = (base, bdet, bman)
    for t in sorted((AR.run_dir(f"_{src}", ".") / "tablets").iterdir()):
        if lay is not None and t.name in layout:
            base, bdet, bman = lay
            present, absent = FC.faces_of(bman, base, t.name)
            (AR.run_dir(f"_{name}", ".") / "tablets" / f"{t.name}").mkdir(parents=True, exist_ok=True)
            for nm in FC.SURFACES:
                if nm in absent:
                    cs.absent(t.name, nm, absent[nm])
                elif nm in present:
                    cs.copy(t.name, nm, present[nm])
                    shutil.copyfile(bdet / f"{t.name}_{nm[0]}.json", dout / f"{t.name}_{nm[0]}.json")
            n_layout += 1
            continue
        img = PHOTOS / f"{t.name}.jpg"
        if not img.exists():
            raise MissingInputError(reason=f"{img} missing: a tablet of runs/_{src} has no photo (set PHOTOS?)",
                                    path=str(img))
        im = I.load(img)
        vs = I.segment_views(im)
        if detr:
            sc = [(detr_score(Path(f"data/ext/detr_out/{vname}/{t.name}__v{k}_o.json")), k) for k in range(len(vs))]
        else:
            sc = [(view_score(AR.run_dir(views_run, "."), f"{t.name}__v{k}"), k) for k in range(len(vs))]
        thr = MIN_BOXES if detr else MIN_TEXT
        top, art = choose_views(im, vs, [s for s, _k in sc], thr, vfilter)
        if art:
            arts[t.name] = art
        (AR.run_dir(f"_{name}", ".") / "tablets" / f"{t.name}").mkdir(parents=True, exist_ok=True)
        for nm, k in zip(FC.SURFACES, top):
            cs.copy(t.name, nm, vdir / f"{t.name}__v{k}_o.jpg")
            if detr:
                shutil.copyfile(Path(f"data/ext/detr_out/{vname}/{t.name}__v{k}_o.json"), dout / f"{t.name}_{nm[0]}.json")
        if len(top) == 1:
            cs.absent(t.name, "reverse", f"view_select.py kept a single inscribed view (no other view scored >= {thr})")
        kept += 1; one += len(top) == 1
        old = {f.box for f in I.segment_faces(im) if f.name in ("obverse", "reverse")}
        changed += {vs[k].box for k in top} != old
    cs.save()
    if vfilter not in (None, ""):
        (cs.dir / "view_filter.json").write_text(json.dumps({"version": vfilter, "rule": VF.RULE[vfilter],
                                                                   "artefacts": arts}, indent=1), encoding="utf-8")
    print(f"{name}: {kept} tablets; {changed} differ from segment_faces' obverse/reverse; {one} with a single inscribed view"
          + (f"; {n_layout} kept the layout rule's faces (LAYOUT_IDS)" if layout else ""))


def swap_choice(boxes: list[int], area_rel: list[float], ys: list[int], rec: dict[str, int], lo: int = SWAP_LO,
                hi: int = SWAP_HI, min_area: float = SWAP_AREA, *, drop: bool = False) -> dict[str, int | None]:
    """{face: view} for the swap rule (pure; see the module doc). rec: the layout faces {obverse/reverse: view index};
    boxes, area_rel, ys: per view, its detector boxes, area / the largest view's, and top y. A face mapped to None is
    dropped (drop=True and no inscribed replacement)."""
    out: dict[str, int | None] = dict(rec)
    weak = [nm for nm in FC.SURFACES if nm in rec and boxes[rec[nm]] < lo]
    if not weak:
        return out
    used = set(rec.values())
    cands = sorted((k for k in range(len(boxes)) if k not in used and boxes[k] >= hi and area_rel[k] >= min_area),
                   key=lambda k: (-boxes[k], k))[:len(weak)]
    if len(weak) == 2 and len(cands) == 2:
        cands.sort(key=lambda k: ys[k])                 # upper = obverse, as select
    for nm, k in zip(weak, cands):
        out[nm] = k
    for nm in weak[len(cands):]:
        if drop:
            out[nm] = None
    return out


def swap(src: str, views_run: str, name: str) -> None:
    for v in ("BASE_FACES", "BASE_DETR"):
        if os.environ.get(v) in (None, ""):
            raise ConfigError(reason=f"swap needs {v} (the read of record's crop / detector folder): kept faces are "
                                     "copied from it", setting=v)
    base, bdet = Path(os.environ["BASE_FACES"]), Path(os.environ["BASE_DETR"])
    drop = os.environ.get("SWAP_DROP", "0") == "1"
    bman = FC.load_manifest(base)
    vname = views_run_crops(views_run)
    vdir, vdet = Path(f"data/ext/detr_in/{vname}"), Path(f"data/ext/detr_out/{vname}")
    out = Path(f"data/ext/detr_in/{name.replace('-', '_')}")
    if out.exists():
        raise StaleArtifactError(reason="a crop set is never rebuilt in place", path=str(out), exists=True)
    cs = FC.CropSet(out, f"scripts/data/view_select.py swap (lo {SWAP_LO}, hi {SWAP_HI}, area {SWAP_AREA}, "
                         f"drop {int(drop)}; base {base.as_posix()})", quality=int(bman.get("jpeg_quality", 95)))
    dout = Path(f"data/ext/detr_out/{name.replace('-', '_')}")
    dout.mkdir(parents=True, exist_ok=True)
    log, changed = {}, 0
    for t in sorted((AR.run_dir(f"_{src}", ".") / "tablets").iterdir()):
        img = PHOTOS / f"{t.name}.jpg"
        if not img.exists():
            raise MissingInputError(reason=f"{img} missing: a tablet of runs/_{src} has no photo (set PHOTOS?)",
                                    path=str(img))
        im = I.load(img)
        vs = I.segment_views(im)
        big = max(v.area for v in vs)
        boxes = [int(detr_score(vdet / f"{t.name}__v{k}_o.json")) for k in range(len(vs))]
        present, absent = FC.faces_of(bman, base, t.name)
        rec = {}
        for f in I.segment_faces(im):
            if f.name in present:
                ks = [k for k, v in enumerate(vs) if v.box == f.box]
                if ks:
                    rec[f.name] = ks[0]
        # a base face that is not a segment_views view (under its 4% floor) is never judged: it is kept as it is
        ch = swap_choice(boxes, [v.area / big for v in vs], [v.box[1] for v in vs], rec, drop=drop)
        (AR.run_dir(f"_{name}", ".") / "tablets" / f"{t.name}").mkdir(parents=True, exist_ok=True)
        for nm in FC.SURFACES:
            if nm in absent:
                cs.absent(t.name, nm, absent[nm])
            elif nm not in rec or ch[nm] == rec[nm]:
                cs.copy(t.name, nm, present[nm])
                shutil.copyfile(bdet / f"{t.name}_{nm[0]}.json", dout / f"{t.name}_{nm[0]}.json")
            elif (k := ch[nm]) is None:
                cs.absent(t.name, nm, f"view_select.py swap: no inscribed view (the layout face has "
                                      f"{boxes[rec[nm]]} < {SWAP_LO} detector boxes and no other view qualifies)")
                log.setdefault(t.name, {})[nm] = {"from": rec[nm], "to": None, "boxes": [boxes[rec[nm]], None]}
            else:
                cs.copy(t.name, nm, vdir / f"{t.name}__v{k}_o.jpg")
                shutil.copyfile(vdet / f"{t.name}__v{k}_o.json", dout / f"{t.name}_{nm[0]}.json")
                log.setdefault(t.name, {})[nm] = {"from": rec[nm], "to": k, "boxes": [boxes[rec[nm]], boxes[k]]}
        changed += t.name in log
    cs.save()
    (out / "swaps.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    nf = sum(len(v) for v in log.values())
    print(f"{name}: {changed} tablets with a replaced or dropped face ({nf} faces); the rest copied from {base}")


def views_run_crops(views_run: str) -> str:
    cfg = OD.RunConfig.read(AR.run_dir(views_run, ".") / "config.json").as_dict()
    return recorded_path(cfg["env"]["FACES_DIR"]).name


def cli() -> None:
    """The command (python -m cuneiform.view_select): views | select | swap and their arguments."""
    FF.start(FF.VS)        # retired flags and legacy overrides (I-338)
    {"views": views, "select": select, "swap": swap}[sys.argv[1]](*sys.argv[2:])


if __name__ == "__main__":
    cli()
