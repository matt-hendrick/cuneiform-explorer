"""I-472. Run from checkout root via i472_mixed after source detector verification."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from cuneiform.paths.data_root import data_dir, data_of

PHOTOS = Path("derived/i541_d6/photos_sets_v1")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(folder):
    result = {}
    for path in folder.iterdir():
        if path.name in ("faces.json", "edges.json"):
            doc = json.loads(path.read_bytes())
            doc.pop("written")
            result[path.name] = doc
        else:
            result[path.name] = sha(path)
    return result


def publish(root, folders):
    # Rebuild in isolation on retry. Compare all existing outputs before installing anything.
    for folder in folders:
        dst = root / folder
        if dst.exists():
            require(inventory(dst) == inventory(folder), f"existing {dst} differs from fresh selection")
    for folder in folders:
        dst = root / folder
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(dst)


def build(root, period, data, record):
    from cuneiform import crop_set_build, edges, facecrops, ondisk, view_select
    from cuneiform.jobs.context import Ctx
    from cuneiform.paths.repo_files import run_dir
    from jobs.specs import i472_detr as spec

    din, dout = data / "ext/detr_in", data / "ext/detr_out"
    prep = root / spec.PREP
    code, name = period + "-val", f"d6_{period}_val"
    ids = set((prep / (code + ".txt")).read_text(encoding="utf8").split())
    layout = prep / (code + "-layout.txt")
    cdli = set(layout.read_text(encoding="utf8").split())
    crop_set_build.source_run_from_list(run_dir("_" + code, "."), prep / (code + ".txt"))
    base, views = din / (name + "_layout"), din / (name + "_views")
    boxes, vb = (Path(spec.SETS.new(d.name)) for d in (base, views))
    for folder in (base, views, boxes, vb):
        shutil.copytree(root / folder, folder)
    cfg = run_dir(views.name, ".")
    cfg.mkdir(parents=True)
    ondisk.RunConfig.write(cfg / "config.json", {"env": {"FACES_DIR": views.as_posix()}})
    os.environ.update(LAYOUT_IDS=str(layout), BASE_FACES=str(base), BASE_DETR=str(boxes))
    view_select.select(code, cfg.name, name)
    faces, plain = din / name, dout / name
    spec.check_boxes(Ctx(Path.cwd(), "mixed", "run"), name, plain.as_posix())
    sibling = Path(edges.edges_dir(faces))
    subprocess.run(
        [sys.executable, "-B", root / "scripts/studies/edge_strips_beside.py", "build", faces, sibling], check=True
    )
    fm, em = facecrops.load_manifest(faces), facecrops.load_edges(sibling)
    require(set(fm["tablets"]) == ids == set(em["tablets"]), name)
    issue = edges.check_set(em, faces, "v2", "v0", sibling)
    require(issue is None, issue)
    sources, strips, counts = {}, set(), Counter()
    for pid in sorted(ids):
        route = "cdli" if pid in cdli else "ebl"
        require(
            em["photo_sha1"][pid] == hashlib.sha1((view_select.PHOTOS / (pid + ".jpg")).read_bytes()).hexdigest(), pid
        )
        present, _ = facecrops.faces_of(fm, faces, pid)
        available, _ = facecrops.edges_of(em, sibling, pid, edges.ORDER)
        strips.update(v[0] for v in available.values())
        counts[route + "_no_LBT"] += int(not set(available).intersection(["left", "bottom", "top"]))
        for f in present.values():
            counts[route + "_faces"] += 1
            candidates = [base / f.name] if pid in cdli else views.glob(pid + "__v*_o.jpg")
            src = boxes if pid in cdli else vb
            pair = (sha(f), sha(plain / (f.stem + ".json")))
            matches = sorted(x.stem for x in candidates if (sha(x), sha(src / (x.stem + ".json"))) == pair)
            require(matches, str(f))
            sources[f.stem] = matches
    require(set(sources) == {x.stem for x in faces.glob("*.jpg")} == {x.stem for x in plain.glob("*.json")}, name)
    require(strips == set(sibling.glob("*.jpg")), name)
    (record / (name + "_sources.json")).write_text(json.dumps(sources, indent=1, sort_keys=True), encoding="utf-8")
    print(name, counts, flush=True)
    return [faces, plain, sibling]


def assemble(root, work):
    stage = data_of(work)
    stage.mkdir()
    os.environ.update(
        PHOTOS=str((data_dir(root) / PHOTOS).resolve()), QUALITY="95", VIEW_SCORE="detr", CUNEIFORM_DATA=str(stage)
    )
    from cuneiform import viewfilter
    from cuneiform.jobs.context import Ctx
    from jobs.specs import i472_mixed as job

    require(viewfilter.version() == viewfilter.face_size_version() == "v0", "expected v0 filters")
    job.check_sources(Ctx(root, "mixed", "run"))
    with chdir(work):
        # view_select writes checkout-relative paths. Preserve those exact names for edge metadata.
        data = stage.relative_to(work)
        record = data / "derived/i472_mixed"
        record.mkdir(parents=True)
        folders = [folder for p in job.base.MIXED for folder in build(root, p, data, record)]
        publish(root, [*folders, record])


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    with TemporaryDirectory(dir=data_dir(Path.cwd()) / "derived", prefix="i472_stage_") as temp:
        assemble(Path.cwd(), Path(temp).resolve())
