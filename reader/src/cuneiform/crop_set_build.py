"""Build a face-crop set from the photos of a source run with today's segmentation (imaging.segment_faces):
data/ext/detr_in/<NAME>/<pid>_<o|r>.jpg plus faces.json (cuneiform.facecrops), which lists every obverse/reverse face
not found with the reason. For a set whose crops were made some other way, e.g. OB val, whose 2026-11-22 crops were
copied from the face-training index and so lack the faces it drops (> 24 gold lines among them; FINDINGS §86).
Refuses to write into an existing folder (a frozen set's crops are never rebuilt in place); with COMPARE=<old dir>,
prints which crops are new, gone, or differ from the old set.
PHOTOS=dir: where <pid>.jpg is (required: OB val photos are data/train_ob/photos, other sets data/img). Photos from
another folder are staged in data/img (hard links), where every evaluation set keeps its photos.
STAGE=0: do not stage them: for a second photo source of tablets whose data/img photo is another one (IDEAS I-204: the
CDLI photos of eBL-photographed val fragments, kept under the eBL id so the gold is the same). Such a set exists only
as its crops, so it must be read with FACES_DIR (face_infer.py then never opens data/img); the crops' faces.json
records PHOTOS.
QUALITY=q: JPEG quality (required: the 2026-11-22 OB val crops were written at 92, imaging.save's default, so at 92
the faces both sets hold are byte-identical and only the added faces differ; the prepare scripts write 95).
LIST=file: make the source run from a frozen id list first (runs/<SRC_RUN>/tablets/<pid>/, one empty folder per id,
evalsets.id_list: '#' lines are the list's header), for a set that has no source run yet; an existing source run must
hold exactly the list, else the run stops (a source run from another list would be read as this set).
The edge set (IDEAS I-071, I-340; always since I-340, cuneiform.edges): beside every face set <NAME> it writes
data/ext/detr_in/<NAME>_edges, the strips of the same views (imaging.edge_strips: the fatcross views around the
obverse the face set cuts, left and right beside it, rotated into reading orientation; <pid>_edge_<surface>.jpg plus
edges.json, facecrops.EdgeSet), every edge surface of every tablet as a strip or absent with its reason, each strip
with the obverse crop's size (the reader scales it by that crop's detector boxes); its builder names EDGES=v0 and the
view filter, which face_infer checks for a read of these crops. Only a declared legacy override that turns the edge
read off builds none. (EDGES=1, the separate strip build of I-071, and FACES=live are retired: a live read cuts its
strips at read time.)
The view filter (IDEAS I-330 / I-332, F-0138; always on since I-338): faces from cuneiform.viewfilter.faces, not the
bare segment_faces (photographic artefacts never faces; the tablet of a tablet-and-envelope photo; a stacked pair over a
side-by-side one), with the CDLI 2026 catalogue's object_type (a P-number missing from it stops; OBJECT_TYPES=<file>
gives the types instead, cuneiform.objecttypes.provided_types, and the builder names it); recorded in faces.json's
builder ("VIEW_FILTER=v0", which face_infer checks), and every tablet the filter changed or took something from in
view_filter.json beside the crops. Only a declared legacy override (cuneiform.settings.feature_flags.LEGACY) builds unfiltered
crops; VIEW_FILTER is a retired flag (v0 accepted, anything else stops).
FACE_CUT (I-592's face cut v1, not adopted: F-0280) is removed (notebook/REMOVED.md): set to anything but empty it stops.
RESUME=1 continues a build that stopped (a killed or rebooted run; IDEAS I-421's pool, ~3 CPU-h): every CHECKPOINT
tablets (200, a constant) the build saves its state to <NAME>/build.partial.json (the tablets done, both manifests so far, the view
filter's record, the builder and the source run's id list), never to faces.json, which is written only when every
tablet is done (a consumer that finds faces.json finds a complete set). With RESUME=1 an existing NAME must hold that
partial state from the same builder and source list (else the run stops); its tablets are skipped, the rest built,
and a NAME that holds faces.json already is complete (the run says so and writes nothing). Without RESUME an existing
NAME stops, as always.
WORKERS=n builds the tablets on n processes (IDEAS I-574, cuneiform.cropbuild): each tablet is built by one worker,
which writes its crops and strips; this process enters the tablets in list order, so the manifests, the view filter's
record and every checkpoint are those of WORKERS=1, byte for byte. A speed setting only: not in the builders, so a
build stopped at one count resumes at another. Default: min(cpu_count - 2, (free memory - 4 GB) // a worker's
measured peak), printed at the start (cropbuild.workers_setting).
usage: python -m cuneiform.crop_set_build SRC_RUN NAME   (e.g. PHOTOS=data/train_ob/photos QUALITY=92 python -m cuneiform.crop_set_build _ob-val ob_val_v2;
       PHOTOS=data/train_ur3/photos QUALITY=95 LIST=benchmark/ur3_val_read_v0.txt python -m cuneiform.crop_set_build _ur3-val-read ur3_val_read)"""
from typing import Any
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from cuneiform.errors import CheckFailedError, ConfigError, CuneiformError, MissingInputError, StaleArtifactError
from cuneiform.paths import repo_files as AR
from cuneiform import evalsets as E, facecrops as FC, objecttypes as OT, viewfilter as VF
from cuneiform.settings import feature_flags as FF, removed_options as RM
from cuneiform import edges as ED
from cuneiform import cropbuild as CB


PARTIAL = "build.partial.json"     # a build's state until faces.json is written (RESUME=1)
CHECKPOINT = 200                   # tablets between two saves of PARTIAL


def compare(old: Path, new: Path) -> dict[str, list[str]]:
    a = {f.name for f in old.glob("*.jpg")} | {f.name for f in old.glob("*.png")}
    b = {f.name for f in new.glob("*.jpg")}
    differ = sorted(n for n in a & b if (old / n).read_bytes() != (new / n).read_bytes())
    return {"new": sorted(b - a), "gone": sorted(a - b), "differ": differ}


def stage_photos(pids: list[str], photos: Path, img: Path = Path("data/img")) -> int:
    """Put each set photo in data/img, where every evaluation set keeps its photos (the prepare scripts copy theirs
    there) and where the viewer and live-segmentation reads look. A hard link, so no second copy on disk; a different
    photo already there stops the run (rule 4). Returns how many were staged."""
    n = 0
    img.mkdir(parents=True, exist_ok=True)
    for p in pids:
        src, dst = photos / f"{p}.jpg", img / f"{p}.jpg"
        if dst.exists():
            if dst.resolve() != src.resolve() and dst.read_bytes() != src.read_bytes():
                raise StaleArtifactError(text=f"{dst} exists and differs from {src}: two photos for one tablet; "
                                              "resolve by hand",
                                         reason=f"differs from {src}: two photos for one tablet; resolve by hand",
                                         path=str(dst), exists=True, ids=(p,))
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        n += 1
    return n


def source_run_from_list(src: Path, ids_file: Path) -> int:
    """Make src/tablets/<pid>/ for every id of the list; if src/tablets exists it must hold exactly the list. Returns
    how many folders were made."""
    ids = E.id_list(ids_file)
    if len(set(ids)) != len(ids):
        raise ConfigError(reason=f"{ids_file} lists an id twice",
                          ids=tuple(sorted({i for i in ids if ids.count(i) > 1})))
    t = src / "tablets"
    if t.exists():
        have = {d.name for d in t.iterdir() if d.is_dir()}
        if have != set(ids):
            raise StaleArtifactError(text=f"{t} exists and holds {len(have - set(ids))} tablets not in {ids_file} "
                                          f"and lacks {len(set(ids) - have)} of it: not the same set; remove it by "
                                          "hand or choose another name",
                                     reason=f"not the set of {ids_file}; remove it by hand or choose another name",
                                     path=str(t), exists=True)
        return 0
    for p in ids:
        (t / p).mkdir(parents=True)
    return len(ids)


def resume_state(out: Path) -> str:
    """"new" (no folder yet), "resume" (RESUME=1 and the folder holds a stopped build's PARTIAL) or "complete" (RESUME=1
    and faces.json is written: nothing to do); anything else stops (an existing folder without RESUME=1, a folder with
    neither file, a RESUME that is not 0 or 1)."""
    resume = os.environ.get("RESUME", "0")
    if resume not in ("0", "1"):
        raise ConfigError(subject=f"RESUME={resume!r}", reason="1 (continue a stopped build of NAME) or 0 (a new "
                                                               "build, the default)", setting="RESUME")
    if not out.exists():
        return "new"
    if resume == "0":
        raise StaleArtifactError(reason="crops are never rebuilt in place; choose a new name (RESUME=1 continues a "
                                        f"build that stopped, from its {PARTIAL})", path=str(out), exists=True)
    if (out / FC.MANIFEST).exists():
        print(f"{out}: complete already ({FC.MANIFEST} written); nothing to resume")
        return "complete"
    if not (out / PARTIAL).exists():
        raise StaleArtifactError(text=f"{out} exists with neither {FC.MANIFEST} nor {PARTIAL}: not a build this "
                                      "script can resume",
                                 reason=f"neither {FC.MANIFEST} nor {PARTIAL}: not a build this script can resume",
                                 path=str(out), exists=True)
    return "resume"


def files_in(tablets: dict[str, Any]) -> int:
    """The crops (or strips) a manifest's tablets name."""
    return sum("file" in v for t in tablets.values() for v in t.values())


class Partial:
    """A build's state in OUT/PARTIAL (RESUME=1): the tablets done, both manifests so far and the view filter's record,
    saved every CHECKPOINT tablets (rename: never half written). Loading one checks it is this build's: the same
    builders and the same source id list."""

    def __init__(self, out: Path, cs: FC.CropSet, es: FC.EdgeSet | None, pids: list[str]) -> None:
        self.f, self.cs, self.es, self.pids = out / PARTIAL, cs, es, pids
        self.ids_sha1 = hashlib.sha1(" ".join(pids).encode()).hexdigest()
        self.done: set[str] = set()
        self.rec: dict[str, Any] = {}
        if self.f.exists():
            self._load()
        self.save()

    def _load(self) -> None:
        part = json.loads(self.f.read_text(encoding="utf-8"))
        es = self.es
        if (part["builder"], part.get("edges_builder"), part["ids_sha1"]) != (
                self.cs.builder, es.builder if es is not None else None, self.ids_sha1):
            raise StaleArtifactError(reason=f"{self.f} is the state of another build ({part['builder']!r}, {part['n']} "
                                            "source tablets): not this one; choose a new name", path=str(self.f))
        self.done, self.rec, self.cs.tablets = set(part["done"]), part["view_filter"], part["faces"]
        if es is not None:
            es.tablets, es.photo_sha1 = part["edges"], part["edge_photo_sha1"]
        print(f"RESUME=1: {len(self.done)} of {len(self.pids)} tablets built before; building the other "
              f"{len(self.pids) - len(self.done)}")

    def todo(self) -> list[str]:
        return [p for p in self.pids if p not in self.done]

    def mark(self, pid: str) -> None:
        self.done.add(pid)
        if len(self.done) % CHECKPOINT == 0:
            self.save()
            print(f"{len(self.done)} of {len(self.pids)} tablets", flush=True)

    def save(self) -> None:
        es = self.es
        tmp = self.f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"builder": self.cs.builder, "edges_builder": es.builder if es is not None else None,
                                   "ids_sha1": self.ids_sha1, "n": len(self.pids), "done": sorted(self.done),
                                   "faces": self.cs.tablets, "edges": es.tablets if es is not None else None,
                                   "edge_photo_sha1": es.photo_sha1 if es is not None else None,
                                   "view_filter": self.rec}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.f)


def finish(out: Path, part: Partial, vfilter: str | None, edges_tag: str) -> None:
    """Write the edge manifest, the view filter's record and faces.json last (it says the set is complete), then drop
    the build's PARTIAL; print the counts."""
    cs, es, rec, n = part.cs, part.es, part.rec, len(part.pids)
    nf = files_in(cs.tablets)
    if es is not None:
        es.save()
        print(f"{es.dir}: {n} tablets, {files_in(es.tablets)} edge strips ({edges_tag}; the absent ones listed in "
              f"{FC.EDGE_MANIFEST})")
    if vfilter not in (None, ""):
        (out / "view_filter.json").write_text(json.dumps({"version": vfilter, "rule": VF.RULE[vfilter],
                                                         "tablets": rec}, indent=1), encoding="utf-8")
        print(f"{VF.ENV}={vfilter}: {len(rec)} tablets changed or with an artefact taken out (view_filter.json)")
    cs.save()
    part.f.unlink()
    print(f"{out}: {n} tablets, {nf} faces, {2 * n - nf} absent (listed in {FC.MANIFEST})")


def filter_settings(pids: list[str]) -> tuple[str | None, dict[str, str | None], str]:
    """The view filter's version, the tablets' object types and the builders' note of them, each stopping on a bad
    setting."""
    try:
        vfilter = VF.version()
    except VF.ViewFilterError as e:
        raise ConfigError(reason=str(e)) from e
    types: dict[str, str | None] = {}
    if vfilter not in (None, ""):
        try:
            types = OT.object_types(pids)
        except OT.ObjectTypeError as e:
            raise CuneiformError(reason=str(e)) from e
    given = f", object types {OT.types_source()}" if vfilter not in (None, "") and os.environ.get(OT.TYPES_ENV, "") else ""
    return vfilter, types, given


def main(src: str, name: str) -> None:
    FF.start(FF.BC)        # retired flags and legacy overrides (I-338)
    RM.check(os.environ, RM.BUILD_CROPS, "build_crops.py")   # FACE_CUT stops: removed (I-632)
    if not os.environ.get("PHOTOS", ""):
        raise ConfigError(reason="PHOTOS is not set: name the folder holding the set's <pid>.jpg photos",
                          setting="PHOTOS")
    if not os.environ.get("QUALITY", ""):
        raise ConfigError(reason="QUALITY is not set: give the JPEG quality (92 matches the 2026-11-22 OB val crops)",
                          setting="QUALITY")
    photos = Path(os.environ["PHOTOS"])
    out = Path(f"data/ext/detr_in/{name}")
    state = resume_state(out)
    if state == "complete":
        return
    edges = ED.version()                            # the edge set beside every face set (I-340); None: legacy off
    eout = Path(ED.edges_dir(out))
    if edges not in (None, "") and eout.exists() and state != "resume":
        raise StaleArtifactError(reason="an edge set is never rebuilt in place; choose a new name",
                                 path=str(eout), exists=True)
    if os.environ.get("LIST", ""):
        print(f"runs/{src}: {source_run_from_list(AR.run_dir(src, "."), AR.resolve_argument(os.environ['LIST']))} source folders made "
              f"from {os.environ['LIST']}")
    pids = sorted(d.name for d in (AR.run_dir(src, ".") / "tablets").iterdir())
    miss = [p for p in pids if not (photos / f"{p}.jpg").exists()]
    if miss:
        raise MissingInputError(reason=f"{len(miss)} tablets of runs/{src} have no photo in {photos}: {miss[:5]}",
                                path=str(photos), ids=tuple(miss))
    stage = os.environ.get("STAGE", "1")
    if stage not in ("0", "1"):
        raise ConfigError(subject=f"STAGE={stage!r}", reason="1 (stage the photos in data/img, the default) or 0 (do "
                                                             "not)", setting="STAGE")
    if photos.resolve() != Path("data/img").resolve():
        if stage == "1":
            print(f"staged {stage_photos(pids, photos)} photos from {photos} in data/img")
        else:
            print(f"STAGE=0: photos left in {photos}, not staged in data/img; read these crops with FACES_DIR={out}")
    vfilter, types, given = filter_settings(pids)
    cs = FC.CropSet(out, f"scripts/data/build_crops.py {src} (PHOTOS={photos.as_posix()}"
                         + (f", {VF.ENV}={vfilter}" if vfilter not in (None, "") else "") + given + ")", quality=int(os.environ["QUALITY"]))
    es = FC.EdgeSet(eout, f"scripts/data/build_crops.py {src} (PHOTOS={photos.as_posix()}"
                          + (f", {VF.ENV}={vfilter}" if vfilter not in (None, "") else "") + given + f", {ED.builder_tag(edges)})",
                    out.as_posix(), quality=int(os.environ["QUALITY"])) if edges not in (None, "") else None
    part = Partial(out, cs, es, pids)
    workers, why = CB.workers_setting()
    todo = part.todo()
    print(f"{CB.ENV}={workers} ({why}): {len(todo)} tablets to build", flush=True)
    spec = CB.Spec(out.as_posix(), cs.builder, cs.quality, photos.as_posix(), vfilter, types,
                   es.dir.as_posix() if es is not None else None, es.builder if es is not None else "")
    for t in CB.run(spec, todo, workers):      # in the order of todo, whatever process built it
        cs.tablets[t.pid] = t.faces
        if es is not None:
            if t.edges is None:
                raise CheckFailedError(subject=t.pid, reason=f"its worker built no edge entry for {es.dir}",
                                       check="invariant", ids=(t.pid,))
            es.tablets[t.pid], es.photo_sha1[t.pid] = t.edges
        if t.view_filter is not None:
            part.rec[t.pid] = t.view_filter
        part.mark(t.pid)
    finish(out, part, vfilter, f"edges {edges}")
    if os.environ.get("COMPARE", ""):
        d = compare(Path(os.environ["COMPARE"]), out)
        for k, v in d.items():
            print(f"{k} vs {os.environ['COMPARE']}: {len(v)} {v}")


def cli() -> None:
    """The command (python -m cuneiform.crop_set_build): SRC_RUN NAME, else the usage."""
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])


if __name__ == "__main__":
    cli()
