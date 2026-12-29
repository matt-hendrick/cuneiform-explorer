"""Edge reading (IDEAS I-071, I-340): which tablet edges a read reads as surfaces of their own, per period, in one
versioned table. Adopted as behaviour by I-340 (F-0145; unconditional, stamped "edges": "v0" in a run's "pipeline"
block, cuneiform.settings.feature_flags.BEHAVIOURS); the recipe key EDGES and the flag EDGE_SCALE are retired (an old config at
the adopted value replays: EDGES at its period's surfaces, EDGE_SCALE=detr_face). v1 (I-361, F-0161, 2026-12-01) sets
MB's row (left, bottom, top) and NB's (measured: none); every other row, the strips and the scale are v0's, so a read
or an edge set made under v0 stands for v1 wherever the period's row is the same (edgeversions.same_reading, strips_compatible).
v2 (I-366, 2026-12-01) adds the face-view guard to the strips (imaging.face_view: a view at least .85 as thick as the
obverse in the same direction, or a copy of a face read, is no edge, and the edge is absent with that reason); it is
applied where strips are cut (imaging.edge_strips) and, for an edge set built before v2, where the reader meets a saved
strip and the faces it reads (guard_saved), so v0 and v1 edge sets are read under v2. A read that reads no edges reads
the same under v1 and v2; one that reads edges reads the same only where the guard removes none of its strips. v2 also
sets NB's row (left, bottom, top: re-measured with the guard) and NA's (measured: none), F-0163.

I-699 adds LB, Old Akkadian, ED III, Old Assyrian and Achaemenid as faces only in v2. In v3 Old Assyrian reads
left, bottom and top (F-0648) with the same strip guard. I-472 borrows neighbour rows on its frozen rosters.

The rule (scripts/recog/face_infer.py):
  * The period selects the row in settings.edge_versions.TABLE. Use the recipe or catalogue period of the frozen set
    the read's tablets make up (records.read_set_code). A read of tablets outside every frozen set names
    it with READ_PERIOD (a set that is known and a READ_PERIOD that disagrees stop). A period whose row says "not
    measured" reads no edges, and the run says so (config.json "edges").
  * Strips: the fatcross views around the obverse that cuneiform.viewfilter.faces names (the view filter's obverse,
    not bare segment_faces), cut and rotated into reading orientation by imaging.edge_strips (the left and right edges
    beside the obverse: the rule-8 fix of I-340). A live cut makes them at read time from the same views as the faces;
    a read of saved crops (FACES_DIR) reads the edge set built with them (EDGES_DIR, build_crops.py writes
    <name>_edges beside every face set <name>; its builder names EDGES=v0 and the view filter; a missing or other set
    stops the run).
  * Scale (was EDGE_SCALE=detr_face): n = strip height / (DETR_K x median height of the eBL-detector boxes of the
    tablet's obverse crop, DETR_DIR/<pid>_o.json); an obverse with < 3 boxes leaves the edges unread (recorded).
  * Each strip is read whole (no columns, no bands), with the faces' model, contrast and decode; its lines carry the
    edge's ATF surface, column 0, no sign_xy.
Only a declared legacy override (cuneiform.settings.feature_flags.LEGACY) turns it off, for a paired comparison with a read
made before it."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.settings.edge_versions import EdgeError, PERIODS, row, strips_compatible

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import numpy as np

SCALE = "detr_face"           # the strip scale rule (I-071): the obverse's detector boxes
SCALE_RULE = ("n = strip height / (DETR_K x median obverse DETR box height, score >= .3); strip read whole at that "
              "scale; lines carry the edge's ATF surface, no sign_xy")
SUFFIX = "_edges"             # build_crops.py writes the edge set of face set <name> as <name>_edges
PERIOD_ENV = "READ_PERIOD"


def version(env: Mapping[str, str] | None = None) -> str | None:
    """The edge reading this process runs: the behaviour's version always (I-340), None only under a declared legacy
    override that turns it off (cuneiform.settings.feature_flags.LEGACY, PIPELINE_LEGACY in ENV, default os.environ)."""
    from cuneiform.settings import feature_flags as FF
    return None if FF.behaviour("edges", env) == FF.OFF else FF.BEHAVIOURS["edges"].version


# the frozen sets whose strips the face-view guard leaves as they were (40c19b8c21:scripts/studies/edge_guard.py census, I-366,
# runs/_diag_i366-guard): a read of one of them made before v2 reads what a v2 read reads. Val sets only were counted.


def guard_saved(surface: str, entry: dict, strip: np.ndarray, faces: dict) -> str | None:
    """The face-view guard (I-366, imaging.face_view) on a saved strip: why the strip STRIP (as its edge set holds it,
    rotated by its entry's "rot") of SURFACE is a face and not an edge, against the faces FACES ({name: crop}) the read
    reads beside it and the entry's obverse_size, or None."""
    from . import imaging as I
    size = entry.get("obverse_size")
    return I.face_view(surface, I.rotate(strip, -int(entry["rot"])), tuple(size) if size else None, faces)


ORDER = ("left", "bottom", "top", "right")    # imaging.EDGE_SURFACES: the order strips are read and lines written


def record(period: str, ver: str) -> dict:
    """What a run records of its row: {period, surfaces, measured, finding, why}."""
    r = row(period, ver)
    return {"period": period, "surfaces": list(r.surfaces or ()), "measured": r.surfaces is not None,
            "finding": r.finding, "why": r.why}


def tag(surf: Sequence[str]) -> str:
    """A run-name tag of the surfaces read: left, bottom, top -> 'edgeLBT'; none -> ''."""
    return ("edge" + "".join(s[0].upper() for s in surf)) if surf else ""


def read_period(pids: Iterable[str], given: str | None, root: Path | str | None = None, sets: list | None = None,
                names: tuple[str | None, str | None] = (None, None)) -> tuple[str, str]:
    """(period, how) of a read of PIDS, NAMES (the source run's name, the read's name) the source run whose tablets
    they are and the read: the recipe or catalogue period of
    the frozen set the read reads (records.read_set_code, as config.json's set_code: a gold version's read is named
    by the version, not its base), or, when they are part of several frozen sets (ur3-val and ur3-val-read), the one
    period all of those are in; else GIVEN (READ_PERIOD). A set whose period GIVEN contradicts, or no period at all,
    stops (EdgeError). sets: as evalsets.frozen_sets() (the default)."""
    from . import records as RC
    from . import recipefile as RP
    pids = set(pids)
    if sets is None:
        from . import evalsets as E
        sets = E.frozen_sets()
    rec = RP.load(root)
    code, how = RC.read_set_code(pids, *names, sets=sets)
    holding = [code] if code is not None else sorted({c for c, _r, ids, _s in sets if pids and pids <= set(ids)})
    pers = set()
    for c in holding:
        try:
            pers.add(RP.period_of_set(rec, c))
        except KeyError:
            pers.add(None)
    only = next(iter(pers)) if len(pers) == 1 else None
    if only is not None:
        per = only
        src = f"set {code} ({how})" if code is not None else f"sets {', '.join(holding)}, all {per} ({how})"
        if given and given != per:
            raise EdgeError(f"{PERIOD_ENV}={given} but the tablets read are {src}")
        return per, src
    return given_period(given, how)


def given_period(given: str | None, how: str) -> tuple[str, str]:
    """(GIVEN, how) for a read whose period is the one it names (READ_PERIOD): read_period's when no frozen set gives
    one (HOW says why), and a portable read's (IDEAS I-586, which looks no frozen set up). None, or no period, stops."""
    if not given:
        raise EdgeError(f"edges (I-340, always on): the tablets read are no frozen set of one recipe period ({how}), so "
                        f"their period, which chooses the edges read (cuneiform.edges.TABLE), is unknown: name it with "
                        f"{PERIOD_ENV}=<{'|'.join(PERIODS)}>")
    if given not in PERIODS:
        raise EdgeError(f"{PERIOD_ENV}={given!r}: one of {', '.join(PERIODS)}")
    return given, f"{PERIOD_ENV} ({how})"


def edges_dir(faces_dir: str | Path) -> str:
    """The edge set build_crops.py writes beside face set FACES_DIR (as given, posix)."""
    return Path(faces_dir).as_posix().rstrip("/") + SUFFIX


def builder_tag(ver: str) -> str:
    return f"EDGES={ver}"


def check_set(manifest: dict, faces_dir: str | Path, ver: str, view_filter: str | None, folder: str | Path) -> str | None:
    """Why the edge set MANIFEST (at FOLDER) cannot be read beside the saved crops FACES_DIR under edges VER and the
    view filter VIEW_FILTER (None: off), or None: built for VER (its builder names EDGES=<ver>), with the view filter
    exactly when it is on (VIEW_FILTER=<v> in its builder), beside these crops (its faces_dir). A set built under an
    earlier version with the same strip rule is read (strips_compatible: v0's sets under v1)."""
    b = str(manifest.get("builder") or "")
    if not any(builder_tag(v) in b for v in strips_compatible(ver)):
        return (f"{folder} was built by {b!r}, not for edges {ver} ({builder_tag(ver)}): rebuild the crops and their "
                f"edge set with python -m cuneiform.crop_set_build")
    vf_named = "VIEW_FILTER=" in b
    if view_filter and f"VIEW_FILTER={view_filter}" not in b:
        return f"{folder} was built without the view filter {view_filter} ({b!r}): its strips are not the crops' views"
    if not view_filter and vf_named:
        return f"{folder} was built with the view filter ({b!r}), the read runs without it (a legacy override)"
    fd = manifest.get("faces_dir")
    from .evalsets import repo_path      # a recorded data/... is under the data root, not the working directory (I-361)
    if fd is None or repo_path(fd).resolve() != Path(faces_dir).resolve():
        return f"{folder} was cut beside {fd!r}, not beside FACES_DIR={Path(faces_dir).as_posix()}"
    return None
