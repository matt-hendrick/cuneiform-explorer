"""Face-level dataset for the segmentation-free recogniser (FINDINGS §33): every single-column face
with >= 2 gold lines becomes one sample: a deskewed, CLAHE'd grey crop scaled so the mean line pitch is
PITCH px (pitch from the gold line count; the model is trained with scale jitter so inference can use
an estimate), paired with the face's visible sign sequence with "<nl>" between lines.
No line segmentation is involved, so faces the line counter gets wrong are usable.
COLUMNS=1 (FINDINGS §62): instead, tablets with >= 2 columns on a face give one sample per gold column: the face
split into k equal-width parts (k = the surface's gold column count; equal widths match the gold-count oracle,
§59), obverse columns left to right, reverse columns right to left. Files <pid>_<o|r><column>.png. A tablet is in the
column set when its obverse or reverse gold has a column (is_multi; columns on a seal, edge or envelope do not count).
Excludes every evaluation pid (test holdout, Tier B OB, all data/manifest_*.jsonl, benchmark/*_splits_v0.json), and for
eBL photos (TRAIN_DIR/selection.jsonl) every fragment whose CDLI number is excluded or shared with an excluded fragment.
Texts come from the CDLI corpus, or from TRAIN_DIR/texts.jsonl ({"pid", "atf"} in C-ATF) when it exists, e.g. eBL
fragments (scripts/data/ebl_photos.py), whose ids are museum numbers.
IDS_FILE / TEXTS_FILE override TRAIN_DIR/ids.txt and texts.jsonl (a snapshot of a running download,
47d20b1226:scripts/data/ebl_snapshot.py); photos are always TRAIN_DIR/photos/<id>.jpg.
A face naming only `@column 1` is single-column (IDEAS I-206; always since I-338, stamped "lone_column1": "v0"; the
flag LONE_COLUMN1 is retired: single is accepted, anything else stops; drops.json "lone_column1" says "single" as before).
Every face that does not become a sample is counted by reason in OUT_DIR/drops.json and printed (I-099 (c)): a
tablet whose text or photo fails is no longer dropped silently, and its ids are listed.
Every tablet of the id list is accounted for (IDEAS I-402, rule 4): OUT_DIR/tablet_drops.jsonl holds one row
{"pid", "samples", "reasons"} per tablet the build leaves out (samples 0) or loses a face of, sorted by id, with every
reason: the build's exclusions, no gold text, beyond max_tablets, routed to the other set (a multi-column tablet in a
single-column build, or the reverse: silent until I-402, so faces_nb3 indexed 739 tablets fewer than it was offered
with no reason), and each face's drop. drops.json "tablet_drops" counts them (offered, left out, by first reason). A
tablet that gives no sample and no reason stops the build. Sets built before I-402 get the file from
9d1c3c36fa:scripts/data/tablet_drops_backfill.py (reconstructed, and its meta file says how).
Each row also holds "dollars", the `$` lines of its face, column or band (row_dollars; IDEAS I-209), from which
train_face.py SCALE_BLANK=count added blank lines to the scale (removed by I-259, §86 item 81: no gain); sets built before it get the field from
47d20b1226:scripts/data/add_face_dollars.py.
The targets are atf.parse's signs under the current gold parse (atf.GOLD_PARSE, the scorer's): drops.json records it as
"gold_parse" (a set without the field was built under v1 or older; v2, 2026-11-29: the Amarna red verse point `:r:` is
punctuation, no longer a sign R; IDEAS I-073, FINDINGS §86 item 113; v3, 2026-11-29: `/` alternatives keep their first
reading, bracket debris is no sign; IDEAS I-270). relabel_faces.py brings an older set up to it. A build from a
texts.jsonl also records the eBL converter that wrote it ("gold_source" "ebl_converter", atf.texts_converter: the
texts file's sidecar <stem>.meta.json; with none, v0 for a file written before 2026-11-29, whose lines labelled "a+1."
stay in eBL notation, IDEAS I-270, and a later file without one stops the build before anything is built, IDEAS I-298).
GOLD_PARSE (IDEAS I-270 / I-231, 2026-11-29): the gold parse version the targets are read under (atf.GOLD_PARSES;
unset: atf.GOLD_PARSE, the scorer's current one); an unknown version stops; drops.json records the one used. A build
made while a newer parse is pending names its version, so the set can be relabelled (relabel_faces.py) when it lands.
Photo-matches-gold (photogold.builder_warnings, FINDINGS §86 item 116): besides the museum-number check before the
pool, each tablet's views are checked after segment_faces (a gold face with >= 20 visible signs and no such view);
both are warnings, printed and recorded in drops.json "photo_gold_warnings", never drops.
DROP_FILE (IDEAS I-190): faces whose crop is known not to show their text (from eBL's sign boxes: scale bars or edge
views taken as faces), one per line `ID FACE REASON...` with FACE obverse, reverse or all (named after the swap); each
is dropped with "drop list: REASON" counted in drops.json. A SWAP_FILE or DROP_FILE id that is not a tablet of the
build, a face listed twice, or a listed swap whose photo has no obverse/reverse pair stops the build (rule 4).
DRY_RUN=1 (IDEAS I-276): everything as a build (exclusions, lists, crops, scales, drops) except that no face image is
written: OUT_DIR gets index.jsonl and drops.json ("dry_run": true) only, for counts before a build. OUT_DIR's name may
not start with "faces_" (a dry run is never a face set a trainer could pick up); any value but 1 stops.
The view filter (IDEAS I-330 / I-332, F-0138; in this builder since 2026-12-01, I-338; v1 here since later that day,
F-0159, while reads stay at v0; stamped "view_filter": "v1" in drops.json "pipeline"): each photo's faces come from
cuneiform.viewfilter.faces, not the bare layout rule (photographic artefacts never faces: on a one-face eBL photo the BM
colour chart was named the reverse, v1 also the BM scale bar and small print; the tablet of a tablet-and-envelope
photo; a stacked pair over a side-by-side one, v1 the centre column of a fat cross; v1: overlapping views one view and
the face-size rule, so the edge or blank back of a one-face photo is no reverse), with the CDLI 2026 catalogue's object type for a
P-number (none for an eBL id; a P-number the catalogue lacks is read with none, so the envelope rule cannot fire on it,
and is listed in drops.json "view_filter" "no_catalogue_row"). drops.json "view_filter" records the version, the rule,
the catalogue and every tablet the filter changed or took an artefact from. SWAP_FILE / DROP_FILE were
made from the layout rule's views: a listed tablet whose obverse / reverse the filter names otherwise stops the build
(remake the list under the filter), unless DROP_FILE drops both its faces and
SWAP_FILE does not list it (no view of it is used; I-411). A list remade under the filter carries a
sidecar <stem>.meta.json naming the filter version and, per remade tablet, the views its lines were decided on; the
build stops unless the filter names exactly those (read_list_remade; I-330's faces_nb3vf, faces_nb3vf2). Face sets built before 2026-12-01 were cut with
the bare layout rule and are NOT rebuilt here: rebuilding them changes training data, a separate decision (I-330's
census of the training photo pools: benchmark/reports/view_filter_train_census_v0.json). Only a declared legacy override
(cuneiform.settings.feature_flags.LEGACY) builds with the bare layout rule.
INPUT (I-041(c)'s chroma samples) is removed (I-632, notebook/REMOVED.md): set to anything but empty or grey it stops.
usage: build_face_dataset.py TRAIN_DIR OUT_DIR [workers] [max_tablets]"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
import contextlib
import json
import math
import os
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import cv2

sys.path.insert(0, "src")
from cuneiform import atf as A, corpus as C, imaging as I, photogold as PG  # noqa: E402
from cuneiform.reader import face_arrays as FA  # noqa: E402
from cuneiform import rootswitch as RS, objecttypes as OT, viewfilter as VF  # noqa: E402
from cuneiform.settings import feature_flags as FF  # noqa: E402
from cuneiform.settings import removed_options as RM  # noqa: E402
from cuneiform.processes import pool as parallel  # noqa: E402
from cuneiform import ondisk_files as ODF, tabletdrops as TD  # noqa: E402
from cuneiform import facetarget as FT  # noqa: E402

PIPELINE = FF.start("scripts/data/build_face_dataset.py")   # retired flags, legacy overrides; the stamp (I-338)
from cuneiform import leakguard as LG  # noqa: E402  (the one leak guard, 2026-12-13)
from cuneiform.evalsets import ebl_exclusions, production_exclusions  # noqa: E402
from cuneiform.museumkeys import MUSEUM_KEY_RULE  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import TextIO

    import numpy as np

RS.use_data_root()          # a worktree reads the CDLI snapshots and the sign list under CUNEIFORM_DATA (no-op in the checkout)
VIEW_FILTER = VF.version(script=VF.BUILDER)  # the view filter (docstring; v1 here): None only under a legacy override
VF_REC = "view filter: "    # a work() result line carrying the filter's record of a tablet (JSON), not a drop
RM.check(os.environ, RM.BUILD_FACE_DATASET, "build_face_dataset.py")   # TEXT_MATCH, UNREAD_TARGET stop: removed

# EXCLUSIONS=production (IDEAS I-212; default unset: leakguard.exclusions(False)): leave out only what a
# production reader must not train on (evalsets.production_exclusions: unread single-use tests, their twins,
# near-copies v1|v2 and museum-number matches, non-frozen evaluation pools), so the val sets and the tests already
# read are built. Recorded in drops.json; any other value stops.
EXCLUSIONS = FF.get("EXCLUSIONS")
if EXCLUSIONS not in ("training", "production"):
    sys.exit(f"EXCLUSIONS={EXCLUSIONS!r}: expected production (or unset)")
if EXCLUSIONS == "training" and (FF.get("SAME_OBJECT") or LG.SAME_OBJECT) != LG.SAME_OBJECT:
    sys.exit(f"SAME_OBJECT={FF.get('SAME_OBJECT')!r}: the leak guard reads {LG.SAME_OBJECT} (cuneiform.leakguard)")

_dry = os.environ.get("DRY_RUN", "0")
if _dry not in ("0", "1"):
    sys.exit(f"DRY_RUN={_dry!r}: expected 1 (no images written) or unset")
DRY_RUN = _dry == "1"

PITCH = FA.PITCH
MAX_LINES = 24
MAX_W = 2000


def face_sample(face_bgr: np.ndarray, n: int) -> np.ndarray:
    return FA.face_sample(face_bgr, n)


COLUMNS = FF.get("COLUMNS") == "1"
# Long faces in bands (IDEAS I-096 (c), FINDINGS §86 item 19; always on since I-338, stamped "long_bands": "v1"): a
# face or column with more than MAX_LINES gold lines (10.6% of OB training text) becomes k = ceil(n / MAX_LINES)
# samples: equal-height horizontal bands of the crop, each with its equal share of the gold lines, top to bottom. This
# mirrors how face_infer.py reads long faces (equal bands, each with its share of the line count); a cut can split a
# line, as at inference. Recorded in drops.json "long_bands" (true) and "pipeline". LONG_BANDS is a retired flag
# (I-338): 1 is accepted, anything else stops (the drop path is gone; notebook/REMOVED.md).
LONG_BANDS = True
GOLD_PARSE = FF.get("GOLD_PARSE") or A.GOLD_PARSE
PARSE_OPTS = A.gold_parse_options(GOLD_PARSE)          # an unknown version stops here (rule 4)
PG_WARN = "photo-gold warning: "                     # a work() result line that is a warning, not a drop

# Tablet-level reasons and the per-tablet record (IDEAS I-402): cuneiform.tabletdrops (OUT_DIR/tablet_drops.jsonl); the
# routing reasons are not face drops, so drops.json "dropped" (faces by reason) never counts them
TABLET_DROPS, EXCLUDED, NO_TEXT, BEYOND_MAX = TD.FILE, TD.EXCLUDED, TD.NO_TEXT, TD.BEYOND_MAX
ROUTED_MULTI, ROUTED_SINGLE, ROUTED = TD.ROUTED_MULTI, TD.ROUTED_SINGLE, TD.ROUTED


def samples(im: np.ndarray, crop_box: tuple[int, int, int, int], gl: list[A.Line], p: str, nm: str, tag: str,
            out: str | Path) -> list[Any]:
    """sample() for one face or column, or for each band of a long one (LONG_BANDS): rows (dicts) and drop reasons."""
    if len(gl) <= MAX_LINES:
        return [sample(im, crop_box, gl, p, nm, tag, out)]
    x, y, w, h = crop_box
    n = len(gl); k = math.ceil(n / MAX_LINES)
    res = []
    for b in range(k):
        i0, i1 = band_range(n, b, k)
        box = (x, y + h * i0 // n, w, h * i1 // n - h * i0 // n)
        r = sample(im, box, gl[i0:i1], p, nm, f"{tag}b{b}", out)
        res.append({**r, "band": [b, k]} if isinstance(r, dict) else r)
    return res


def band_range(n: int, b: int, k: int) -> tuple[int, int]:
    """Gold lines [i0, i1) of band b of k of an n-line face (LONG_BANDS: equal shares, top to bottom)."""
    return n * b // k, n * (b + 1) // k


def row_dollars(t: A.Text, row: dict[str, Any]) -> list[str]:
    """The `$` lines (atf.Dollar text) that stand on a built row's face, column and band, in order: the row's surface
    (in a COLUMNS set, its column), and for a LONG_BANDS band the $ lines that follow one of its gold lines (a $ line
    before the face's first line goes with band 0). Stored as the row's "dollars" (IDEAS I-209: train_face.py
    SCALE_BLANK counts the blank ones in the scale)."""
    idx = [i for i, l in enumerate(t.lines)
           if l.surface == row["face"] and ("column" not in row or l.column == row["column"])]
    i0, i1 = band_range(len(idx), *row["band"]) if "band" in row else (0, len(idx))
    out: list[str] = []
    for d in t.dollars:
        if d.surface != row["face"] or ("column" in row and d.column != row["column"]):
            continue
        j = max(sum(1 for i in idx if i < d.after) - 1, 0)   # the face line it follows (0: before the first)
        if i0 <= j < i1:
            out.append(d.text)
    return out


def gold_texts(tdir: str | Path) -> dict[str, Any]:
    """{id: C-ATF} for a build: TEXTS_FILE, else TRAIN_DIR/texts.jsonl when it exists (eBL fragments), else the CDLI corpus."""
    if os.environ.get("TEXTS_FILE", "") and not Path(os.environ["TEXTS_FILE"]).exists():   # named: never the CDLI corpus
        sys.exit(f"TEXTS_FILE {os.environ['TEXTS_FILE']} does not exist (it fell back to the CDLI corpus; IDEAS I-229)")
    tf = Path(os.environ.get("TEXTS_FILE") or f"{tdir}/texts.jsonl")
    return {r["pid"]: r["atf"] for r in map(json.loads, open(tf, encoding="utf-8"))} if tf.exists() else C.texts()


def gold_source(tdir: str | Path) -> dict[str, Any]:
    """drops.json's "gold_source": the texts file the build reads (I-211) and the eBL converter that wrote it
    (atf.texts_converter, which stops on an unrecorded one: IDEAS I-298), else the CDLI snapshot."""
    src = Path(os.environ.get("TEXTS_FILE") or f"{tdir}/texts.jsonl")
    try:
        return {"texts_file": str(src), "ebl_converter": A.texts_converter(src)} if src.exists() else \
            C.snapshot_record()
    except A.TextsMetaError as e:
        sys.exit(f"{e} (rule 4: nothing built)")


def build_exclusions(tdir: str | Path) -> set[str]:
    """Ids a build of TRAIN_DIR must leave out: leakguard.exclusions(False) (production: production_exclusions), and
    for eBL photos (TRAIN_DIR/selection.jsonl) the fragments whose CDLI number is excluded or shared with an excluded
    fragment (§89), or whose museum number (v1 | v2 of the key, MUSEUM_KEY_RULE, recorded in drops.json) meets an
    excluded one's (§86 item 73), OB val and Ur III val counted as excluded there (leakguard.exclusions(True))."""
    excl = production_exclusions() if EXCLUSIONS == "production" else LG.exclusions(False)
    sel_f = Path(tdir) / "selection.jsonl"
    if sel_f.exists():
        with open(sel_f, encoding="utf-8") as fh:
            sel = [json.loads(ln) for ln in fh]
        dropped = ebl_exclusions(sel,
                                 excl if EXCLUSIONS == "production" else LG.exclusions(True))
        print(f"eBL fragments left out by CDLI or museum number (a near-copy or another piece of an excluded tablet): {len(dropped)}",
              " ".join(sorted(dropped)[:8]))
        excl = excl | dropped
    return excl


TAG_CHARS = {"'": "p", "?": "q", "*": "s", "!": "e", "#": "h"}


def file_tag(tag: str) -> str:
    """A column/band tag safe in a file name on Windows: ATF column flags become letters (1' -> 1p, 2? -> 2q,
    2* -> 2s), anything else outside [A-Za-z0-9] becomes "_". Plain tags (1, 2, b0) are unchanged, so existing sets keep
    their names."""
    return "".join(ch if ch.isascii() and ch.isalnum() else TAG_CHARS.get(ch, "_") for ch in tag)


def sample(im: np.ndarray, crop_box: tuple[int, int, int, int], gl: list[A.Line], p: str, nm: str, tag: str,
           out: str | Path) -> dict[str, Any] | str:
    """One training row for the lines `gl` read from `crop_box` of the photo, or the reason it is dropped (a str)."""
    if len(gl) < 2:
        return "fewer than 2 gold lines"
    if len(gl) > MAX_LINES:
        return f"more than {MAX_LINES} gold lines"
    seq, nvis, clean_frac = FT.face_target(gl)
    if nvis < 3:
        return "fewer than 3 visible gold signs"
    g = face_sample(I.crop(im, crop_box), len(gl))
    if g.shape[1] > MAX_W:
        return f"scaled sample wider than {MAX_W} px"
    fn = f"{p}_{nm[0]}{file_tag(tag)}.png"
    if not DRY_RUN and not cv2.imwrite(f"{out}/faces/{fn}", g):     # an unwritable name left a row with no image (I-190 review)
        raise OSError(f"could not write {out}/faces/{fn}")
    return {"pid": p, "face": nm, "file": fn, "n_lines": len(gl), "signs": seq,
            "clean_frac": clean_frac, "h": g.shape[0], "w": g.shape[1]}


SINGLE_ON_MULTI = "single-column face of a multi-column tablet"


def column_rows(im: np.ndarray, faces: dict[str, I.Face], t: A.Text, p: str,
                out: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    """(rows, drop reasons) for a multi-column tablet: one sample per gold column of each face with 2+ columns. Every
    face with gold lines that gives no sample is a recorded drop, including a face with one gold column (it belongs to
    neither the single-column nor the column set: SINGLE_ON_MULTI, silent before I-205)."""
    rows, drops = [], []
    for nm in ("obverse", "reverse"):
        cols = list(dict.fromkeys(l.column for l in t.lines if l.surface == nm))
        if (p, nm) in DROPS or (p, nm) in PANEL_DROPS:
            if cols:
                drops.append(f"drop list: {drop_reason(p, nm)}")
            continue
        if nm not in faces:
            if cols:
                drops.append(f"no {nm} view found in the photo")
            continue
        if len(cols) < 2:
            if cols:
                drops.append(SINGLE_ON_MULTI)
            continue
        x, y, w, h = faces[nm].box
        k = len(cols)
        for i, c in enumerate(cols):
            j = i if nm == "obverse" else k - 1 - i          # reverse: column 1 is the rightmost part
            box = (x + w * j // k, y, w * (j + 1) // k - w * j // k, h)
            for r in samples(im, box, [l for l in t.lines if l.surface == nm and l.column == c], p, nm, c, out):
                if isinstance(r, dict):
                    r = {**r, "column": c, "k": k}
                    rows.append({**r, "dollars": row_dollars(t, r)})
                else:
                    drops.append(r)
    return rows, drops


FACES = ("obverse", "reverse")
NO_FACE_GOLD = "no obverse/reverse gold lines"
# A text whose obverse/reverse lines are all of unknown position ("x.", "x.1."; IDEAS I-226) is an excerpt, mostly an
# OB date formula on a fully inscribed tablet (8 train_ob photos would otherwise give a 2-line "obverse")
EXCERPT_GOLD = "gold is only lines of unknown position (an excerpt)"


def is_multi(t: A.Text) -> bool:
    """Does the tablet belong to the column set (COLUMNS=1)? Only obverse and reverse columns count: a seal impression,
    an edge or an envelope written in columns (`@seal 1` + `@column 1`, `@left` + `@column 2`) does not make the
    tablet's faces multi-column. Until I-205 any column did, which sent 901 single-column Ur III tablets of
    data/train_ur3 to the column builder, where no face had 2+ columns: they were in neither set and no drop was
    recorded (FINDINGS §86 item 61)."""
    return A.faces_have_columns(t, lone_column1_single=LONE_COLUMN1 == "single")


# The lone column-1 routing (IDEAS I-206, decided 2026-11-26; applied from the I-207 rebuild on; always since I-338,
# behaviour "lone_column1" v0): a tablet whose obverse/reverse names only `@column 1` (mostly a fragment with one
# surviving column) goes to the single-column builder. The routing every set before I-207 was built with ("multi": such
# a tablet went to the column builder and was dropped there as SINGLE_ON_MULTI: 511 OB and 48 Ur III corpus tablets)
# is gone with the retired flag LONE_COLUMN1 (single accepted); the commit before I-338's retirement reproduces it.
# Recorded in drops.json ("lone_column1": "single", as before, and the pipeline stamp).
LONE_COLUMN1 = "single"


def face_rows(im: np.ndarray, faces: dict[str, I.Face], t: A.Text, p: str,
              out: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    """(rows, drop reasons) for a single-column tablet: one sample per face (obverse, reverse) with gold lines."""
    rows, drops = [], []
    for nm in FACES:
        gl = [l for l in t.lines if l.surface == nm]
        if (p, nm) in DROPS or (p, nm) in PANEL_DROPS:   # after the swap: the list names the face, not the view
            if gl:
                drops.append(f"drop list: {drop_reason(p, nm)}")
            continue
        if nm not in faces:
            if gl:
                drops.append(f"no {nm} view found in the photo")
            continue
        for r in samples(im, faces[nm].box, gl, p, nm, "", out):
            if isinstance(r, dict):
                rows.append({**r, "dollars": row_dollars(t, r)})
            elif gl:                                 # a face with no gold lines is not a loss
                drops.append(r)
    return rows, drops


def photo_faces(im: np.ndarray, otype: str | None = None) -> tuple[list[I.Face], dict[str, Any] | None]:
    """(faces, the view filter's record or None) of a photo: viewfilter.faces with the catalogue object type OTYPE
    (the record when it changed something or took an artefact out), or the bare layout rule under a legacy override."""
    if VIEW_FILTER not in (None, ""):
        ch = VF.faces(im, otype, version=VIEW_FILTER)
        return ch.faces, (ch.record() if ch.artefacts or ch.rule not in (None, "") else None)
    return I.segment_faces(im), None


def object_types(ids: list[str]) -> tuple[dict[str, Any], list[str]]:
    """({id: catalogue object type or None}, the P-numbers the CDLI 2026 catalogue has no row for): those are read with
    no type (the docstring's explicit exception: the envelope rule cannot fire on them), listed in drops.json."""
    try:
        return OT.object_types(ids), []
    except OT.ObjectTypeError:
        got, miss = {}, []
        for i in ids:
            try:
                got.update(OT.object_types([i]))
            except OT.ObjectTypeError:
                got[i], miss = None, miss + [i]
        return got, miss


def dropped_whole(p: str) -> bool:
    """Does DROP_FILE drop both faces of P with no swap listed? Then no view of it is used, so a view the filter names
    otherwise than the layout rule the list was made from cannot change what the list decided (I-411: a column build
    whose drop list leaves out whole tablets the guards hit)."""
    return p not in SWAPS and all((p, nm) in DROPS for nm in FACES)


def work(arg: tuple[str, str, str, str] | tuple[str, str, str, str, str | None]) -> tuple[list[dict[str, Any]], list[str]]:
    """(rows, drop reasons) for one tablet; ARG (id, text, TRAIN_DIR, OUT_DIR[, catalogue object type])."""
    p, text, tdir, out = arg[:4]
    otype = arg[4] if len(arg) > 4 else None
    try:
        t = A.parse(text, p, **PARSE_OPTS)
    except Exception as e:
        return [], [f"ATF parse error ({type(e).__name__}): {p}"]
    if is_multi(t) != COLUMNS:                       # belongs to the other (single / multi-column) set: recorded (I-402)
        return [], [ROUTED_SINGLE if COLUMNS else ROUTED_MULTI]
    if not any(l.surface in FACES for l in t.lines):
        return [], [NO_FACE_GOLD]                    # gold only on edges, seals or an envelope: recorded, not silent
    if all(A.unknown_position(l.label) for l in t.lines if l.surface in FACES):
        return [], [EXCERPT_GOLD]                    # only "x." / "x.1." lines: an excerpt, no crop can be scaled by it
    try:
        im = I.load(f"{tdir}/photos/{p}.jpg")
        found, vf = photo_faces(im, otype)
        faces = {f.name: f for f in found}
    except Exception as e:
        return [], [f"photo load or face split error ({type(e).__name__}): {p}"]
    now = {nm: tuple(f.box) for nm, f in faces.items() if nm in FACES}
    if p in LIST_REMADE:                             # decided on the filter's views: they must be the ones named now
        if now != LIST_REMADE[p]:
            raise ValueError(f"{p}: the lists' sidecar records it remade under the view filter on the views "
                             f"{LIST_REMADE[p]}, but the filter names {now} (rule 4)")
    elif vf is not None and not dropped_whole(p) and (p in SWAPS or any(i == p for i, _ in DROPS)):
        old = {f.name: tuple(f.box) for f in I.segment_faces(im) if f.name in FACES}
        if old != now:                               # the list was made from other views
            raise ValueError(f"{p}: SWAP_FILE / DROP_FILE lists it, but the view filter names other obverse / reverse "
                             f"views than the layout rule the list was made from ({vf['rule'] or 'artefacts out'}): "
                             "remake the list under the filter (rule 4)")
    if p in SWAPS:                                   # the photo shows the reverse on top (I-099)
        exchange_views(faces, p, "SWAP_FILE")
    rows, drops = column_rows(im, faces, t, p, out) if COLUMNS else face_rows(im, faces, t, p, out)
    return rows, drops + [PG_WARN + w for w in PG.builder_warnings(p, PG.gold_faces(t), views=set(faces))] + \
        ([VF_REC + json.dumps({p: vf})] if vf is not None else [])


def exchange_views(faces: dict[str, Any], p: str, lister: str) -> None:
    """Exchange FACES' obverse and reverse views in place (a listed swap: the photo shows the reverse on top, I-099).
    A listed swap whose photo has no obverse/reverse pair cannot apply and stops the build (rule 4); LISTER names the
    list in the message."""
    if not ("obverse" in faces and "reverse" in faces):
        raise ValueError(f"{lister} lists {p}, but its photo has no obverse/reverse pair to exchange")
    faces["obverse"], faces["reverse"] = faces["reverse"], faces["obverse"]


def work_tablet(arg: tuple[str, str, str, str] | tuple[str, str, str, str, str | None]) -> tuple[str, list[dict[str, Any]], list[str]]:
    """(id, rows, drop reasons) of work(ARG): main() records each tablet's reasons under its id (I-402)."""
    return (arg[0], *work(arg))


# Tablets whose photo shows the reverse as the upper view, so the layout rule names the faces the wrong way round:
# one id per line, from scripts/studies/face_swaps.py (IDEAS I-099). Their obverse and reverse crops are exchanged
# before targets are attached, so each crop gets its own face's gold (and its scale from that face's line count).
SWAPS = set(Path(os.environ["SWAP_FILE"]).read_text(encoding="utf-8").split()) if os.environ.get("SWAP_FILE", "") else set()


def read_drops(text: str) -> dict[tuple[str, str], str]:
    """DROP_FILE lines `ID FACE REASON...` -> {(id, face): reason}; FACE `all` lists both faces. A malformed line or
    a face listed twice stops the build (rule 4). FACE is the name after SWAP_FILE's exchange (the face whose gold
    the crop would carry), not segment_faces' own name for the view: a list made from view names (e.g. the
    scale-bar flag) must translate them for swapped tablets (bm_layout_naming.py rule_lists does)."""
    out = {}
    for k, ln in enumerate(text.splitlines(), 1):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        f = ln.split(None, 2)
        if len(f) < 3 or f[1] not in ("obverse", "reverse", "all"):
            raise SystemExit(f"DROP_FILE line {k}: expected `ID obverse|reverse|all REASON`, got {ln!r}")
        for nm in (("obverse", "reverse") if f[1] == "all" else (f[1],)):
            if (f[0], nm) in out:
                raise SystemExit(f"DROP_FILE line {k}: {f[0]} {nm} is listed twice")
            out[(f[0], nm)] = f[2].strip()
    return out


DROPS = read_drops(Path(os.environ["DROP_FILE"]).read_text(encoding="utf-8")) if os.environ.get("DROP_FILE", "") else {}



# A panel override file's drops for the one object being cut (cuneiform.paneloverrides, I-541): empty except inside
# panel_drops(), which scripts/studies/i541_crops.py wraps around an object's column_rows / face_rows call; read
# beside DROP_FILE's DROPS with the same meaning.
PANEL_DROPS: dict[tuple[str, str], str] = {}
_PANEL_ACTIVE: list[bool] = []                      # non-empty inside panel_drops (an empty drop list included)


@contextlib.contextmanager
def panel_drops(drops: Mapping[tuple[str, str], str]) -> Generator[None]:
    """PANEL_DROPS = DROPS (a panel override's {(id, face): reason}) for the calls inside. Nested use, or a face
    DROP_FILE already lists, stops (rule 4: one list decides a face)."""
    if _PANEL_ACTIVE or PANEL_DROPS or set(drops) & set(DROPS):
        raise ValueError("panel_drops: already set, or a face DROP_FILE lists too")
    _PANEL_ACTIVE.append(True)
    PANEL_DROPS.update(drops)
    try:
        yield
    finally:
        PANEL_DROPS.clear()
        _PANEL_ACTIVE.clear()


def drop_reason(p: str, nm: str) -> str:
    """The drop-list reason of face NM of P (DROP_FILE's, else the panel override's)."""
    return DROPS.get((p, nm)) or PANEL_DROPS[(p, nm)]


def list_sidecar(f: str | Path) -> Path:
    """A SWAP_FILE / DROP_FILE's sidecar <stem>.meta.json (swap.txt -> swap.meta.json)."""
    return Path(f).with_name(Path(f).stem + ".meta.json")


def read_list_remade(env: Mapping[str, str] | None = None, version: str | None = None) -> dict[str, Any]:
    """{id: {face: box}} of the listed tablets REMADE under the view filter (IDEAS I-330): the lists were made from the
    layout rule's views, and a listed tablet the filter changes stops the build (work) unless the list's sidecar
    <stem>.meta.json {"view_filter": VERSION, "remade": {id: {"obverse": box, "reverse": box}}, ...} records that its
    lines were decided on the filter's views, and on which. A sidecar under another filter version (or a build
    without the filter) stops; two sidecars that disagree on a tablet stop (rule 4)."""
    env = os.environ if env is None else env
    out: dict[str, Any] = {}
    for name in ("SWAP_FILE", "DROP_FILE"):
        if env.get(name) in (None, "") or not list_sidecar(env[name]).exists():
            continue
        m = ODF.ListSidecar.read(list_sidecar(env[name])).as_dict()
        if m.get("view_filter") != version:
            raise SystemExit(f"{list_sidecar(env[name])}: remade under view filter {m.get('view_filter')!r}, this "
                             f"build runs {version!r} (rule 4)")
        for i, fb in m["remade"].items():
            fb = {k: tuple(v) for k, v in fb.items()}
            if out.setdefault(i, fb) != fb:
                raise SystemExit(f"{i}: the SWAP_FILE and DROP_FILE sidecars record other views (rule 4)")
    return out


LIST_REMADE = read_list_remade(version=VIEW_FILTER)


def list_record() -> dict[str, Any]:
    """drops.json "lists" (IDEAS I-276): the SWAP_FILE and DROP_FILE a build applied, by path, sha1 and size."""
    import hashlib
    out: dict[str, dict[str, Any]] = {}
    for name, n in (("SWAP_FILE", len(SWAPS)), ("DROP_FILE", len(DROPS))):
        f = os.environ.get(name)
        if f not in (None, ""):
            out[name.lower()] = {"path": f, "sha1": hashlib.sha1(Path(f).read_bytes()).hexdigest(),
                                 ("ids" if name == "SWAP_FILE" else "faces"): n}
            if list_sidecar(f).exists():             # the tablets remade under the view filter (read_list_remade)
                out[name.lower()]["sidecar"] = {"path": str(list_sidecar(f)),
                                                "sha1": hashlib.sha1(list_sidecar(f).read_bytes()).hexdigest()}
    return out


def check_listed(raw: list[str], excl: set[str], tx: dict[str, Any]) -> None:
    """Every SWAP_FILE / DROP_FILE id must be a tablet of this build's id list with a text (a typo, or a list made for
    another photo set, stops the build: rule 4). Listed ids that the frozen-set exclusions remove are printed."""
    known = set(raw)
    for name, ids in (("SWAP_FILE", SWAPS), ("DROP_FILE", {i for i, _ in DROPS}), ("list sidecar", set(LIST_REMADE))):
        unmet = sorted(i for i in ids if i not in known or (i not in tx and i not in excl))
        if unmet:
            raise SystemExit(f"{name}: {len(unmet)} ids are not tablets of this build (not in the id list, or no text): "
                             + " ".join(unmet[:10]))
        gone = sorted(i for i in ids if i in excl)
        if gone:
            print(f"{name}: {len(gone)} listed ids are excluded as evaluation tablets or twins:", " ".join(gone[:10]))


class Tally:
    """What main() gathers from work_tablet's results: the rows written, face drops by reason, the ids of failed loads,
    the view filter's records, photo-gold warnings, and each tablet's reasons (I-402: `left`)."""

    def __init__(self, pg_warn: list[Any], left: dict[str, Any]) -> None:
        self.n, self.drops, self.errors, self.vf_rec = 0, Counter(), [], {}
        self.pg_warn, self.left = pg_warn, left

    def add(self, p: str, rows: list[Any], dr: list[Any], f: TextIO) -> None:
        for r in rows:
            f.write(json.dumps(r) + "\n"); self.n += 1
        why = []
        for d in dr:
            if d.startswith(VF_REC):                 # the view filter's record of the tablet, never a drop
                self.vf_rec.update(json.loads(d[len(VF_REC):]))
                continue
            if d.startswith(PG_WARN):                # a warning (photo-matches-gold), never a drop
                self.pg_warn.append(d[len(PG_WARN):]); print(d)
                continue
            if d in ROUTED:                          # the other set's tablet: a tablet record, not a face drop
                why.append(d)
                continue
            if "error" in d:
                self.errors.append(d.rsplit(": ", 1)[1]); d = d.rsplit(": ", 1)[0]
            self.drops[d] += 1
            why.append(d)
        if why:
            self.left[p] = (len(rows), why)
        elif not rows:                               # every left-out tablet has a reason (rule 4, I-402)
            raise ValueError(f"{p}: no sample and no recorded reason (a builder path that drops silently)")


def drops_record(t: Tally, n_ids: int, gold_src: dict[str, Any], untyped: list[Any], td: dict[str, Any]) -> dict[str, Any]:
    """OUT_DIR/drops.json."""
    return {"faces": t.n, "tablets": n_ids, "gold_source": gold_src,
            "museum_key_rule": MUSEUM_KEY_RULE, "columns": COLUMNS,
            "long_bands": LONG_BANDS, "gold_parse": GOLD_PARSE,
            "same_object": LG.SAME_OBJECT if EXCLUSIONS == "training" else FF.get("SAME_OBJECT") or "none",
            **({"leak_guard": LG.stamp()} if EXCLUSIONS == "training" else {}), "pipeline": PIPELINE,
            "lone_column1": LONE_COLUMN1, "dropped": dict(t.drops.most_common()),
            **({"exclusions": EXCLUSIONS} if EXCLUSIONS != "training" else {}),
            **({"dry_run": True} if DRY_RUN else {}),
            **({"lists": list_record()} if list_record() else {}),
            **({"view_filter": {
                "version": VIEW_FILTER, "rule": VF.RULE[VIEW_FILTER],
                "catalogue": OT.types_source(), "no_catalogue_row": untyped,
                "tablets": dict(sorted(t.vf_rec.items()))}}
               if VIEW_FILTER not in (None, "") else {}),
            "error_ids": sorted(t.errors),
            "photo_gold_warnings": t.pg_warn,
            "tablet_drops": td}


def select_ids(tdir: str, excl: set[str], tx: dict[str, Any], maxt: int | None) -> tuple[list[str], list[str], dict[str, Any], list[str]]:
    """(the id list as read, the ids to build, {id: (0, [reason])} of those left out before any work, the museum-number
    photo-gold warnings)."""
    from cuneiform.paths import repo_files as BF         # a benchmark list by its stable path (IDEAS I-287)
    raw = Path(BF.resolve_argument(os.environ.get("IDS_FILE") or f"{tdir}/ids.txt")).read_text(encoding="utf-8").split()
    ids, left = TD.offered(raw, excl, tx)               # an id listed twice made the same sample twice (DT.530 in train_nb1)
    check_listed(raw, excl, tx)
    # I-271 (FINDINGS §86 item 116): a multi-piece museum number on a long text may mean a photo of one piece; warned
    # and recorded in drops.json, never dropped (a confirmed case goes into DROP_FILE, data/derived/fragment_photo_*)
    pg_warn = PG.museum_warnings(ids, tx)
    for w in pg_warn:
        print(f"photo-gold warning: {w}")
    if maxt not in (None, 0):
        left.update({i: (0, [BEYOND_MAX]) for i in ids[maxt:]})
        ids = ids[:maxt]
    return raw, ids, left, pg_warn


def main() -> None:
    tdir, out = sys.argv[1], sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    maxt = int(sys.argv[4]) if len(sys.argv) > 4 else None
    if DRY_RUN and Path(out).name.startswith("faces_"):
        sys.exit(f"DRY_RUN=1 into {out}: a dry run writes no images, so its OUT_DIR may not be named like a face set")
    gold_src = gold_source(tdir)                    # first: an unrecorded converter stops before anything is built
    os.makedirs(f"{out}/faces" if not DRY_RUN else out, exist_ok=True)
    excl = build_exclusions(tdir)
    tx = gold_texts(tdir)
    raw, ids, left, pg_warn = select_ids(tdir, excl, tx, maxt)
    types, untyped = object_types(ids) if VIEW_FILTER not in (None, "") else ({}, [])
    if untyped:
        print(f"view filter: {len(untyped)} P-numbers have no row in the {OT.CATALOGUE_SNAPSHOT} catalogue, read with no "
              f"object type (listed in drops.json): {' '.join(untyped[:10])}")
    jobs = [(i, tx[i], tdir, out, types.get(i)) for i in ids]
    del tx; C.texts.cache_clear()
    t = Tally(pg_warn, left)
    # written to index.jsonl.tmp and renamed at the end: jobs skip a rebuild when index.jsonl exists, so a killed build
    # must not leave one behind that looks finished (a half-built faces_ob1sb held 132 of the 230 OB val tablets)
    with parallel.pool(nw) as pool, open(f"{out}/index.jsonl.tmp", "w", encoding="utf-8") as f:
        for p, rows, dr in pool.imap_unordered(work_tablet, jobs, chunksize=8):
            t.add(p, rows, dr, f)
    td = {**TD.write(out, left), "offered": len(dict.fromkeys(raw))}     # before index.jsonl: a set that looks
    os.replace(f"{out}/index.jsonl.tmp", f"{out}/index.jsonl")          # finished holds its record (I-402)
    ODF.FaceSetDrops.write(Path(f"{out}/drops.json"), drops_record(t, len(ids), gold_src, untyped, td))
    report(t, len(ids), td)


def report(t: Tally, n_ids: int, td: dict[str, Any]) -> None:
    """What main() prints at the end."""
    print("faces", t.n, "from tablets", n_ids)
    print(f"tablets left out {td['left_out']} of {td['offered']} offered ({TABLET_DROPS}):",
          json.dumps(td["left_out_by_first_reason"], ensure_ascii=False))
    if VIEW_FILTER not in (None, ""):
        print(f"view filter {VIEW_FILTER}: {len(t.vf_rec)} tablets changed or with an artefact taken out "
              "(drops.json view_filter)")
    for d, c in t.drops.most_common():
        print(f"  dropped {c:6d}  {d}")
    if t.errors:
        print(f"  {len(t.errors)} tablets failed to load (ids in drops.json), e.g. {' '.join(sorted(t.errors)[:5])}")


if __name__ == "__main__":
    main()
