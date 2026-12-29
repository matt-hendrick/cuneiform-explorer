"""The edge-reading versions and what each reads (IDEAS I-071, I-340, I-361, I-366): the table of surfaces per
period and version (TABLE), the strip rule of each version, and which versions read the same (same_reading,
strips_compatible, canonical_config, which ondisk.RunConfig.canonical uses to compare two reads' configs).

Pure data and functions of it, importing nothing of the package: split from cuneiform.edges (IDEAS I-417, cut C2) so
that the typed records (ondisk), the lowest layer that compares configs, need not import the edge-reading code, which
the recipe and the reader use. cuneiform.edges says how a read applies a version (the period of a read, the strips,
the edge set); its docstring states the rule."""
from __future__ import annotations

from dataclasses import dataclass


VERSIONS = ("v0", "v1", "v2", "v3")


STRIP_RULE = {"v0": "the view filter's fatcross views around its obverse (imaging.edge_strips: left and right beside "
                    "the obverse; top above it, else below the reverse; bottom below it), rotated as I-071 chose "
                    "(left 90, others 0)"}
STRIP_RULE["v1"] = STRIP_RULE["v0"]        # v1 changed the table only
STRIP_RULE["v2"] = (STRIP_RULE["v0"] + "; a view that is a face is no edge (the face-view guard, I-366, "
                    "imaging.face_view: at least .85 as thick as the obverse in the same direction, or a copy of a face "
                    "read, likeness >= .90), applied where strips are cut and where a saved strip meets the faces read")
STRIP_RULE["v3"] = STRIP_RULE["v2"]  # Only the Old Assyrian row changes.
# the edge sets a reader of each version reads: v2 applies its guard to a saved strip at read time (guard_saved), so
# an edge set cut before the guard is read as v2 would have cut it
STRIPS_READ = {"v0": ("v0",), "v1": ("v0", "v1"), "v2": ("v0", "v1", "v2"), "v3": VERSIONS}


class EdgeError(ValueError):
    """An edge-reading input that cannot be read as intended (rule 4): stop, never read on without the edges."""


@dataclass(frozen=True)
class Row:
    surfaces: tuple[str, ...] | None    # None: not measured (no edges read, and the run says so); (): measured, none
    finding: str                        # the finding (or card) that set the row
    why: str


NOT_MEASURED = None
TABLE: dict[str, dict[str, Row]] = {
    "v0": {
        "ur3": Row(("left",), "F-0112",
                   "left +.004 [+.002, +.006] on Ur III val, wrong-tablet control flat; bottom and top -.007 (mostly "
                   "museum numbers), right not tried"),
        "ob": Row(("left", "bottom", "top"), "F-0145",
                  "left + bottom + top +.007 [+.003, +.011] on ob-valv2, +.006 [+.003, +.011] on ob-genres-valv3, "
                  "wrong-tablet control flat; right rejected (strip precision .05)"),
        "mb": Row(NOT_MEASURED, "I-340", "not measured: MB's edges were never read against its gold; until a "
                  "measurement (e.g. at a catch-up first read) MB reads obverse and reverse only"),
        "nb": Row(NOT_MEASURED, "I-340", "not measured: NB's eBL photos rarely show fatcross edge views; until a "
                  "measurement NB reads obverse and reverse only"),
        "na": Row(NOT_MEASURED, "I-340", "not measured: NA's eBL photos rarely show fatcross edge views; until a "
                  "measurement NA reads obverse and reverse only"),
    },
}
TABLE["v1"] = {**TABLE["v0"],
               "mb": Row(("left", "bottom", "top"), "F-0161",
                         "left + bottom + top +.005 [-.000, +.010] on mb-val3v3 (adopt-cheap), wrong-tablet control "
                         "+.0016 (under half the gain), mostly obverse / reverse lines that run onto the bottom and top "
                         "edges; left alone +.0006 with the control rising more than half of it; right -.004"),
               "nb": Row((), "F-0161",
                         "measured, none read: left -.0001, left + bottom + top -.0015 [-.008, +.004], all four -.007 "
                         "on nb-ebl-val (adopt-cheap), with today's strip cut, which takes a face view as an edge on "
                         "some photos (CBS.26, BM.39024, K.12367, ...): a guard against that re-measures NB (I-366)")}
TABLE["v2"] = {**TABLE["v1"],          # v2 (I-366, F-0163): the face-view guard on the strips, and NB's and NA's rows
               "nb": Row(("left", "bottom", "top"), "F-0163",
                         "re-measured with the face-view guard: left + bottom + top +.0016 [-.002, +.006] on nb-ebl-val "
                         "(adopt-cheap; was -.0015 with face views cut as edges), wrong-tablet control +.00004 (under "
                         "half the gain); left alone +.00004 (control +.00001); all four -.004"),
               "na": Row((), "F-0163",
                         "measured, none read: left -.0001, left + bottom + top -.0004 [-.002, +.000], all four -.006 "
                         "on na-val with the face-view guard (adopt-cheap: no arm above 0); few NA photos show edge views "
                         "(strips on 7 of 150 tablets read text into an arm)")}
# I-699 adds only previously unsupported periods. I-472's roster-guarded pilot records its own borrowed surfaces.
for _period in ("lb", "oakk", "ed3", "oa", "ach"):
    TABLE["v2"][_period] = Row(NOT_MEASURED, "I-699",
                               "No edge reading adopted pending validation (I-698). Read obverse and reverse only.")
TABLE["v3"] = {**TABLE["v2"], "oa": Row(
    ("left", "bottom", "top"), "F-0648",
    "Old Assyrian: +85 exact lines and 20 more invented lines on 150 validation tablets (F-0639). "
    "The strip name describes the crop, not a verified physical location.")}
PERIODS = tuple(TABLE[VERSIONS[-1]])


GUARD_UNCHANGED = {"v2": {"ur3-val-readv2": "ur3_val_read_vf0_edges (its 248 tablets hold the set): 0 of 974 strips "
                                            "removed",
                          "ur3-val-readv3": "ur3_val_read_vf0_edges (its 248 tablets hold the set): 0 of 974 strips "
                                            "removed"}}


def same_reading(period: str, a: str | None, b: str | None, set_code: str | None = None) -> bool:
    """A read of PERIOD under edges A reads what one under B reads: the same surfaces (a row not measured and one
    measured as none both read none) and, where it reads some, the same strip rule (a read stamped v0 stands for v1 on
    Ur III, OB, NB and NA; on MB, which v1 reads, it does not). v2 reads NB's edges and its face-view guard changes the
    strips, so a v0 or v1 read stands for v2 only where both read none (NA) or, on Ur III, OB and MB, on a set SET_CODE
    whose strips the guard leaves unchanged (GUARD_UNCHANGED)."""
    if a is None or b is None or a not in TABLE or b not in TABLE or period not in TABLE[a] or period not in TABLE[b]:
        return False                                # (None: a read stamped with no edges version)
    surf = surfaces(period, a)
    if surf != surfaces(period, b):
        return False
    if not surf or STRIP_RULE[a] == STRIP_RULE[b]:
        return True
    lo, hi = sorted((a, b), key=VERSIONS.index)
    return (STRIP_RULE[lo] == STRIP_RULE["v0"] and STRIP_RULE[hi] == STRIP_RULE["v2"]
            and set_code is not None
            and set_code in GUARD_UNCHANGED["v2"])


VARYING = ("version", "finding", "why", "measured", "strips")   # an edges record's fields a newer, equivalent version
#   restates (strips: STRIP_RULE[version]; v2's text names the face-view guard, which on a GUARD_UNCHANGED set reads
#   what v0 reads)
# an edges record's fields that name the set read, not a setting: period_how says which frozen set (or READ_PERIOD)
# gave the period, e.g. "set na-valv2 (exact)". The period is compared as "period", the set as the read's set_code /
# source_run (which a comparison of a version with its base sets apart: trunkchecks.SET_IDENTITY). 2026-12-02 (I-401,
# F-0170): it kept the trunk flow's repro from running on every read of a forward or gold version
SET_NAMING = ("period_how",)


def canonical_config(cfg: dict) -> dict:
    """CFG (a read's config.json) with its edges stamp and record put in the earliest version that reads the same
    for its period (same_reading), the record's restated fields dropped: two reads that differ only in an equivalent
    edges version compare equal (pairjob's and the trunk flow's same-config checks, face_infer's RESUME; 2026-12-01:
    I-317's control was read under v0, its arm under v1, NA's row unchanged). The equivalence is the read's set's
    (CFG's set_code: GUARD_UNCHANGED; 2026-12-02, I-401: I-363's Ur III read under v2 and I-337's under v0 of
    ur3-val-readv3 compared different, as recipe.py check and the catch-up already knew they read the same). The
    record's set-naming fields (SET_NAMING) are dropped always. Anything else is left as it is."""
    out = dict(cfg)
    rec = cfg.get("edges")
    if isinstance(rec, dict):
        rec = out["edges"] = {k: v for k, v in rec.items() if k not in SET_NAMING}
    if not (isinstance(rec, dict) and rec.get("period") and rec.get("version") in TABLE):
        return out
    per, ver, code = rec["period"], rec["version"], cfg.get("set_code")
    first = next((v for v in VERSIONS if v in TABLE and per in TABLE[v] and same_reading(per, v, ver, code)), ver)
    out["edges"] = {**{k: v for k, v in rec.items() if k not in VARYING}, "reads_as": first}
    pipe = cfg.get("pipeline")
    if isinstance(pipe, dict) and isinstance(pipe.get("behaviour"), dict) and pipe["behaviour"].get("edges") in TABLE:
        b = pipe["behaviour"]
        if same_reading(per, b["edges"], ver, code):
            out["pipeline"] = {**pipe, "behaviour": {**b, "edges": first}}
    return out


def strips_compatible(ver: str) -> tuple[str, ...]:
    """The versions whose edge sets VER reads (STRIPS_READ): those with VER's strip rule, and under v2 or v3 the sets cut
    before the face-view guard, which the reader applies to each saved strip (guard_saved)."""
    return STRIPS_READ[ver]


def row(period: str, ver: str) -> Row:
    if ver not in TABLE:
        raise EdgeError(f"edges {ver!r}: no such version (cuneiform.settings.edge_versions.TABLE: {', '.join(TABLE)})")
    if period not in TABLE[ver]:
        raise EdgeError(f"period {period!r} has no row in edges {ver} (cuneiform.settings.edge_versions.TABLE: "
                        f"{', '.join(TABLE[ver])})")
    return TABLE[ver][period]


def surfaces(period: str, ver: str) -> tuple[str, ...]:
    """The edge surfaces a read of PERIOD reads under edges VER: () where the row says not measured."""
    return row(period, ver).surfaces or ()
