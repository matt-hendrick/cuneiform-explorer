"""Forward-looking set versions without the fragment-photo tablets (IDEAS I-275; FINDINGS §86 items 115-116).

I-271 (§86 item 116) found frozen-set tablets whose photo shows only a piece of the text the gold edits (fragment
photos: the Amarna letters EA 14, EA 27 and EA 155 are 34.5% of mb-test2v2's visible gold) and one gold of the wrong
object, and labelled them in benchmark/fragment_photo_v0.tsv (classes fragment_photo and wrong_object). A test already
read is never re-scored without them as a headline: that would be choosing the test after seeing it. Instead each
affected set gets a new version without them, frozen now, before any further read, and used from its next read on:

  mb-test2v3      (test) mb-test2v2 less its 3 fragment photos (P270916 EA 155, P271097 EA 14, P271181 EA 27):
                         the set of the NEXT MB headline read. mb-test2v2 stays as frozen and as read (its single
                         read, §86 item 115, is the MB headline of record until then).
  mb-val3v2       (val)  mb-val3 less P271043 (EA 143: the photo is the VAT corner only)
  ob-genres-valv2 (val)  ob-genres-val less P278220 (Lugalbanda: the photo is the Philadelphia edge pieces only)
  mc-ob-val1v2    (val)  mc-ob-val1 less P247851 (UET 7, 92: the photo is the BM's small fragments)
  A val set's next read of record is read on its new version; its earlier reads stay as read.

mc-ob-test's wrong object (P386350: the gold is a Yahdun-Lim cone inscription, the photo a small 8-line tablet) needs
no new version: the set of mc-ob-test's single read is mc-ob-test1 (benchmark/multicol_splits_v1.json, frozen before
any read), and mc-ob-test1 left P386350 out already (single-column faces). The file records it under "not_needed".

Which tablets: every tablet of the base set that fragment_photo_v0.tsv classes fragment_photo or wrong_object for
that set. The photo-matches-gold check behind that file is cuneiform.fragment_photos `sets` (the photogold
detector: line cover < .5, detector boxes per gold sign < .05 or read / gold < .15 on >= 100 visible gold signs, and
the gold-free signals: a museum number naming several pieces, a gold face with no view), every flagged tablet opened
by eye; re-run on 2026-11-30 on the base sets (and mc-ob-val, mc-ob-test) with the same flags as on 2026-11-29, so it
flags nothing new. The other flagged tablets of these sets were opened and kept: photo_matches (joined pieces
photographed together), reading_failure (a whole photo read badly) and other (non-tablets, layout cases, which have
their own report-apart lists).

No model output chooses a tablet beyond what I-271 opened: the file is derived from the frozen sets and the label
file only (derive()), and freeze refuses to run when a read already carries a new code. The new versions add no
tablet, so eval_pids() and training_exclusions() are those of the sets they come from (the left-out tablets stay out
of training: they are still in their base sets).

v1 (IDEAS I-325, FINDINGS F-0133): the val sets less the tablets the I-315 worst-tablets census proposed and a re-check
of each photo confirmed, by the rule written first in benchmark/reports/census_apart_v0.tsv (gold mostly not on the
photo, no sign legible; post hoc: gold partial, gold empty), frozen 2026-11-30 in benchmark/forward_sets_v1.json:

  ur3-val-readv2  (val)  ur3-val-read less 4      ob-valv2        (val)  ob-val less 2
  ob-genres-valv3 (val)  ob-genres-valv2 less 12  mb-val3v3       (val)  mb-val3v2 less 1 (P271156 kept)
  na-valv2        (val)  na-val less 3            nb-ebl-val: none proposed, no version
  Each is used from its set's next read of record on; ob-genres-valv3 and mb-val3v3 replace I-275's versions, which
  were never read. benchmark/forward_apart_v1.txt (EXCLUDE=) holds every tablet v0 or v1 leaves out.

v2 (IDEAS I-327): the envelope-gold rule, written first in the card and in benchmark/reports/envelope_apart_v0.tsv
(line 1): a tablet leaves when at least half of its visible gold signs lie on an @envelope / @case (or second-object)
section that no photographed view shows. The gold side is computed here (envelope_scan: no model output, no run);
the photo side is recorded per candidate in the label file (the set's photo: one object or two; CDLI's envelope photo
_e: served or not). Applied on 2026-11-30 to every current val set's newest version, it removes NO tablet: each val
candidate's envelope is photographed (P373071, P373079: CDLI _e; P292741: on the set's own photo, beside the tablet).
So the rule froze no versions of its own (`envelope` prints the versions it gives: none). Read test sets are listed,
never changed. (The forward_sets_v2.json below is I-325's v2, which returns tablets; the rule removes none.)

v2 file (IDEAS I-325; owner 2026-11-30): forward versions v2, frozen 2026-12-01 in benchmark/forward_sets_v2.json. v1
left out four tablets as "envelope not photographed" (gold_off_photo: P104659, P122894 of ur3-val-read; P258610,
P414683 of ob-val); CDLI serves an envelope photo _e of each (the envelope rule's label file: shown_cdli_envelope_photo)
and the envelope read is unconditional behaviour (I-329, I-338), so they return. The rule: a tablet v1 left out as
gold_off_photo returns when the envelope rule's label file finds at least half of its gold on an envelope that a photo
shows. Nothing else changes:

  ur3-val-readv3  (val)  ur3-val-read less 2 (P105471, P332421: v1's other two), in place of ur3-val-readv2
  ob-val          (val)  ob-valv2 left out only these two, so ob-val's next read of record is ob-val itself (no new
                         code: a version leaves a tablet out); ob-valv2 is superseded
  Neither superseded version was read (freeze-v2 checks runs/). benchmark/forward_apart_v2.txt (EXCLUDE=) is
  forward_apart_v1.txt less the four. The envelope label file is re-derived as envelope_apart_v1.tsv (the same
  classes; the sets and scope columns of today's sets: the four are in scope again, and stay).

v3 (IDEAS I-367, owner 2026-12-01): gold versions (nb-ebl-valv2: nb-ebl-val's tablets with two gold texts corrected),
frozen 2026-12-02 in benchmark/forward_sets_v3.json by python -m cuneiform.forward_gold_versions, which also checks it
(its own `check`) and measures the change (`effect`).

usage: python -m cuneiform.forward_versions freeze            write benchmark/forward_sets_v0.json and benchmark/fragment_photo_apart_v0.txt
                                         (refuses to overwrite: they are frozen)
       python -m cuneiform.forward_versions freeze-v1         write benchmark/forward_sets_v1.json and benchmark/forward_apart_v1.txt
                                         (refuses to overwrite, or when a read carries a new code)
       python -m cuneiform.forward_versions freeze-v2         write benchmark/forward_sets_v2.json and benchmark/forward_apart_v2.txt
                                         (refuses to overwrite, or when a read carries a new or a superseded code)
       python -m cuneiform.forward_versions envelope-labels   write benchmark/reports/envelope_apart_v1.tsv: envelope_apart_v0.tsv with the
                                         scan's sets and scope columns of today's sets (refuses to overwrite)
       python -m cuneiform.forward_versions prepare CODE      runs/_<CODE>/tablets/<pid>/ for a set's tablets: the input run a read of it
                                         names (its photos and gold are the base set's, prepared already)
       python -m cuneiform.forward_versions check             the frozen files equal derive() / derive_v1(), and the guards read them
       python -m cuneiform.forward_versions envelope          the envelope-gold rule (v2, IDEAS I-327): the gold-side scan of every frozen-set
                                         tablet at the bar, checked against benchmark/reports/envelope_apart_v0.tsv, and
                                         the versions it gives (none on 2026-11-30)
       python -m cuneiform.forward_versions effect            per v1 and v2 version, pooled sign F1 of its base set's read of record on the
                                         previous version's tablets and on its own (a diagnostic of the measurement
                                         change)"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
import csv
import json
import os
import sys
from pathlib import Path

from cuneiform.errors import CheckFailedError, ConfigError, MissingInputError, StaleArtifactError
from cuneiform import evalsets as E, latesets as LS, predstore as PS
from cuneiform.paths import repo_files as AR
from cuneiform.paths.data_root import REPO as ROOT

if TYPE_CHECKING:
    from collections.abc import Iterable

OUT = AR.benchmark_path("forward_sets_v0.json", ROOT, must_exist=False)
APART = AR.benchmark_path("fragment_photo_apart_v0.txt", ROOT, must_exist=False)
LABELS = "fragment_photo_v0.tsv"
CLASSES = ("fragment_photo", "wrong_object")      # the photo does not hold the gold's text
FROZEN = "2026-11-30"
GOLD_LABELS = "set_labels_v3.json"      # the sizes' gold sign counts
# new code -> (base set, when it is used)
FORWARD = {
    "mb-test2v3": ("mb-test2v2", ("the next MB headline read (its single read); mb-test2v2 stays the MB headline of "
                                 "record until then")),
    "mb-val3v2": ("mb-val3", "mb-val3's next read of record on; mb-val3's reads stay as read"),
    "ob-genres-valv2": ("ob-genres-val", "ob-genres-val's next read of record on; its reads stay as read"),
    "mc-ob-val1v2": ("mc-ob-val1", "mc-ob-val1's next read of record on (it has none yet); its reads stay as read"),
}
# affected sets that need no new version: (the set read instead, which already leaves the tablets out, why)
NOT_NEEDED = {
    "mc-ob-test": ("mc-ob-test1", ("its single read is mc-ob-test1 (benchmark/multicol_splits_v1.json, frozen before "
                                  "any read of mc-ob-test), which left the wrong object P386350 out already "
                                  "(single-column faces: a cone)")),
}
# affected sets that get no new version because no read of record will be made on them again
NO_VERSION = {
    "mb-test": "the older MB test: read about 12 times and partly released (I-230); no headline is read on it again",
    "mb-test2": "a subset of mb-test2v2, spent with it (§86 item 115)",
    "mc-ob-val": "v0, kept as the 'with the stele' diagnostic; mc-ob-val1 is the OB multi-column val that is read",
}
CHECK = ("scripts/studies/fragment_photos.py sets (IDEAS I-271, FINDINGS §86 item 116): the photogold detector rule "
         "(line cover < .5, detector boxes per gold sign < .05 or read / gold < .15, on >= 100 visible gold signs) and "
         "the gold-free signals (a museum number naming several pieces, a gold face with no view); every flagged "
         "tablet opened by eye and classed in benchmark/fragment_photo_v0.tsv. Re-run on 2026-11-30 on mb-test2v2, "
         "mb-val3, ob-genres-val, mc-ob-val1, mc-ob-val, mc-ob-test and mc-ob-test1: the same tablets flagged with "
         "the same flags as on 2026-11-29 (mb-test2v2 3 of 40, all fragment photos)")


def labels() -> list[dict[str, Any]]:
    """The rows of benchmark/fragment_photo_v0.tsv (its '#' header line skipped)."""
    with open(AR.benchmark_path(LABELS, ROOT), encoding="utf-8") as f:
        return list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter="\t"))


def gold_signs(ids: Iterable[str], labels: str = GOLD_LABELS) -> dict[str, int]:
    """{"signs", "all_signs"}: visible gold signs on the obverse and reverse, and on every surface, summed over IDS
    (GOLD_LABELS: gold parse v3 on gold revision v1, the labels the sets were read under at the freeze)."""
    lab = json.loads(AR.benchmark_path(labels, ROOT).read_text(encoding="utf-8"))["labels"]
    return {k: sum(lab[p][k] for p in ids) for k in ("signs", "all_signs")}


def derive() -> dict[str, Any]:
    """The forward versions from the frozen base sets and the label file only (no model output, no run)."""
    base = {c: (r, list(ids)) for c, r, ids, _s in E.base_frozen_sets()}
    rows = [r for r in labels() if r["class"] in CLASSES]
    sets, roles, of, left_out, sizes, used = {}, {}, {}, {}, {}, {}
    for code, (b, when) in FORWARD.items():
        role, ids = base[b]
        drop = {r["pid"]: f"{r['class']}: {r['note']}" for r in rows if r["set"] == b}
        if not drop or not set(drop) <= set(ids):
            raise CheckFailedError(reason=f"{code}: the labels name {sorted(drop)} for {b}, which are not all its "
                                          "tablets", check="agreement", ids=tuple(sorted(drop)))
        keep = sorted(p for p in ids if p not in drop)
        sets[code], roles[code], of[code], left_out[code], used[code] = keep, role, b, drop, when
        sizes[code] = {"tablets": [len(ids), len(keep)], **{k: [v, gold_signs(keep)[k]]
                                                             for k, v in gold_signs(ids).items()}}
    affected = {r["set"] for r in rows}
    loose = affected - set(of.values()) - set(NOT_NEEDED) - set(NO_VERSION)
    if loose:
        raise CheckFailedError(reason=f"affected sets with no forward version and no reason: {sorted(loose)}",
                               check="agreement", ids=tuple(sorted(loose)))
    for b, (read_as, _why) in NOT_NEEDED.items():
        hit = {r["pid"] for r in rows if r["set"] == b}
        if not hit or hit & set(base[read_as][1]):
            raise CheckFailedError(reason=f"{b}: {sorted(hit)} are not all outside {read_as}, as NOT_NEEDED says",
                                   check="agreement", ids=tuple(sorted(hit)))
    return {
        "_note": __doc__.split("usage:")[0].strip(),
        "made": {"by": "scripts/data/forward_sets.py", "date": FROZEN, "labels": f"benchmark/{LABELS}",
                 "classes": list(CLASSES), "gold_signs": f"benchmark/{GOLD_LABELS}", "check": CHECK, "findings": "§86 items 115-116; IDEAS I-271, I-275"},
        "of": of, "roles": roles, "used_from": used,
        "sizes": sizes,
        "left_out": left_out,
        "not_needed": {b: {"read_as": read_as, "why": why,
                           "tablets": sorted(r["pid"] for r in rows if r["set"] == b)}
                       for b, (read_as, why) in NOT_NEEDED.items()},
        "no_version": NO_VERSION,
        "sets": sets,
    }


def apart_ids() -> list[str]:
    """Every tablet the label file classes fragment_photo or wrong_object, in any set: an EXCLUDE= list (one id per
    line, no header) that turns a read of a base set into its forward version's numbers (paired_ci.py, by_kind.py)."""
    return sorted({r["pid"] for r in labels() if r["class"] in CLASSES})


def freeze() -> None:
    for f in (OUT, APART):
        if f.exists():
            raise StaleArtifactError(reason="the forward sets are frozen", path=str(f), exists=True)
    runs = _runs()
    if not runs.is_dir():
        raise MissingInputError(subject=str(runs), reason="no runs/ to check that no read carries a new code (rule 4)",
                                path=str(runs))
    read = {c: sorted(d.name for d in AR.run_dirs(runs=runs) if d.name.startswith(f"{c}.") and PS.layout(d) is not None)
            for c in FORWARD}                      # evalsets.set_reads needs the file this writes: the same test
    read = {c: v for c, v in read.items() if v}
    if read:
        raise StaleArtifactError(reason=f"new codes already read ({read}): a set is frozen before its first read",
                                 ids=tuple(read))
    doc = derive()
    AR.benchmark_out(OUT).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    AR.benchmark_out(APART).write_text("\n".join(apart_ids()) + "\n", encoding="utf-8", newline="\n")
    for c, s in doc["sizes"].items():
        print(f"{c}: {s['tablets'][0]} -> {s['tablets'][1]} tablets, visible gold signs {s['all_signs'][0]} -> "
              f"{s['all_signs'][1]} (obverse and reverse {s['signs'][0]} -> {s['signs'][1]}); less "
              + ", ".join(doc["left_out"][c]))


# --- v1 (IDEAS I-325): the val sets less the tablets the worst-tablets census proposed, re-checked by a rule ---------
LABELS_V1 = "census_apart_v0.tsv"
OUT_V1 = AR.benchmark_path("forward_sets_v1.json", ROOT, must_exist=False)
APART_V1 = AR.benchmark_path("forward_apart_v1.txt", ROOT, must_exist=False)
CLASSES_V1 = ("gold_off_photo", "no_sign_legible", "gold_partial", "gold_empty")   # the tablet leaves the version
POST_HOC_V1 = ("gold_partial", "gold_empty")       # classes the census added after seeing the tablets
OTHER_V1 = ("kept", "already_out")                 # stays / left out by v0 already
FROZEN_V1 = "2026-11-30"
GOLD_LABELS_V1 = "set_labels_v4.json"              # the labels the sets are read under at the v1 freeze (same counts)
FILES_BEFORE_V1 = ("forward_sets_v0.json",)        # the versions v1 may build on (evalsets.FORWARD_SETS' first part)
FORWARD_V1 = {
    "ur3-val-readv2": ("ur3-val-read", "ur3-val-read's next read of record on; its reads stay as read"),
    "ob-valv2": ("ob-val", "ob-val's next read of record on; its reads stay as read"),
    "ob-genres-valv3": ("ob-genres-valv2", ("ob-genres-val's next read of record on, in place of ob-genres-valv2 (frozen "
                                          "the same day by I-275, never read); ob-genres-val's reads stay as read")),
    "mb-val3v3": ("mb-val3v2", ("mb-val3's next read of record on, in place of mb-val3v2 (frozen the same day by I-275, "
                               "never read); mb-val3's reads stay as read")),
    "na-valv2": ("na-val", "na-val's next read of record on; its reads stay as read"),
}
NO_VERSION_V1 = {"nb-ebl-val": "the census proposed none of its tablets (nothing to leave out)"}
CHECK_V1 = ("scripts/studies/fragment_photos.py sets (IDEAS I-271, unchanged) re-run on 2026-11-30 over ur3-val-read, "
            "ob-val, ob-genres-val, mb-val3, nb-ebl-val and na-val with each read of record's detector boxes: it flags "
            "1 / 6 / 11 / 5 / 0 / 1 tablets. Every flag but one was opened and classed by I-271 already "
            "(fragment_photo_v0.tsv: none newly a fragment photo); the new one, na-val P422695, is on the census list "
            "(gold_off_photo). It flags none of the nine envelope-gold tablets outside the census sample (P117677, "
            "P120968, P247923, P249601, P257359, P373071, P424207, P262077, P373079): the detector rule measures the "
            "tablet's obverse and reverse, whose lines the photo holds, and envelope surfaces are no face it checks. "
            "So the check adds no tablet; envelope gold stays a known gold-side stratum of OB val and ob-genres-val. "
            "P366016 (a cone; 'gold may merge two exemplars'): flagged, classed 'other' by I-271, opened again: one "
            "whole cone, head and shaft inscribed, not a fragment photo; it stays. So v1 holds the census's worst-40 "
            "proposals only: by the census's own envelope counts (F-0133) P373071 (ob-val, 145 of 242 gold signs on the "
            "envelope) and P373079 (ob-genres-val, 241 of 460) would meet gold_off_photo's half, like P258610 and "
            "P414683, but the owner's gate for them is this check, which cannot see envelopes, so they stay (a later "
            "version, by a rule on envelope gold, is the owner's call); likewise P229025 (ob-genres-val, 5 gold signs, "
            "5x as many boxes) meets the post-hoc gold_partial bar but was never proposed and stays")
NOTE_V1 = ("Forward versions v1 (IDEAS I-325; FINDINGS F-0133; scripts/data/forward_sets.py): each val set less the "
           "tablets the I-315 worst-tablets census proposed for removal and a re-check of each photo confirmed by the "
           "rule in benchmark/reports/census_apart_v0.tsv (written before the re-check): the gold mostly not on the "
           "photo or no sign legible (pre-registered in I-315's cause rule), the gold partial or empty (post hoc: the "
           "census added both classes after seeing the tablets; proposals for the owner). Frozen 2026-11-30 before any "
           "read of them; each is used from its set's next read of record on, and no read is ever re-scored without "
           "these tablets. ob-genres-valv3 and mb-val3v3 build on I-275's ob-genres-valv2 and mb-val3v2 (v0), which "
           "they replace before either was read. A measurement change, not a reading gain. They add no tablet, so the "
           "left-out tablets stay out of training (still in their base sets).")


def labels_v1() -> list[dict[str, Any]]:
    """The rows of benchmark/reports/census_apart_v0.tsv (its '#' rule line skipped), checked: known classes, one row
    per (set, pid)."""
    with open(AR.benchmark_path(LABELS_V1, ROOT), encoding="utf-8") as f:
        rows = list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter="\t"))
    bad = [r["pid"] for r in rows if r["class"] not in CLASSES_V1 + OTHER_V1]
    if bad or len({(r["set"], r["pid"]) for r in rows}) != len(rows):
        raise ConfigError(subject=str(LABELS_V1), reason=f"unknown classes {bad} or a tablet twice", ids=tuple(bad))
    return rows


def rule_v1() -> str:
    """The rule line of the label file (written before the re-check)."""
    with open(AR.benchmark_path(LABELS_V1, ROOT), encoding="utf-8") as f:
        return f.readline().lstrip("# ").strip()


def _sets_before_v1() -> dict[str, tuple[str, list[str]]]:
    """{code: (role, ids)}: the base frozen sets and the versions v1 may build on (v0)."""
    base = {c: (r, list(ids)) for c, r, ids, _s in E.base_frozen_sets()}
    for c, r, ids, _s in E.forward_sets(base, files=FILES_BEFORE_V1):
        base[c] = (r, list(ids))
    return base


def derive_v1() -> dict[str, Any]:
    """The v1 versions from the frozen sets, v0 and the census label file only (no model output, no run)."""
    base = _sets_before_v1()
    rows = labels_v1()
    sets, roles, of, left_out, kept, sizes, used = {}, {}, {}, {}, {}, {}, {}
    roots = {}
    for code, (b, when) in FORWARD_V1.items():
        role, ids = base[b]
        root = E.forward_chain(b)[-1]
        roots[code] = root
        mine = [r for r in rows if r["set"] == root]
        drop = {r["pid"]: f"{r['class']} ({r['when']}): {r['recheck']}" for r in mine if r["class"] in CLASSES_V1}
        if not drop or not set(drop) <= set(ids):
            raise CheckFailedError(reason=f"{code}: the labels drop {sorted(drop)} from {b}, which are not all its "
                                          "tablets", check="agreement", ids=tuple(sorted(drop)))
        out_before = [r["pid"] for r in mine if r["class"] == "already_out"]
        if any(p in ids or p not in base[root][1] for p in out_before):
            raise CheckFailedError(reason=f"{code}: {out_before} are labelled already_out but are in {b} or not in "
                                          f"{root}", check="agreement", ids=tuple(out_before))
        stay = {r["pid"]: r["recheck"] for r in mine if r["class"] == "kept"}
        if not set(stay) <= set(ids):
            raise CheckFailedError(reason=f"{code}: kept tablets {sorted(stay)} are not all in {b}", check="agreement",
                                   ids=tuple(sorted(stay)))
        keep = sorted(p for p in ids if p not in drop)
        sets[code], roles[code], of[code], left_out[code], used[code] = keep, role, b, drop, when
        kept[code] = stay
        g_ids, g_keep, g_root = (gold_signs(x, GOLD_LABELS_V1) for x in (ids, keep, base[root][1]))
        sizes[code] = {"tablets": [len(ids), len(keep)], **{k: [g_ids[k], g_keep[k]] for k in g_ids},
                       "from_base_set": {"set": root, "tablets": [len(base[root][1]), len(keep)],
                                         "all_signs": [g_root["all_signs"], g_keep["all_signs"]]}}
    affected = {r["set"] for r in rows if r["class"] in CLASSES_V1}
    loose = affected - set(roots.values())
    if loose or set(NO_VERSION_V1) & affected:
        raise CheckFailedError(reason=f"sets with tablets to leave out and no v1 version: "
                                      f"{sorted(loose | (set(NO_VERSION_V1) & affected))}", check="agreement",
                               ids=tuple(sorted(loose | (set(NO_VERSION_V1) & affected))))
    return {
        "_note": NOTE_V1,
        "made": {"by": "scripts/data/forward_sets.py freeze-v1", "date": FROZEN_V1, "labels": f"benchmark/{LABELS_V1}",
                 "rule": rule_v1(), "classes": list(CLASSES_V1), "post_hoc": list(POST_HOC_V1),
                 "builds_on": [f"benchmark/{f}" for f in FILES_BEFORE_V1], "gold_signs": f"benchmark/{GOLD_LABELS_V1}",
                 "check": CHECK_V1, "findings": "F-0133; IDEAS I-315, I-325"},
        "of": of, "roles": roles, "used_from": used, "base_sets": roots,
        "sizes": sizes,
        "left_out": left_out,
        "kept": kept,
        "no_version": NO_VERSION_V1,
        "sets": sets,
    }


def apart_ids_v1() -> list[str]:
    """Every tablet a forward version of v0 or v1 leaves out (an EXCLUDE= list: a read of a base set paired with its
    newest version; v0's fragment photos and wrong object included)."""
    return sorted(set(apart_ids()) | {r["pid"] for r in labels_v1() if r["class"] in CLASSES_V1})


def _runs() -> Path:
    """The runs root: RUNS_DIR, else the data checkout's runs/ (its runs are found by name in its layout, AR.run_dir)."""
    return Path(os.environ["RUNS_DIR"]) if os.environ.get("RUNS_DIR", "") else AR.runs_root(E.data_dir().parent)


def read_code(run: str) -> str:
    """The set code a run name carries: its first dotted part less a view-selection suffix (-sel, -seld: na-val-seld.*
    reads na-val, as evalsets.frozen_set_of_run reads it)."""
    head = run.split(".", 1)[0]
    for suf in ("-seld", "-sel"):
        if head.endswith(suf):
            return head[: -len(suf)]
    return head


def freeze_v1() -> None:
    for f in (OUT_V1, APART_V1):
        if f.exists():
            raise StaleArtifactError(reason="the v1 forward sets are frozen", path=str(f), exists=True)
    runs = _runs()
    if not runs.is_dir():
        raise MissingInputError(subject=str(runs), reason="no runs/ to check that no read carries a new code (rule 4)",
                                path=str(runs))
    read = {c: sorted(d.name for d in AR.run_dirs(runs=runs) if read_code(d.name) == c and PS.layout(d) is not None)
            for c in FORWARD_V1}
    read = {c: v for c, v in read.items() if v}
    if read:
        raise StaleArtifactError(reason=f"new codes already read ({read}): a set is frozen before its first read",
                                 ids=tuple(read))
    doc = derive_v1()
    AR.benchmark_out(OUT_V1).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    AR.benchmark_out(APART_V1).write_text("\n".join(apart_ids_v1()) + "\n", encoding="utf-8", newline="\n")
    for c, s in doc["sizes"].items():
        print(f"{c}: {doc['of'][c]} {s['tablets'][0]} -> {s['tablets'][1]} tablets, visible gold signs "
              f"{s['all_signs'][0]} -> {s['all_signs'][1]}; less " + ", ".join(doc["left_out"][c]))


# --- v2 (IDEAS I-327): the envelope-gold rule -----------------------------------------------------------------------
LABELS_V2_V0 = "envelope_apart_v0.tsv"            # as written on 2026-11-30: the rule, the photo records, the classes
LABELS_V2 = "envelope_apart_v1.tsv"               # v0 with the sets and scope of today's sets (envelope-labels, I-325 v2)
BAR_V2 = 0.5                                       # the census / I-325 bar: at least half of the visible gold signs
LEAVE_V2 = ("off_photo",)                          # no photographed view shows the other object: the tablet leaves
STAY_V2 = ("shown_set_photo", "shown_cdli_envelope_photo")   # photographed: on the set's photo, or in CDLI's _e photo
SCOPE_VAL, SCOPE_TEST, SCOPE_OTHER = "val (applied)", "test (listed)", "val, no read of record (listed)"
SCOPE_OUT = "val, out of its newest version already"
NO_GOLD_V2 = {"P406443": "no gold file (scripts/data/set_labels.py NO_GOLD)"}   # frozen-set ids the scan cannot count


def off_object_signs(text: str, pid: str) -> tuple[int, int, dict[str, int]]:
    """(off-object signs, all visible signs, {surface: visible signs}) of one gold under the rule's gold side: the
    signs on surfaces the parse names "envelope ..." (after @envelope or @case until @tablet: the envelope's faces,
    edges and seals). A gold of an envelope alone is read by the parse as the object's own faces (no such signs).
    A second object in the same gold (a later @object / @tablet / @bulla line) stops: no frozen-set gold has one
    (2026-11-30), so the rule has no reading of it yet (rule 4)."""
    import re
    from cuneiform import atf as A
    objs = re.findall(r"^@(object\b.*|tablet\b.*|bulla\b.*|prism\b.*|cone\b.*)$", text, re.M)
    if len(objs) > 1:
        raise ConfigError(reason=f"{pid}: the gold names {len(objs)} objects ({objs}): the envelope rule has no "
                                 "reading of a second object yet", ids=(pid,))
    by: dict[str, int] = {}
    for ln in A.parse(text, pid).lines:
        by[ln.surface] = by.get(ln.surface, 0) + sum(1 for z in ln.signs if z.visible and z.reading != "x")
    return sum(v for k, v in by.items() if k.startswith("envelope")), sum(by.values()), by


def val_scope() -> list[str]:
    """The current val sets: every set the reads of record give role val, each at its newest version (a set that
    names a next_version is represented by that version)."""
    from cuneiform import records as RC
    recs = RC.records()
    val = [c for c, e in recs.items() if e.get("role") == "val"]
    return sorted(c for c in val if (nv := RC.next_version(c)) is None or not nv)


def envelope_scan() -> list[dict[str, Any]]:
    """Every frozen-set tablet whose off-object signs reach the bar, from the gold only (no model output, no run):
    pid, the frozen sets that hold it, off-object and visible signs, the share, the envelope surfaces and the scope
    (val (applied): in a current val set's newest version; out of it already (an earlier version left it out); test
    (listed); a val set with no read of record (listed)).
    A frozen set none of whose tablets has a gold file on this data root is not prepared here (frozen, its gold still
    in its set file or the corpus until its prepare step writes data/gold, e.g. mc-ob-val2 and nb-cdli-test2 on
    2026-12-02, IDEAS I-395): it is left out and named on stderr (latesets.unprepared); once prepared, it is scanned like
    the rest, and tests/leakage/test_forward_sets_v2.py checks the label file against the scan again. A tablet missing its gold
    in a set that is prepared stops (rule 4)."""
    from cuneiform import records as RC
    sets_of: dict[str, list[str]] = {}
    role = {}
    for c, r, ids, _s in E.frozen_sets():
        role[c] = r
        for p in ids:
            sets_of.setdefault(p, []).append(c)
    scope = set(val_scope())
    val_recs = {c for c, e in RC.records().items() if e.get("role") == "val"}
    gold = E.data_dir() / "gold"
    apart = LS.unprepared(E.frozen_sets(), gold, NO_GOLD_V2, "envelope scan")
    rows = []
    for p in sorted(sets_of):
        f = gold / f"{p}.atf"
        if not f.exists():
            if p in NO_GOLD_V2 or all(c in apart for c in sets_of[p]):
                continue
            raise MissingInputError(subject=str(p), reason=f"no gold at {f} and not in NO_GOLD_V2 (rule 4)",
                                    path=str(f), ids=(p,))
        off, tot, by = off_object_signs(f.read_text(encoding="utf-8", errors="replace"), p)
        if not tot or off < BAR_V2 * tot:
            continue
        held = sets_of[p]
        sc = (SCOPE_VAL if scope & set(held) else SCOPE_OUT if val_recs & set(held)
              else SCOPE_TEST if any(role[c] == "test" for c in held) else SCOPE_OTHER)
        rows.append({"pid": p, "sets": ",".join(held), "scope": sc, "off_signs": str(off), "visible_signs": str(tot),
                     "share": f"{off / tot:.3f}",
                     "envelope_surfaces": "; ".join(f"{k} {v}" for k, v in by.items() if k.startswith("envelope"))})
    return rows


def labels_v2(name: str = LABELS_V2) -> list[dict[str, Any]]:
    """The rows of an envelope label file (default LABELS_V2, benchmark/reports/envelope_apart_v1.tsv; its '#' rule
    line skipped), checked: known classes, one row per tablet."""
    with open(AR.benchmark_path(name, ROOT), encoding="utf-8") as f:
        rows = list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter="\t"))
    bad = [r["pid"] for r in rows if r["class"] not in LEAVE_V2 + STAY_V2]
    if bad or len({r["pid"] for r in rows}) != len(rows):
        raise ConfigError(subject=str(name), reason=f"unknown classes {bad} or a tablet twice", ids=tuple(bad))
    return rows


GOLD_COLS_V2 = ("off_signs", "visible_signs", "share", "envelope_surfaces")   # the gold side: fixed by the golds
SET_COLS_V2 = ("sets", "scope")                         # follow the frozen sets and the reads of record
TITLE_V1 = ("Envelope-gold labels v1: envelope_apart_v0.tsv with its sets and scope columns recomputed by "
            "scripts/data/forward_sets.py envelope-labels after I-325's forward versions v2 (2026-12-01: P104659, "
            "P122894, P258610 and P414683 are back in ur3-val-readv3 and ob-val, so in scope); every class, photo "
            "record, gold count and the rule are v0's.")


def envelope_labels() -> list[dict[str, Any]]:
    """The rows of envelope_apart_v1.tsv: v0's rows with the scan's sets and scope of today's sets; a row whose scope
    moves gets a note saying so. The tablets, gold columns, photo records and classes must be v0's (anything else
    stops: a gold changed, or a tablet joined or left the bar: a new rule application, not a relabelling)."""
    scan = {r["pid"]: r for r in envelope_scan()}
    rows = labels_v2(LABELS_V2_V0)
    if {r["pid"] for r in rows} != set(scan):
        raise StaleArtifactError(reason=f"{LABELS_V2_V0} and envelope_scan() name different tablets: not a relabelling",
                                 path=str(LABELS_V2_V0))
    out = []
    for r in rows:
        s = scan[r["pid"]]
        if any(r[k] != s[k] for k in GOLD_COLS_V2):
            raise StaleArtifactError(subject=str(r['pid']), reason="its gold columns are not v0's: a gold changed "
                                                                   "(rule 4)", ids=(r["pid"],))
        new = {**r, **{k: s[k] for k in SET_COLS_V2}}
        if new["scope"] != r["scope"]:
            new["note"] = (f"{r['note']}; scope '{r['scope']}' -> '{new['scope']}' on 2026-12-01: I-325's forward "
                           "versions v2 (benchmark/sets/forward_sets_v2.json) return it, and by this rule it stays")
        out.append(new)
    return out


def write_envelope_labels() -> None:
    dst = AR.benchmark_out(LABELS_V2, ROOT)
    if dst.exists():
        raise StaleArtifactError(reason="it is frozen", path=str(dst), exists=True)
    first = AR.benchmark_path(LABELS_V2_V0, ROOT).read_text(encoding="utf-8").splitlines()[0]
    rows = envelope_labels()
    cols = list(rows[0])
    lines = ["# " + TITLE_V1 + " " + first.lstrip("# ").split(". ", 1)[1], "\t".join(cols)]
    dst.write_text("\n".join(lines + ["\t".join(r[c] for c in cols) for r in rows]) + "\n", encoding="utf-8",
                   newline="\n")
    for r0, r1 in zip(labels_v2(LABELS_V2_V0), rows):
        if any(r0[k] != r1[k] for k in SET_COLS_V2):
            print(f"{r1['pid']}: {r0['sets']} / {r0['scope']} -> {r1['sets']} / {r1['scope']}")


def derive_v2() -> dict[str, Any]:
    """What the envelope rule gives: the label file's gold columns must equal envelope_scan() (every tablet at the bar
    labelled, nothing else), and the versions are each current val set (newest version) less its off_photo tablets.
    {"versions": {set: [left out]}, "listed": {scope: {pid: class}}}."""
    scan = {r["pid"]: r for r in envelope_scan()}
    rows = labels_v2()
    lab = {r["pid"]: r for r in rows}
    if set(lab) != set(scan):
        raise StaleArtifactError(reason=f"{LABELS_V2} labels {sorted(set(lab) - set(scan))} not at the bar and "
                                        f"misses {sorted(set(scan) - set(lab))}", path=str(LABELS_V2),
                                 ids=tuple(sorted(set(lab) ^ set(scan))))
    keys = ("sets", "scope", "off_signs", "visible_signs", "share", "envelope_surfaces")
    diff = [p for p in scan if any(lab[p][k] != scan[p][k] for k in keys)]
    if diff:
        raise StaleArtifactError(reason=f"{LABELS_V2}: the gold columns of {diff} are not what envelope_scan() "
                                        "gives", path=str(LABELS_V2), ids=tuple(diff))
    fs = {c: set(ids) for c, _r, ids, _s in E.frozen_sets()}
    versions = {}
    for code in val_scope():
        out = sorted(p for p in fs[code] if p in lab and lab[p]["class"] in LEAVE_V2)
        if out:
            versions[code] = out
    listed: dict[str, dict[str, str]] = {}
    for r in rows:
        if r["scope"] != SCOPE_VAL:
            listed.setdefault(r["scope"], {})[r["pid"]] = r["class"]
    return {"versions": versions, "listed": listed}


def envelope() -> None:
    doc = derive_v2()
    print(f"envelope rule ({LABELS_V2}): {len(labels_v2())} frozen-set tablets at the bar; val sets in scope: "
          + ", ".join(val_scope()))
    for r in labels_v2():
        print(f"  {r['pid']} {r['off_signs']:>4}/{r['visible_signs']:<4} {r['share']} {r['class']:26s} {r['scope']:32s}"
              f" {r['sets']}")
    print("versions it gives: " + ("; ".join(f"{c} less {', '.join(v)}" for c, v in doc["versions"].items())
                                   or "none (no val tablet leaves; the rule freezes no version)"))
    for sc, d in doc["listed"].items():
        lv = sorted(p for p, c in d.items() if c in LEAVE_V2)
        print(f"{sc}: would leave {', '.join(lv) or 'none'} (never applied)")


# --- forward versions v2 (IDEAS I-325, owner 2026-11-30): the four envelope tablets return --------------------------
# (FV2: the file benchmark/sets/forward_sets_v2.json; the "v2" names above are I-327's envelope rule, which froze none)
OUT_FV2 = AR.benchmark_path("forward_sets_v2.json", ROOT, must_exist=False)
APART_FV2 = AR.benchmark_path("forward_apart_v2.txt", ROOT, must_exist=False)
FROZEN_FV2 = "2026-12-01"
FILES_BEFORE_FV2 = ("forward_sets_v0.json", "forward_sets_v1.json")   # the versions v2 builds on
GOLD_LABELS_FV2 = "set_labels_v5.json"            # the labels the sets are read under at the v2 freeze (same counts)
RETURN_CLASS_FV2 = "gold_off_photo"               # v1's class for "the gold mostly not on the photo"
RULE_FV2 = ("A tablet a v1 forward version left out as gold_off_photo (benchmark/reports/census_apart_v0.tsv) returns "
            "when the envelope-gold rule's label file (benchmark/reports/envelope_apart_v0.tsv, IDEAS I-327) has it at "
            "the bar (at least half of its visible gold on an envelope) and photographed (shown_set_photo or "
            "shown_cdli_envelope_photo): its off-photo gold is the envelope, and the envelope is photographed and read "
            "(the envelope read is unconditional behaviour since I-329 / I-338). Owner's decision 2026-11-30 (IDEAS "
            "I-325), made before any read of a v1 version; nothing else changes.")
# the v1 version each returned tablet's set had -> its v2 set: a new version, or the base set itself when every tablet
# the v1 version left out returns (a version must leave a tablet out: evalsets.forward_sets)
FORWARD_FV2 = {
    "ur3-val-readv3": ("ur3-val-read", ("ur3-val-read's next read of record on, in place of ur3-val-readv2 (frozen "
                                       "2026-11-30 by I-325's v1, never read); ur3-val-read's reads stay as read")),
}
SUPERSEDED_FV2 = {"ur3-val-readv2": "ur3-val-readv3", "ob-valv2": "ob-val"}
NOTE_FV2 = ("Forward versions v2 (IDEAS I-325, owner 2026-11-30; scripts/data/forward_sets.py freeze-v2): the four "
            "tablets v1 left out as 'envelope not photographed' (gold_off_photo: P104659 and P122894 of ur3-val-read, "
            "P258610 and P414683 of ob-val) return, because CDLI serves a photo of each envelope (_e; the envelope "
            "rule's label file, IDEAS I-327) and the envelope read is unconditional (I-329, I-338). ur3-val-readv3 is "
            "ur3-val-read less v1's other two (P105471, P332421) and replaces ur3-val-readv2; ob-valv2 left out only "
            "these two, so ob-val's next read of record is made on ob-val itself and ob-valv2 is superseded (no new "
            "code: a version leaves a tablet out). Frozen 2026-12-01 before any read of the superseded versions or "
            "of the new one; no read is re-scored. A measurement change, not a reading gain.")


def returned_fv2() -> dict[str, dict[str, str]]:
    """{v1 version: {pid: why}}: the tablets the rule returns, from the v1 file and the two label files only."""
    fwd1 = json.loads(OUT_V1.read_text(encoding="utf-8"))
    cls1 = {(r["set"], r["pid"]): r["class"] for r in labels_v1()}
    env = {r["pid"]: r for r in labels_v2(LABELS_V2_V0)}
    out: dict[str, dict[str, str]] = {}
    for code, drop in fwd1["left_out"].items():
        root = fwd1["base_sets"][code]
        for p in sorted(drop):
            e = env.get(p)
            if cls1.get((root, p)) == RETURN_CLASS_FV2 and e is not None and e["class"] in STAY_V2:
                out.setdefault(code, {})[p] = (f"{RETURN_CLASS_FV2} in v1; envelope rule: {e['off_signs']} of "
                                               f"{e['visible_signs']} visible gold signs on the envelope "
                                               f"({e['envelope_surfaces']}), {e['class']} (CDLI _e: "
                                               f"{e['cdli_envelope_photo']})")
    return out


def derive_fv2() -> dict[str, Any]:
    """The v2 versions from the frozen sets, v0, v1 and the two label files only (no model output, no run)."""
    fwd1 = json.loads(OUT_V1.read_text(encoding="utf-8"))
    base = {c: (r, list(ids)) for c, r, ids, _s in E.base_frozen_sets()}
    for c, r, ids, _s in E.forward_sets(base, files=FILES_BEFORE_FV2):
        base[c] = (r, list(ids))
    back = returned_fv2()
    if set(back) != set(SUPERSEDED_FV2):
        raise CheckFailedError(reason=f"the rule returns tablets of {sorted(back)}, SUPERSEDED_FV2 names "
                                      f"{sorted(SUPERSEDED_FV2)}", check="agreement",
                               ids=tuple(sorted(set(back) ^ set(SUPERSEDED_FV2))))
    sets, roles, of, left_out, sizes, used, roots, superseded = {}, {}, {}, {}, {}, {}, {}, {}
    for old, new in SUPERSEDED_FV2.items():
        root = fwd1["base_sets"][old]
        still = {p: why for p, why in fwd1["left_out"][old].items() if p not in back[old]}
        if fwd1["of"][old] != root:
            raise ConfigError(reason=f"{old} is not a version of its base set {root}: v2 has no rule for a chain yet",
                              ids=(old,))
        g_root, g_old = gold_signs(base[root][1], GOLD_LABELS_FV2), gold_signs(base[old][1], GOLD_LABELS_FV2)
        if not still:
            if new != root:
                raise CheckFailedError(reason=f"{old}: every tablet returns, so its v2 set is {root}, not {new}",
                                       check="agreement", ids=(old,))
            superseded[old] = {"by": root, "returned": back[old],
                               "why": "every tablet it left out returns: the next read of record is made on the base "
                                      "set itself",
                               "tablets": [len(base[old][1]), len(base[root][1])],
                               "all_signs": [g_old["all_signs"], g_root["all_signs"]]}
            continue
        b, when = FORWARD_FV2[new]
        if b != root:
            raise CheckFailedError(reason=f"{new}: FORWARD_FV2 names base {b}, {old}'s base set is {root}",
                                   check="agreement", ids=(new,))
        keep = sorted(p for p in base[root][1] if p not in still)
        g_keep = gold_signs(keep, GOLD_LABELS_FV2)
        sets[new], roles[new], of[new], left_out[new], used[new], roots[new] = keep, base[root][0], root, still, when, root
        sizes[new] = {"tablets": [len(base[root][1]), len(keep)], **{k: [g_root[k], g_keep[k]] for k in g_root},
                      "from_v1": {"set": old, "tablets": [len(base[old][1]), len(keep)],
                                  "all_signs": [g_old["all_signs"], g_keep["all_signs"]]}}
        superseded[old] = {"by": new, "returned": back[old], "why": "the tablets returned, the rest still left out",
                           "tablets": [len(base[old][1]), len(keep)], "all_signs": [g_old["all_signs"],
                                                                                    g_keep["all_signs"]]}
    if set(sets) != set(FORWARD_FV2):
        raise CheckFailedError(reason=f"v2 versions {sorted(sets)}, FORWARD_FV2 names {sorted(FORWARD_FV2)}",
                               check="agreement", ids=tuple(sorted(set(sets) ^ set(FORWARD_FV2))))
    return {
        "_note": NOTE_FV2,
        "made": {"by": "scripts/data/forward_sets.py freeze-v2", "date": FROZEN_FV2, "rule": RULE_FV2,
                 "labels": [f"benchmark/{LABELS_V1}", f"benchmark/{LABELS_V2_V0}"],
                 "builds_on": [f"benchmark/{f}" for f in FILES_BEFORE_FV2], "gold_signs": f"benchmark/{GOLD_LABELS_FV2}",
                 "decided": "owner 2026-11-30 (IDEAS I-325)", "findings": "F-0133; IDEAS I-325, I-327, I-329"},
        "of": of, "roles": roles, "used_from": used, "base_sets": roots,
        "sizes": sizes,
        "left_out": left_out,
        "superseded": superseded,
        "sets": sets,
    }


def apart_ids_fv2() -> list[str]:
    """Every tablet the newest forward versions leave out (v0's and v1's less the tablets v2 returns): an EXCLUDE= list
    that gives a base set's read its newest version's numbers."""
    back = {p for d in returned_fv2().values() for p in d}
    return sorted(set(apart_ids_v1()) - back)


def freeze_fv2() -> None:
    for f in (OUT_FV2, APART_FV2):
        if f.exists():
            raise StaleArtifactError(reason="the v2 forward sets are frozen", path=str(f), exists=True)
    runs = _runs()
    if not runs.is_dir():
        raise MissingInputError(subject=str(runs), reason="no runs/ to check that no read carries a new or a "
                                                          "superseded code (rule 4)", path=str(runs))
    codes = set(FORWARD_FV2) | {c for c in SUPERSEDED_FV2 if c in E.FORWARD_OF}
    read = {c: sorted(d.name for d in AR.run_dirs(runs=runs) if read_code(d.name) == c and PS.layout(d) is not None)
            for c in sorted(codes)}
    read = {c: v for c, v in read.items() if v}
    if read:
        raise StaleArtifactError(reason=f"codes already read ({read}): v2 supersedes a version only before its first "
                                        "read; a read version stays, and a change is a new version", ids=tuple(read))
    doc = derive_fv2()
    AR.benchmark_out(OUT_FV2).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    AR.benchmark_out(APART_FV2).write_text("\n".join(apart_ids_fv2()) + "\n", encoding="utf-8", newline="\n")
    for old, s in doc["superseded"].items():
        print(f"{old} -> {s['by']}: {s['tablets'][0]} -> {s['tablets'][1]} tablets, visible gold signs "
              f"{s['all_signs'][0]} -> {s['all_signs'][1]}; returns " + ", ".join(s["returned"]))


def prepare(code: str) -> None:
    ids = next((ids for c, _r, ids, _s in E.frozen_sets() if c == code), None)
    if ids is None or code not in E.FORWARD_OF:
        raise ConfigError(reason=f"{code}: not a forward set ({', '.join(E.FORWARD_OF)})", ids=(code,))
    src = AR.run_dir(f"_{code}", runs=_runs()) / "tablets"
    miss = [p for p in ids if not (E.data_dir() / "gold" / f"{p}.atf").exists()]
    if miss:
        raise MissingInputError(reason=f"gold missing for {len(miss)} tablets (e.g. {miss[:3]}): prepare the base set "
                                       f"{E.forward_root(code)} first", ids=tuple(miss))
    if src.exists():
        if {d.name for d in src.iterdir()} != set(ids):
            raise StaleArtifactError(reason=f"not {code}'s list", path=str(src), exists=True,
                                     text=f"{src} exists and is not {code}'s list")
        print(f"{src} exists ({len(ids)} tablets)")
        return
    for p in ids:
        (src / p).mkdir(parents=True)
    print(f"{src}: {len(ids)} tablets")


def check() -> None:
    fs = {c: (r, set(ids)) for c, r, ids, _s in E.frozen_sets()}
    for out, new, apart, want, name in ((OUT, derive(), APART, apart_ids(), "derive()"),
                                        (OUT_V1, derive_v1(), APART_V1, apart_ids_v1(), "derive_v1()"),
                                        (OUT_FV2, derive_fv2(), APART_FV2, apart_ids_fv2(), "derive_fv2()")):
        doc = json.loads(out.read_text(encoding="utf-8"))
        if {k: v for k, v in doc.items() if k != "_note"} != {k: v for k, v in new.items() if k != "_note"}:
            raise StaleArtifactError(reason=f"{out} is not what {name} gives from the frozen sets and its label file",
                                     path=str(out))
        if E.id_list(apart) != want:
            raise StaleArtifactError(reason=f"{apart} is not the tablets its label files leave out", path=str(apart))
        for c, b in doc["of"].items():
            if not (E.FORWARD_OF.get(c) == b and fs[c] == (fs[b][0], set(doc["sets"][c])) and fs[c][1] < fs[b][1]):
                raise CheckFailedError(reason=f"{c}: evalsets does not register it as {out.name} says ({b} less its "
                                              "list, with its role)", check="agreement", ids=(c,))
        print(f"check {out.name}: " + "; ".join(f"{c} = {b} less {len(doc['left_out'][c])}" for c, b in doc["of"].items()))


def effect() -> None:
    """Per v1 version, and per set v2 changes: pooled sign F1 of its base set's read of record on the previous
    version's tablets and on the new set's (a diagnostic of the measurement change, never a score; reads_of_record.json,
    the per-tablet scores)."""
    from collections import Counter
    from cuneiform import records as RC
    fs = {c: set(ids) for c, _r, ids, _s in E.frozen_sets()}

    def pooled(sc: dict[str, Any], ids: Iterable[str]) -> tuple[float, int]:
        t = Counter()
        for p in ids:
            for k in ("pred_signs", "matched_pred", "gold_visible", "matched_visible"):
                t[k] += sc[p][k]
        p = t["matched_pred"] / t["pred_signs"]
        r = t["matched_visible"] / t["gold_visible"]
        return 2 * p * r / (p + r), t["gold_visible"]

    def scores(root: str) -> tuple[str, dict[str, Any]]:
        run = RC.read_of_record(root)["run"]
        sc = PS.read_scores(AR.run_dir(run, runs=_runs()), "sign") or {}
        if not fs[root] <= set(sc):
            raise MissingInputError(subject=str(run), reason=f"no sign scores for {len(fs[root] - set(sc))} tablets of "
                                                             f"{root} (rule 4)", ids=tuple(sorted(fs[root] - set(sc))))
        return run, sc

    for code, (b, _w) in FORWARD_V1.items():
        root = E.forward_root(code)
        run, sc = scores(root)
        (f0, g0), (fb, gb), (f1, g1) = (pooled(sc, fs[x]) for x in (root, b, code))
        print(f"{code}: {run} pooled sign F1 {root} {f0:.4f} ({len(fs[root])} tablets, {g0} visible gold signs)"
              + (f" -> {b} {fb:.4f} ({len(fs[b])}, {gb})" if b != root else "")
              + f" -> {code} {f1:.4f} ({len(fs[code])}, {g1}): {f1 - fb:+.4f} against {b}")
    for old, new in SUPERSEDED_FV2.items():            # v2: the superseded v1 version -> its v2 set
        root = E.forward_root(old)
        run, sc = scores(root)
        (f0, g0), (f1, g1) = (pooled(sc, fs[x]) for x in (old, new))
        print(f"v2 {old} -> {new}: {run} pooled sign F1 {f0:.4f} ({len(fs[old])} tablets, {g0} visible gold signs) "
              f"-> {f1:.4f} ({len(fs[new])}, {g1}): {f1 - f0:+.4f}")


def main() -> None:
    """The command line (python -m cuneiform.forward_versions): the subcommands of the usage above."""
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "freeze" and not args:
        freeze()
    elif cmd == "freeze-v1" and not args:
        freeze_v1()
    elif cmd == "freeze-v2" and not args:
        freeze_fv2()
    elif cmd == "envelope-labels" and not args:
        write_envelope_labels()
    elif cmd == "prepare" and len(args) == 1:
        prepare(args[0])
    elif cmd == "check" and not args:
        check()
    elif cmd == "envelope" and not args:
        envelope()
    elif cmd == "effect" and not args:
        effect()
    else:
        sys.exit(__doc__.rsplit("usage:", 1)[1].strip())


if __name__ == "__main__":
    main()
