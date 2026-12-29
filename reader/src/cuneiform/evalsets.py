"""The frozen evaluation sets (benchmark/README.md): one definition of which tablets may never enter training.

eval_pids() is the single definition of the evaluation tablets (leakage tests check against it); builders call
training_exclusions(), which adds their near-twin texts (§69). It reads
every list and refuses to run if one is missing: a silently skipped list would let test tablets into training.
Until 2026-11-23 four copies of this logic existed; one missed the MB split (its lists are top level, not nested)
and another missed every benchmark split."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, Literal

from cuneiform.errors import GuardError
from cuneiform.paths import repo_files as _BF
from cuneiform.paths import data_root as _DR
from cuneiform.settings import feature_flags as _FF
from . import frozenval as _FV
from . import latesets as _LS
from . import lmcoverage as _LC
from . import sealedsets as _SS
from . import sealedview as _SV
from . import setapart as _SA
from . import setcatalogue as _SC
from .joinnotes import NOTE_KEY_RULES as NOTE_KEY_RULES
from .joinnotes import NOTE_RULE as NOTE_RULE
from .joinnotes import NOTE_RULES as NOTE_RULES
from .joinnotes import note_links_v3 as note_links_v3
from .museumkeys import MUSEUM_KEY_RULE as MUSEUM_KEY_RULE
from .museumkeys import SAME_OBJECT_RULE as SAME_OBJECT_RULE
from .museumkeys import SAME_OBJECT_RULES as SAME_OBJECT_RULES
from .museumkeys import ebl_record_keys_v3 as ebl_record_keys_v3
from .museumkeys import museum_key as museum_key
from .museumkeys import museum_key_v2 as museum_key_v2
from .museumkeys import museum_keys as museum_keys
from .museumkeys import museum_keys_union as museum_keys_union
from .museumkeys import museum_keys_v2 as museum_keys_v2
from .museumkeys import numbers_v3 as numbers_v3
from .museumkeys import object_keys_v3 as object_keys_v3
from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    from collections.abc import Iterable

ROOT = REPO


def bench(name: str | Path, must_exist: bool = True) -> Path:
    """A benchmark file by its stable name ("x.json" or "benchmark/x.json"), in the folder of its role under this
    module's ROOT (cuneiform.paths.repo_files, benchmark/index.json; IDEAS I-287). Tests that point ROOT at a tree of their
    own get that tree's file."""
    return _BF.benchmark_path(name, ROOT, must_exist=must_exist)


# The evaluation-set catalogue (benchmark/records/set_catalogue_v0.json, cuneiform.setcatalogue; IDEAS I-441): one
# record per set code. The set lists below (the frozen files of base_frozen_sets, FORWARD_OF, FORWARD_SETS, SUBSET_OF,
# CARVED_OUT_SETS, RELEASED_SETS_GUARDED, LINEAGE_GUARDED, EXTERNAL_SETS) are derived from it, once,
# from this checkout's file (a test that points ROOT at a tree of its own reads that tree's set files, as before). To
# add a set, add its record there (setcatalogue's docstring says how).
CATALOGUE = _SC.load(bench(_SC.FILE, must_exist=False))

# The per-tablet labels of every frozen set (python -m cuneiform.set_labels_build, IDEAS I-116), the version the registry, the
# viewer and the reports read: v1 is v0 with the gold-derived labels under gold parse v1 (IDEAS I-260), v2 is v1 under
# gold parse v2 (the Amarna red point `:r:` and eBL's WordOmitted `ø` are not signs: P270863's signs 23 -> 21, F.62's
# 10 -> 9; IDEAS I-073), v3 is v2 under gold parse v3 on the files of gold revision v1 (13 tablets: the eBL golds
# regenerated under the eBL converter v1, BM.39318 and P273574's bracket debris; IDEAS I-270). A stable name (the registry's
# source column): bench(SET_LABELS) is the file.
# v4 is v3 with the set memberships ("sets", "per_set") of the forward versions added (IDEAS I-275; set_labels.py
# members): every other label is v3's. v5 is v4 with the memberships of the v1 forward versions (IDEAS I-325) added the
# same way: every other label is v4's. v6 is v5 with the memberships of the v2 forward versions (IDEAS I-325 v2:
# ur3-val-readv3) added the same way: every other label is v5's. v7 is v6 with the 24 tablets of mc-ob-val2 (IDEAS I-385)
# labelled as a full build labels them (set_labels.py add): every other label is v6's. v8 is v7 with nb-cdli-test2's 86
# tablets added the same way (IDEAS I-372; gold from the set's frozen file, its frozen photos): every other label is v7's.
# v9 is v8 with the memberships of the v3 forward version (IDEAS I-367: nb-ebl-valv2, a gold version) added (`members`).
# v10 is v9 regolded under gold parse v4 (IDEAS I-400: a modifier after a determinative's brace is that sign's): only
# mc-ob-val2's P387611 moves (45 -> 40 visible signs); every other label is v9's. v11 is v10 with the held-out sets'
# 1,025 tablets added (IDEAS I-460). v12 is v11 regolded under gold parse v5 (IDEAS I-524: a count of 10-59 disz is
# tens and units): 340 tablets' sign counts move, every other label is v11's. v13 is v12 with the memberships of
# nb-cdli-testv2 and nb-heldout-v1n added (IDEAS I-541, `members`: 392 tablets); every other label is v12's.
# v14 is v13 with the memberships of mb-kassite-valv2 and na-heldout-v1n added (IDEAS I-553, `members`: 329 tablets).
# v15 is v14 with the 1,261 new tablets of the declared periods' sets added (IDEAS I-541 D6, `add`: their frozen gold,
# their fetched photos); every other label is v14's.
SET_LABELS = "benchmark/set_labels_v15.json"
MANIFESTS = ("manifest_dev_ur3", "manifest_lineart_ur3", "manifest_p12_tierB_lineart", "manifest_post_cutoff",
             "manifest_test_ur3")
SPLITS = ("mb_splits_v0.json", "multicol_splits_v0.json", "ob_genres_v0.json",
          "ob_genres_val_v0.json", "nb_splits_v0.json", "mb_splits_v1.json", "mb_splits_v2.json",
          "nb_cdli_val_v0.json", "na_sets_v0.json", "nb_cdli_test2_v0.json", *_LS.PERIOD_SETS.values())
# Released tablets (IDEAS I-230, 2026-11-27): tablets of frozen sets that were moved to training on purpose. Each file
# lists them under "released" and names the sets they come from under "released_from"; those sets stay frozen as they
# were (models trained before the release keep valid reads of them), but their released tablets leave eval_pids() and
# training_exclusions(), so builders take them. A model whose lineage trained on them is refused on the sets they come
# from (they are in LINEAGE_GUARDED: mb-test already, mb-val and mb-val2 since the release), and an LM holding their
# text is refused there too (lm_exclusion_problem still counts them as evaluation tablets). A released id may be in no
# other frozen set (released_pids stops otherwise).
RELEASE_FILES = ("mb_splits_v2.json",)
TWIN_LISTS = ("near_twins_v0.txt", "near_twins_nb_v0.txt")
LM_NEAR_COPIES = "lm_near_copies_v1.json"   # v0: hop 1 only, the record of the checks before hop 2 (§86 item 48)
# Near-copy list versions a text build may exclude and an LM check may test (FINDINGS §86 items 70, 76): v2 is v1's method
# on the CDLI 2026 snapshot. A version is cumulative: "v2" means v1 | v2 (v2 drops two v1 pairs only because their texts
# left the Neo-Babylonian pool on 2026; on 2022 they are still copies), so an exclusion never shrinks. Chosen per build
# by the near_copies argument or $NEAR_COPIES; the default was v1 (LM_NEAR_COPIES), which every build before
# 2026-11-27 used, until I-309's flip (DEFAULT_NEAR_COPIES below). Only text_exclusions() and lm_exclusion_problem() read it: training_exclusions() (the face builders)
# and the lineage checks keep LM_NEAR_COPIES.
# v3 (§86 item 77) is v1's method with pools crossing every source (both eBL selections, every training data dir's
# targets, both CDLI snapshots) and copies held by other evaluation sets; the lineage guard read it (lineage_hits
# "near_v3", until I-392 moved the guard to every list up to the newest), and a build may choose it, but no default
# moves to it.
# v4 (IDEAS I-302; scripts/studies/near_copies_v4.py) is v3's test over the sources v3 never compared (CDLI
# Neo-Assyrian, the NA eBL selections and LM texts, the face sets built since, the reading-pair sets) plus a containment
# rule for evaluation texts under 20 3-grams (na-val K.5228, .83 covered by K.9366 in faces_na1). Recorded, chosen only
# by name: LATEST_NEAR_COPIES stays v3 until the queued jobs whose checks read the latest list (b084fc012f:scripts/data/ob_refresh.py check, the
# collectors) have run; moving it is the decision I-302 states.
# v5 (IDEAS I-309; scripts/studies/near_copies_v5.py) is v4's two rules over today's sources plus a partial-line rule
# for fragments that hold only part of each line of a copy (na-val 1879,0708.318 in K.2249, na-test Sm.1100 in K.8684).
# Recorded, chosen by name, like v4. What takes the newest recorded list (scripts/data/mb_round.py: its pool builder
# held_out() and its check; mb_reshuffle.py freeze) sees it from this commit on (FINDINGS §95 ran mb_round.py check).
# v6 (IDEAS I-309 round 3; scripts/studies/near_copies_v6.py) adds the partial-duplicate rule: a pool text holding >= .5
# of an evaluation text's within-line 3-grams with >= 5 rare ones shared (>= 30 where either text is a document), for the
# copies every earlier rule's .8 missed (ob-genres P283644 in P283645, .726). Recorded, chosen by name, like v4 and v5;
# unlike v5, it does not reach what reads every recorded list (mb_round.py's held_out and check, mb_reshuffle.py freeze,
# lineage_links): those read up to NEAR_COPIES_RECORDED_IN_CHECKS, pinned at v5 until the flip, because the MB round's
# OB replay set faces_ob_mbr1 holds 24 of v6's copies and its check would fail.
# THE FLIP (IDEAS I-309, F-0155's "for future runs", 2026-12-02; before the wholesale trunk I-404 freezes its data):
# LATEST_NEAR_COPIES v3 -> v6, NEAR_COPIES_RECORDED_IN_CHECKS v5 -> v6 (the MB round's replay pool rebuilt without the
# 24 copies: faces_ob_mbr2), DEFAULT_NEAR_COPIES (the LM guard's and text_exclusions' unset) v1 -> v6, and
# benchmark/guards/training_exclusions_v8.txt (SAME_OBJECT=v8) holding v6's copies for the next builds. Nothing recorded
# moves: a read keeps the guard version its config.json env records (an LM read without NEAR_COPIES there was guarded
# under v1, cuneiform.nearcopyflip; face_infer records the version it guards under since the flip), an LM keeps the rule
# its build recorded (lm.build "near_copies"), the recipe named every period's NEAR_COPIES explicitly until I-506
# (v2, NA v1: the version its LMs pass; under v6 they hold copies: scripts/studies/i309_flip.py lmguard), and a job that
# names a version keeps it.
# The lineage guard is not pinned (IDEAS I-392, 2026-12-02): it reads every list up to NEWEST_NEAR_COPIES, the last
# entry of NEAR_COPY_VERSIONS, so a list recorded here reaches it in the same commit (LINEAGE_TEXT_COPIES).
# v7 (IDEAS I-510; the owner's decision of 2026-12-06): v6 plus exactly one pair, mc-ob-val2 P346659 ~ P478953 (the Man
# and his God composite, seen only with notation-neutral sign names). No rescan: the near-copy family is FROZEN at v7
# (further audits go to I-507). Newest, so the lineage guard reads it; the lists in force (LATEST_NEAR_COPIES,
# DEFAULT_NEAR_COPIES, NEAR_COPIES_RECORDED_IN_CHECKS) stay at v6. Its pair is also checked for every
# mc-ob-val2 read whatever list the read names (lm_guard_near_copies, latesets.mc_ob_val2_v7_pairs).
NEAR_COPY_VERSIONS = {"v1": "lm_near_copies_v1.json", "v2": "lm_near_copies_v2.json", "v3": "lm_near_copies_v3.json",
                      "v4": "lm_near_copies_v4.json", "v5": "lm_near_copies_v5.json", "v6": "lm_near_copies_v6.json",
                      "v7": "lm_near_copies_v7.json"}
# The newest recorded near-copy list: the one source of truth for "the current version" (the lineage guard reads every
# list up to it; a pinned reader names its own version and says why).
NEWEST_NEAR_COPIES = list(NEAR_COPY_VERSIONS)[-1]
# The newest recorded list that the readers of every recorded list take (the MB round's guards, mb_reshuffle.py's
# withheld candidates); pinned by name since v6 (I-309), at v6 since the flip. The lineage guard's attribution of hits to
# the tablets read (lineage_links) left this pin for LINEAGE_TEXT_COPIES with I-392.
NEAR_COPIES_RECORDED_IN_CHECKS = "v6"


def near_copy_versions_in_checks() -> list[str]:
    """The recorded near-copy versions up to NEAR_COPIES_RECORDED_IN_CHECKS, in order."""
    return list(NEAR_COPY_VERSIONS)[:list(NEAR_COPY_VERSIONS).index(NEAR_COPIES_RECORDED_IN_CHECKS) + 1]
# The newest list in force: what a new selection or exclusion that is not pinned to a build's recipe takes
# (near_copies_latest: the collectors, the production exclusions, the job checks). Pinned by name since v4 (I-302): a
# list added later reaches them only when this line moves, in the commit that says so (v3 until I-309's flip).
LATEST_NEAR_COPIES = "v6"
NEAR_COPIES_ENV = "NEAR_COPIES"
# What an unset $NEAR_COPIES means (near_copies_version: the LM guard, text_exclusions): the list in force. v1 until
# I-309's flip (2026-12-02): nearcopyflip.DEFAULT_BEFORE_FLIP, what a config.json without NEAR_COPIES was guarded under.
DEFAULT_NEAR_COPIES = LATEST_NEAR_COPIES
# Sign LMs built before benchmark/lm_near_copies_v0.json existed (2026-11-26, §86 item 47): they exclude the evaluation
# tablets by id but keep near-copies of OB val, ob-genres(-val), Ur III val/test150, NB CDLI test and the multi-column
# sets. lm_exclusion_problem() only WARNS when one of these decodes a tablet whose near-copy it holds (queued jobs read
# with them; IDEAS I-113 rebuilds them); any other LM holding such a copy is refused.
LEGACY_LMS = frozenset({
    "signlm_mb_4g_minus_mbeval.pkl", "signlm_mb_4g_minus_mbeval1.pkl", "signlm_nb_4g.pkl", "signlm_ob_4g.pkl",
    "signlm_ob_4g_minus_faceob0val.pkl", "signlm_ob_4g_minus_mc.pkl", "signlm_ob_4g_minus_obgenres.pkl",
    "signlm_ob_4g_minus_obgenres2.pkl", "signlm_ob_4g_minus_obval.pkl", "signlm_ob_4g_minus_obval_twins.pkl",
    "signlm_obmb_4g_minus_mbeval.pkl", "signlm_ur3_4g.pkl", "signlm_ur3_4g_minus_facev0val.pkl",
    "signlm_ur3_4g_minus_iclr34.pkl", "signlm_ur3_4g_minus_mc.pkl", "signlm_ur3_4g_minus_v5val.pkl"})


_PNUM = re.compile(r"P\d{6}")


def catalogue_museum_numbers() -> dict[str, set[str]]:
    """{P-number: its museum numbers in every CDLI snapshot} (the 2022 dump and the 2026 snapshot: a join or a renumbering
    catalogued since 2022 counts). Cached; a missing snapshot stops the caller (corpus.catalogue)."""
    global _CAT_MUS
    if _CAT_MUS is None:
        from cuneiform import corpus as C
        out: dict[str, set[str]] = {}
        for snap in sorted(C.SNAPSHOTS):
            for p, r in C.catalogue(snap).items():
                m = (r.get("museum_no") or "").strip()
                if m:
                    out.setdefault(p, set()).add(m)
        _CAT_MUS = out
    return _CAT_MUS


_CAT_MUS: dict[str, set[str]] | None = None


def id_museum_keys(i: str, cdli: str | None = None, mus: dict[str, set[str]] | None = None) -> set[str]:
    """museum_keys_union of an id: a CDLI P-number by its catalogue museum numbers (every snapshot); any other id (an
    eBL fragment, "BM.12345") by itself with dots as spaces, and also by the museum numbers of the CDLI record `cdli`
    it carries (that record may catalogue it as a join: P563050 is "BM 036486 (+) BM 036497 (+) BM 036515" in 2026)."""
    mus = catalogue_museum_numbers() if mus is None else mus
    if _PNUM.fullmatch(i):
        return set().union(set(), *[museum_keys_union(m) for m in mus.get(i, ())])
    out = museum_keys_union(i.replace(".", " "))
    if cdli:
        out |= set().union(set(), *[museum_keys_union(m) for m in mus.get(cdli, ())])
    return out


def ebl_exclusions(selection: list[dict], excluded: set[str] | None = None) -> set[str]:
    """eBL fragment ids (selection.jsonl rows: "id", "cdli") that must not train although their own id is not excluded:
    a fragment whose CDLI number is an excluded tablet (HS.1486 carries P345620, a near-twin of a probe text), or the
    CDLI number of an excluded eBL fragment, i.e. another piece of the same object (BM.98744 and the NB test fragment
    K.2341 both carry P237047). OB val and Ur III val count as excluded here: an eBL copy of one of their tablets would
    put its text and photo into training (§86 items 20-21, §89).
    From 2026-11-26 also by museum number (MUSEUM_KEY_RULE, v1 | v2; §86 item 73): a fragment whose own number, or a
    museum number of the CDLI record it carries, shares a key with an excluded tablet's museum numbers (every CDLI
    snapshot) or with an excluded fragment (its id and its record's numbers). This catches the pieces of an excluded
    object that CDLI catalogues as one join under different P-numbers (nb-ebl-val BM.36486 (+) BM.36497 (+) BM.36515).
    `excluded`: the ids to protect instead of the default (a production build passes production_exclusions(), I-212)."""
    ex = (training_exclusions() | ob_val_pids() | ur3_val_pids()) if excluded is None else set(excluded)
    bad = {p for p in ex if _PNUM.fullmatch(p)} | {r["cdli"] for r in selection if r["id"] in ex and r.get("cdli")}
    out = {r["id"] for r in selection if r.get("cdli") in bad and r["id"] not in ex}
    mus = catalogue_museum_numbers()
    cdli_of = {r["id"]: r.get("cdli") for r in selection}
    bad_keys = set().union(set(), *[id_museum_keys(i, cdli_of.get(i), mus) for i in ex])
    out |= {r["id"] for r in selection if r["id"] not in ex and id_museum_keys(r["id"], r.get("cdli"), mus) & bad_keys}
    return out


def data_dir() -> Path:
    """The data root (cuneiform.paths.data_root.data_dir): $CUNEIFORM_DATA, else ROOT/data, ROOT being this module's (a test
    may point it at a tree of its own)."""
    return _DR.data_dir(ROOT)


def require_frozen(p: Path) -> Path:
    if not p.exists():
        raise FileNotFoundError(f"frozen evaluation list missing: {p} (see benchmark/README.md)")
    return p


def split_pids(d: dict) -> set[str]:
    """val and test pids of a frozen split file: top-level lists ({"val": [...], "test": [...]}, the MB split)
    or nested per period ({"ur3": {"val": [...], "test": [...]}, ...}, the multi-column split). Only a list is ids: a
    file's per-split counts, strata or rule texts under "val" / "test" are not (I-541 D6's period set files)."""
    out = {p for k in ("val", "test") if isinstance(d.get(k), list) for p in d[k]}
    for v in d.values():
        if isinstance(v, dict):
            out |= split_pids(v)
    return out


def near_twins() -> set[str]:
    """Texts that are not evaluation tablets but carry (nearly) the same text as one: sign-3-gram Jaccard >= .8
    (FINDINGS §69, scripts/studies/near_dup_audit.py): other exemplars of a royal inscription, composites, seal
    impressions, duplicate receipts. Frozen in benchmark/near_twins_v0.txt; the Neo-Babylonian ones (eBL museum numbers
    and CDLI P-numbers, also containment >= .8: 47d20b1226:scripts/data/nb_splits.py) in benchmark/near_twins_nb_v0.txt."""
    out: set[str] = set()
    for name in TWIN_LISTS:
        out |= set(require_frozen(bench(name, must_exist=False)).read_text(encoding="utf-8").split())
    return out


def training_exclusions(same_object: str | None = None, relatives: str = "v4") -> set[str]:
    """Everything a training-data or sign-LM builder must leave out: the evaluation tablets, their near-twins, the
    tests carved out of an existing training pool with their near-twins (ur3_test2_pids, ur3_test2_twins and
    ob_letters_test_pids, ob_letters_test_twins, mb_kassite_val_pids, mb_kassite_val_twins: out of every build from
    2026-11-25 on), and the other texts carrying an evaluation text (eval_near_copies: out of every build from
    2026-11-26 on; the face sets built before hold some, LEGACY_FACE_SETS), and with SAME_OBJECT=v4 (IDEAS I-252; off by
    default, same_object_exclusions) every other record of an evaluation object, firm or possible; SAME_OBJECT=v5 (I-302)
    also the join pieces and near-copies of benchmark/training_exclusions_v5.txt. `same_object` overrides $SAME_OBJECT.
    The sealed sets' tablets and relatives (cuneiform.sealedsets) always; with the behaviour frozen_relatives (IDEAS
    I-474, always on, no override) every evaluation tablet's same-object records (other ids, museum twins and hedged
    joins, a near-identical whole text), by every id of them, out of every build, faces and LMs alike
    (sealedsets.frozen_exclusions; its other manuscripts of the same composition stay, flagged for the clean-subset
    scores, cuneiform.cleansubset), and every other id of what it excludes (sealedsets.with_aliases; less OB val and
    Ur III val, which train_face splits off inside their face sets, and the released tablets: the file holds a released
    one only when the lead withdrew its release, compositions.WITHDRAWN_RELEASES). RELATIVES: the frozen_relatives
    version of the sealed sets' relatives and the evaluation tablets' records; v4, what every build before the
    consolidation of 2026-12-13 read (its lists and the val splits drawn from them stay as they were); the builds from
    I-472 on read cuneiform.leakguard.exclusions, which passes its own."""
    return _SS.with_aliases(
        eval_pids() | near_twins() | ur3_test2_pids() | ur3_test2_twins() | ob_letters_test_pids()
        | ob_letters_test_twins() | mb_kassite_val_pids() | mb_kassite_val_twins() | mb_test2v2_twins()
        | nb_cdli_val_twins() | na_sets_twins() | mc_ob_val2_pids() | mc_ob_val2_twins() | _LS.nb_cdli_test2_twins(bench)
        | _LS.period_set_twins(bench)
        | eval_near_copies() | _SS.exclusions_to_train(CATALOGUE, bench, relatives)
        | same_object_exclusions(same_object) | _SS.frozen_exclusions(bench, relatives),
        ob_val_pids() | ur3_val_pids() | released_pids(training=True))


# Same-composition relatives (IDEAS I-474, 2026-12-05): the near-copy lists compare texts, so two exemplars of one
# composition that preserve different parts of it (ob-val's CDLI Literary 000782 ex. 069 and the 42 other exemplars in
# the trunk W's OB face rows; na-test's RINAP 3/1 Sennacherib 016 ex. 004 and ex. 009) pass them. cuneiform.compositions
# keys every text by the composition the catalogue metadata names (composition_keys_v1.json), cuneiform.textoverlap
# measures which texts carry a protected gold (cross-line 4-grams, rule v3), and benchmark/guards/frozen_relatives_v4.json
# holds, per evaluation tablet, its same-object records (out of every build: training_exclusions, train_face's guard)
# and its flagged composition relatives (other manuscripts: they stay in training, and every scorer reports each set on
# all its tablets and on its clean subset, cuneiform.cleansubset): the owner's policy of 2026-12-05.


# The other records of evaluation objects (museum twins v4, IDEAS I-252) in training_exclusions(), chosen by $SAME_OBJECT
# ("none", the default, or "v4": every firm and possible twin of benchmark/museum_key_twins_v4.json that is no evaluation
# id). Off by default because the face and line sets built before hold some (the NB, Ur III and eBL sets; I-073's job
# asserts that its data dirs hold no training exclusion, and faces_ebl4_mbt holds CBS.13532), so turning it on is a
# decision with a rebuild; a builder or collector opts in with SAME_OBJECT=v4.
# v5 (IDEAS I-302): museum twins v5 (the join lists v4's note reader dropped, and the joins of a join piece) and the
# copies near-copy list v4 adds (v3's test over the NA and newer sources, and the small-text containment rule), frozen as
# benchmark/training_exclusions_v5.txt (scripts/studies/near_copies_v4.py exclusions; a test recomputes it). Opt-in like
# v4: faces_na1, which a running job trains on, holds some of them (K.16825, K.9366), so no default moves.
SAME_OBJECT_EXCLUDE_ENV = "SAME_OBJECT"
# v6 (IDEAS I-309): museum twins v6 (key rule v3b, note rule v3c) and the copies near-copy list v5 adds (the
# partial-line rule), frozen as benchmark/training_exclusions_v6.txt (scripts/studies/near_copies_v5.py exclusions).
# Opt-in like v5: faces_na1, faces_ob1sbu_d and other sets read by queued jobs hold some of them.
# v7 (I-320): museum twins v7 (note rule v3d), no list of its own.
# v8 (I-309's flip, F-0155): museum twins v7 and the copies near-copy list v6 adds (the partial-duplicate rule), frozen as
# benchmark/guards/training_exclusions_v8.txt (scripts/studies/i309_flip.py exclusions): what the next face and
# line builds and the next LMs leave out beside --near-copies v6. Opt-in like v5-v7: the face sets of the models of
# record hold some (faces_ob1sbv P283645), and v7's meaning does not move.
SAME_OBJECT_EXCLUDE = {"none": None, "v4": "museum_key_twins_v4.json", "v5": "museum_key_twins_v5.json",
                       "v6": "museum_key_twins_v6.json", "v7": "museum_key_twins_v7.json",
                       "v8": "museum_key_twins_v7.json"}
TRAINING_EXCLUSIONS_FILES = {"v5": "training_exclusions_v5.txt", "v6": "training_exclusions_v6.txt",
                             "v8": "training_exclusions_v8.txt"}


def same_object_exclusions(version: str | None = None) -> set[str]:
    """museum_twin_exclusions of the file $SAME_OBJECT (or `version`) names, and from v5 the ids of its frozen list
    (TRAINING_EXCLUSIONS_FILES); set() for "none" (the default). An unknown name or a missing file stops the caller."""
    v = version or _FF.get(SAME_OBJECT_EXCLUDE_ENV) or "none"
    if v not in SAME_OBJECT_EXCLUDE:
        raise ValueError(f"unknown {SAME_OBJECT_EXCLUDE_ENV}={v!r}: known {sorted(SAME_OBJECT_EXCLUDE)}")
    if SAME_OBJECT_EXCLUDE[v] is None:
        return set()
    out = museum_twin_exclusions(SAME_OBJECT_EXCLUDE[v])
    for w in TRAINING_EXCLUSIONS_FILES:          # cumulative: v6 holds what v5's list adds too
        if list(SAME_OBJECT_EXCLUDE).index(w) <= list(SAME_OBJECT_EXCLUDE).index(v):
            out |= set(id_list(require_frozen(bench(TRAINING_EXCLUSIONS_FILES[w], must_exist=False))))
    return out


# Face sets built before the near-copy list reached the face builders (2026-11-26, FINDINGS §86 item 48): they hold
# other tablets carrying an evaluation text by id (4fd99a9e0e:scripts/studies/face_near_copies.py inventory: faces_ob* 196-200,
# almost all other exemplars of the brick inscriptions of eight OB val tablets; faces_ur3* 91-101, for Ur III val and test150;
# faces_ob_cols 13). train_face.py refuses data holding a near-copy unless it comes from one of these sets; a model
# trained on one records the counts in meta.json (near_copies_in_training).
LEGACY_FACE_SETS = frozenset({"faces_ob", "faces_ob1s", "faces_ob1sb", "faces_ob1sbt", "faces_ob_cols", "faces_ur3",
                              "faces_ur3_1", "faces_ur3_b", "faces_ur3_c", "faces_ur3_cols"})


def eval_near_copies() -> set[str]:
    """Every text that nearly copies an evaluation text (lm_near_copies, benchmark/lm_near_copies_v1.json), less the
    OB val and Ur III val tablets themselves: those two sets live inside faces_ob and faces_ur3 (train_face.py splits
    them off), so a val tablet that copies another must stay in its face set to stay in the split. The copies of a
    released tablet (released_pids, I-230) are not excluded for it: it trains itself."""
    rel = released_pids()
    return set().union(set(), *(c for e, c in lm_near_copies().items() if e not in rel)) - ob_val_pids() - ur3_val_pids()


def ur3_test2_pids() -> set[str]:
    """Ur III test2 (benchmark/ur3_test2_v0.json, python -m cuneiform.ur3_test2_build): a single-use Ur III test stratified by
    layout (single short, multi-column, long faces), frozen 2026-11-25. It was carved out of the face training pool:
    every face set and Ur III model built before then (faces_ur3, faces_ur3_1, faces_ur3_b, faces_ur3_cols, ur3-face-*)
    trained on it, so it is not in eval_pids() (the leakage tests would fail on those sets) and is valid only for models
    trained on data built after it was frozen. Builders leave it out through training_exclusions(); train_face.py stops
    when a data dir still holds one of its tablets."""
    return set(json.loads(require_frozen(bench("ur3_test2_v0.json", must_exist=False)).read_text(encoding="utf-8"))["test"])


def ur3_test2_twins() -> set[str]:
    """The other Ur III texts that an Ur III test2 tablet nearly copies (§69 recipe, as near_twins_v0.txt for test150:
    the test keeps its formulaic receipts and their copies leave training instead). Frozen in
    benchmark/ur3_test2_twins_v0.txt with the set. Not in near_twins(): the pre-freeze Ur III face sets hold some."""
    return set(require_frozen(bench("ur3_test2_twins_v0.txt", must_exist=False)).read_text(encoding="utf-8").split())


def ob_letters_test_pids() -> set[str]:
    """OB letters test (benchmark/ob_letters_test_v0.json, 47d20b1226:scripts/data/ob_letters_test.py): a single-use test of 120
    OB letters from 28 publications (none over 15% of the set; not OECT 16, Tier B's), frozen 2026-11-25. Carved out of
    the OB face training pool like Ur III test2: every OB face set and model built before then (faces_ob, faces_ob1s,
    faces_ob1sb, ob-face-*) trained on it, so it is not in eval_pids() and is valid only for models trained on data
    built after it was frozen. Builders leave it out through training_exclusions()."""
    return set(json.loads(require_frozen(bench("ob_letters_test_v0.json", must_exist=False)).read_text(encoding="utf-8"))["test"])


def ob_letters_test_twins() -> set[str]:
    """The other OB texts an OB letters test tablet nearly copies (§69 recipe, as ur3_test2_twins); frozen in
    benchmark/ob_letters_test_twins_v0.txt with the set (empty at the freeze: no letter had a near-copy)."""
    return set(require_frozen(bench("ob_letters_test_twins_v0.txt", must_exist=False)).read_text(encoding="utf-8").split())


def mc_ob_val2_pids() -> set[str]:
    """mc-ob-val2 (benchmark/multicol_splits_v2.json, 3d6e79f71c:scripts/data/multicol_v2.py; IDEAS I-385): a fresh OB multi-column
    val sample, frozen 2026-12-02 for the column detector's held-out read. Carved out of the unused pool (no face, line
    or label set, model or frozen set held one; no other record of its objects and no text copy anywhere in the
    corpus), so it is not in eval_pids() (which stays as frozen, tests/repo/test_benchmark_layout.py) but in
    training_exclusions() and text_exclusions(): the sign LMs built before it hold its texts, so its reads need an LM
    built after it (the LM guard refuses the others)."""
    return set(json.loads(require_frozen(bench("multicol_splits_v2.json", must_exist=False)).read_text(encoding="utf-8"))["val"])


def mc_ob_val2_near() -> dict[str, set[str]]:
    """{mc-ob-val2 tablet: its text copies that no training set held when it was frozen} (its "near_copies",
    3d6e79f71c:scripts/data/multicol_v2.py: >= .5 of a tablet's sign 3-grams either way): the LM guard requires them excluded, as
    it does the near-copy lists' (which predate the set)."""
    d = json.loads(require_frozen(bench("multicol_splits_v2.json", must_exist=False)).read_text(encoding="utf-8"))
    return {k: set(v) for k, v in d["near_copies"].items()}


def mc_ob_val2_twins() -> set[str]:
    """mc-ob-val2's text copies (mc_ob_val2_near) less its own tablets: out of training and the LMs with it."""
    return set().union(set(), *mc_ob_val2_near().values()) - mc_ob_val2_pids()


def mb_kassite_val_pids() -> set[str]:
    """MB Kassite val (benchmark/mb_kassite_val_v0.json, scripts/data/mb_kassite_val.py): 56 Middle Babylonian Nippur
    tablets and fragments (48 eBL fragments under their museum numbers, 8 CDLI tablets), frozen 2026-11-25. Carved out
    of the training pool: every MB face set and model built before then (faces_mb, faces_mb_b, faces_mb2_cols(_b),
    faces_ebl_mb, mb-face-*) and every OB model on faces_ebl / faces_ebl2 (ob-face-04 on) trained on it, so it is not
    in eval_pids() and is valid only for models trained on data built after it was frozen. Builders leave it out
    through training_exclusions(); ebl_exclusions() drops the eBL fragments carrying its CDLI numbers."""
    return set(json.loads(require_frozen(bench("mb_kassite_val_v0.json", must_exist=False)).read_text(encoding="utf-8"))["val"])


def mb_test2v2_twins() -> set[str]:
    """The other records of an MB test2 v2 object and the texts its tablets nearly copy (§69 recipe against every CDLI
    MB text of both snapshots and every eBL text; museum-number keys v1 | v2 over the catalogue; eBL CDLI links),
    frozen in benchmark/mb_test2v2_twins_v0.txt with the set (scripts/data/mb_reshuffle.py, IDEAS I-230)."""
    return set(id_list(bench("mb_test2v2_twins_v0.txt", must_exist=False)))


def nb_cdli_val_twins() -> set[str]:
    """The other records of an nb-cdli-val object (the eBL fragment whose transliteration is its gold, CDLI records and
    eBL fragments sharing a museum-number key, eBL fragments carrying its CDLI number) and the texts its tablets nearly
    copy (§69 recipe against every CDLI text of both snapshots, every eBL text and every frozen gold), frozen in
    benchmark/nb_cdli_val_twins_v0.txt with the set (scripts/data/nb_cdli_val.py, IDEAS I-242)."""
    return set(id_list(bench("nb_cdli_val_twins_v0.txt", must_exist=False)))


def na_sets_twins() -> set[str]:
    """The other records of a na-val or na-test object (the eBL fragment or CDLI record it is not read under, records
    sharing a museum-number key in the catalogue, both selections and the whole eBL export, eBL fragments carrying its
    CDLI number, the pool's same-object records) and the texts its tablets nearly copy (§69 recipe against every CDLI
    text of both snapshots but Ur III, every eBL text and every frozen gold), frozen in benchmark/na_sets_twins_v0.txt
    with the sets (scripts/data/na_sets.py, IDEAS I-231); v1 (written before any read, after the freeze's review) adds
    the records found through museum numbers in free text (CDLI designations, eBL notes' joins and equations), which
    the museum-key rule never reads. v1 must hold v0 (a missing v0 twin stops the caller)."""
    v0 = set(id_list(bench("na_sets_twins_v0.txt", must_exist=False)))
    v1 = set(id_list(bench("na_sets_twins_v1.txt", must_exist=False)))
    if v0 - v1:
        raise ValueError(f"benchmark/na_sets_twins_v1.txt lacks {len(v0 - v1)} v0 twins (e.g. {sorted(v0 - v1)[:3]})")
    return v1


def na_set_twins(code: str) -> set[str]:
    """The twins of one NA set (na-val or na-test; benchmark/na_sets_twins_by_set_v1.json): the lineage guard reads a
    set's own twins, so a twin of a na-test tablet in a lineage (K.6116, the same object as K.9693 by CDLI's
    designation, is in faces_nb1) stops a na-test read and not a na-val one. Their union is na_sets_twins()."""
    d = json.loads(require_frozen(bench("na_sets_twins_by_set_v1.json", must_exist=False)).read_text(encoding="utf-8"))["sets"]
    if set().union(*map(set, d.values())) != na_sets_twins():
        raise ValueError("benchmark/na_sets_twins_by_set_v1.json is not the per-set split of na_sets_twins_v1.txt")
    return set(d[code])


def mb_kassite_val_twins() -> set[str]:
    """The other records of an MB Kassite val object (its eBL fragment's CDLI number, CDLI tablets or eBL fragments
    sharing a piece of its museum number) and the texts it nearly copies (§69 recipe; none at the freeze). Frozen in
    benchmark/mb_kassite_val_twins_v0.txt with the set."""
    return set(require_frozen(bench("mb_kassite_val_twins_v0.txt", must_exist=False)).read_text(encoding="utf-8").split())


def eval_pids() -> set[str]:
    data = data_dir()
    out: set[str] = set()
    for name in ("test_holdout.txt", "tierB_ob_letters.txt"):
        out |= set(require_frozen(data / name).read_text(encoding="utf-8").split())
    for name in MANIFESTS:
        for ln in open(require_frozen(data / f"{name}.jsonl"), encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                out.add(r.get("pid") or r.get("P"))
    for name in SPLITS:
        out |= split_pids(json.loads(require_frozen(bench(name, must_exist=False)).read_text(encoding="utf-8")))
    return {p for p in out if p} - released_pids()


def released_sets() -> set[str]:
    """The frozen set codes some of whose tablets were released to training (RELEASE_FILES' "released_from"). A model
    trained after the release is refused on them by design, so a planner or a job that requires a clean lineage for
    every LINEAGE_GUARDED set leaves these out of that requirement (and must not exclude the released tablets)."""
    out: set[str] = set()
    for name in RELEASE_FILES:
        out |= set(json.loads(require_frozen(bench(name, must_exist=False)).read_text(encoding="utf-8"))["released_from"])
    return out


def guarded_ids(code: str, ids: Iterable[str]) -> list[str]:
    """The tablets of frozen set CODE a planned model must not train on: all of them, but for a set part of which was
    released (released_sets) only the part still held out (mb-val2's seals, the mb-val3 tablets). lineage_plan and the
    jobs' post-training checks use it, so a release is trained on and the rest of the set stays guarded."""
    if code not in released_sets():
        return list(ids)
    rel = released_pids()
    return [p for p in ids if p not in rel]


def released_pids(training: bool = False) -> set[str]:
    """Tablets of frozen sets released to training (RELEASE_FILES' "released"; IDEAS I-230). A released id that is also
    in a frozen set other than the ones it is released from stops the caller: it would leave that set's exclusions.
    TRAINING: the released tablets that train, less those whose release the lead withdrew because they carry a
    protected gold (IDEAS I-474, compositions.WITHDRAWN_RELEASES; training_exclusions holds them as relatives): a
    builder that frees the released from its exclusions frees these, so every path treats a withdrawn release alike."""
    out: set[str] = set()
    for name in RELEASE_FILES:
        d = json.loads(require_frozen(bench(name, must_exist=False)).read_text(encoding="utf-8"))
        rel, src = set(d["released"]), set(d["released_from"])
        if rel:
            clash = {c: rel & set(ids) for c, _r, ids, _s in frozen_sets() if c not in src and rel & set(ids)}
            if clash:
                raise ValueError(f"benchmark/{name}: released tablets are in other frozen sets: "
                                 + "; ".join(f"{c} {sorted(v)[:3]}" for c, v in clash.items()))
        out |= rel
    return out - (_SS.withdrawn_releases() if training else set())


def ob_val_pids() -> set[str]:
    """OB val: the 230 tablets of the seeded 5% val split of data/faces_ob (train_face.py), identical for every
    ob-face-00..08 model; frozen in benchmark/ob_val_v0.txt on 2026-11-24 (§86). It is not in eval_pids() because its
    faces live in data/faces_ob, which the face builder must keep: train_face.py splits them off itself."""
    return set(require_frozen(bench("ob_val_v0.txt", must_exist=False)).read_text(encoding="utf-8").split())


def ur3_val_pids() -> set[str]:
    """Ur III val: the 1,047 tablets of ur3-face-00..02's seeded val split of data/faces_ur3, on which the DETR scale,
    the column split, the Ur III LM weights and the calibration were tuned; frozen in benchmark/ur3_val_v0.txt on
    2026-11-25 because a rebuilt faces_ur3 would move it (860 of its tablets would train)."""
    return set(require_frozen(bench("ur3_val_v0.txt", must_exist=False)).read_text(encoding="utf-8").split())


def id_list(path: Path) -> list[str]:
    """The ids of a list file, one per line, in file order; lines starting with '#' are its header (how it was drawn)."""
    return [s.strip() for s in require_frozen(path).read_text(encoding="utf-8").splitlines() if s.strip() and not s.lstrip().startswith("#")]


def ur3_val_read_pids() -> set[str]:
    """Ur III val read set: a seeded sample of 250 Ur III val tablets with gold and a photo segment_faces finds a face
    in (138cf82a0a:scripts/data/ur3_val_read.py; the draw is in the file's header), read with face_infer to compare Ur III face
    models by tablet-level sign F1 the way OB val is (the full 1,047 stay the training-time SER split). Frozen in
    benchmark/ur3_val_read_v0.txt on 2026-11-26; a subset of ur3_val_pids(), so it needs no exclusion of its own."""
    ids = set(id_list(bench("ur3_val_read_v0.txt", must_exist=False)))
    if not ids <= ur3_val_pids():
        raise GuardError(reason=f"benchmark/ur3_val_read_v0.txt holds {len(ids - ur3_val_pids())} tablets outside Ur III val",
                         guard="set-membership", ids=tuple(sorted(ids - ur3_val_pids())))
    return ids


def lm_near_copies(version: str | None = None) -> dict[str, set[str]]:
    """{evaluation id: the LM-pool texts that nearly copy it}, for every frozen set (benchmark/lm_near_copies_v1.json,
    scripts/studies/lm_near_copies.py freeze): CDLI Ur III / OB / Early OB / MB / NB texts and the eBL NB LM texts whose
    sign 3-grams (line break as a token, §69) have Jaccard >= .8 with the evaluation text or cover >= .8 of its (>= 20)
    3-grams. near_twins() was computed for the sets frozen by §69 only; this covers the sets frozen since (OB val,
    ob-genres-val, Ur III val, the NB CDLI test ...): §86 item 47. v1 adds hop 2 (§86 item 48): a text that passes the
    same test against a hop-1 copy and covers >= .5 of the evaluation text's 3-grams (P392039 via P249668); not closed
    further, since chains of shared formulae drift. v0 (hop 1 only) is the record of the checks made before v1."""
    name = LM_NEAR_COPIES if version is None else NEAR_COPY_VERSIONS[version]   # version: exactly that list
    d = json.loads(require_frozen(bench(name, must_exist=False)).read_text(encoding="utf-8"))
    if "copies" in d:      # v2 (CDLI 2026 snapshot, §86 item 70): {"note", ..., "copies": {eval: [copies]}, "dropped"}
        d = d["copies"]
    return {k: set(v) for k, v in d.items()}


def near_copies_version(version: str | None = None) -> str:
    """The near-copy version a text build or LM check uses: `version`, else $NEAR_COPIES, else DEFAULT_NEAR_COPIES
    (the list in force, v6; v1 before I-309's flip). An unknown name stops the caller (rule 4)."""
    v = version or _FF.get(NEAR_COPIES_ENV) or DEFAULT_NEAR_COPIES
    if v not in NEAR_COPY_VERSIONS:
        raise ValueError(f"unknown near-copy list {v!r} ({NEAR_COPIES_ENV}): known {sorted(NEAR_COPY_VERSIONS)}")
    return v


def near_copies_rule(version: str | None = None) -> str:
    """What a build records: the near-copy files its version reads ("lm_near_copies_v1.json" for v1,
    "lm_near_copies_v1.json | lm_near_copies_v2.json" for v2)."""
    return " | ".join([LM_NEAR_COPIES] + [NEAR_COPY_VERSIONS[k] for k in _later_versions(version)])


def _later_versions(version: str | None) -> list[str]:
    """The versions after v1 up to near_copies_version(version), in order (NEAR_COPY_VERSIONS)."""
    vs = list(NEAR_COPY_VERSIONS)
    return vs[1:vs.index(near_copies_version(version)) + 1]


def near_copies_upto(version: str | None = None) -> dict[str, set[str]]:
    """{evaluation id: near-copies} of near_copies_version(version), cumulative: v1 (LM_NEAR_COPIES), and for v2 also
    every v2 pair."""
    out = lm_near_copies()
    for k in _later_versions(version):
        for e, c in lm_near_copies(k).items():
            out.setdefault(e, set()).update(c)
    return out


def near_copies_latest() -> dict[str, set[str]]:
    """{evaluation id: near-copies} of every list up to the newest (LATEST_NEAR_COPIES), cumulative (v1 | v2 | v3)."""
    return near_copies_upto(LATEST_NEAR_COPIES)


def text_exclusions(near_copies: str | None = None) -> set[str]:
    """What a TEXT-only builder (sign LMs, the reading tagger) must leave out: training_exclusions() plus OB val, Ur III
    val, the ob-genres tablets dropped for having only detail photos, and every near-copy of an evaluation text
    (lm_near_copies). Before 2026-11-24 the OB tagger trained on OB val texts (and on ob-genres, frozen after it was
    built), which biased §84 (§86); before 2026-11-26 the LMs kept the near-copies of the sets frozen after §69.
    near_copies: the near-copy version (near_copies_version: argument, $NEAR_COPIES, default the list in force;
    cumulative). As in
    eval_near_copies(), the copies of a released tablet (released_pids, I-230) are not excluded for it: its own text is
    in the LM, so leaving its copies out protects nothing (a copy of a tablet still held out stays out by that key)."""
    return (training_exclusions() | text_only_exclusions()
            | set().union(set(), *(c for rel in [released_pids()] for e, c in near_copies_upto(near_copies).items()
                                   if e not in rel)))


def text_only_exclusions() -> set[str]:
    """What a text-only build leaves out beyond a face build's exclusions: OB val, Ur III val (train_face splits them
    off inside their face sets) and the ob-genres tablets dropped for having only detail photos."""
    return ob_val_pids() | ur3_val_pids() | set(json.loads(require_frozen(bench("ob_genres_v0.json", must_exist=False)).read_text(
        encoding="utf-8")).get("dropped_detail_photo_only") or [])


def lm_source_ids(build: dict) -> set[str]:
    """Every text id an LM's build could have read, from its recorded recipe (lm.build, build_signlm.py): the corpus
    texts of its periods and genre in its CDLI snapshot (corpus.select, exactly as the build selects them) and the ids
    of its --texts files. The LM was fitted on a subset of these, so an id outside them cannot be in it. A build that
    does not record its snapshot (the LMs before 2026-11-27's v3), or a --texts file that is gone, stops the caller:
    the pool cannot be proven (rule 4)."""
    from cuneiform import corpus as C
    missing = [k for k in ("period", "genre", "texts", "cdli_snapshot") if k not in (build or {})]
    if missing:
        raise ValueError(f"lm.build lacks {missing}: its source texts cannot be listed")
    out = {p for per in build["period"].split(",")
           for p in C.select(period=per.strip(), genre=build["genre"] or None, snapshot=build["cdli_snapshot"])}
    for f in build["texts"]:
        with open(require_frozen(repo_path(f)), encoding="utf-8") as fh:
            out |= {json.loads(ln)["pid"] for ln in fh if ln.strip()}
    return out


def lm_eval_ids(sealed: str | None = None) -> set[str]:
    """Every id the LM guard protects: the evaluation tablets (eval_pids, the val sets, the carved-out tests) and the
    released ones (lm_exclusion_problem's default eval_ids), with the sealed sets' tablets and relatives under the guard
    version SEALED (sealedsets.exclusions). None (the default): the view the relatives file in force keyed its
    evaluation tablets with (sealedview.eval_sealed: v4 for frozen_relatives v4 and v5, which were built over it; a
    table from I-541 on records v5), so the read guard, the clean subset and the relatives test read the table's own
    keys. v4: every text a sealed set's frozen file names, its composition relatives too; v5: the tablets, their
    same-object records and near-verbatim texts only. A new relatives table keys its evaluation tablets with v5
    (I-541): under v4 a sealed tablet's composition-only relative became an evaluation tablet whose own records then
    left training, against the policy that other manuscripts of a composition train."""
    return (eval_pids() | ob_val_pids() | ur3_val_pids() | ur3_test2_pids() | ob_letters_test_pids()
            | mb_kassite_val_pids() | mc_ob_val2_pids() | released_pids()
            | _SS.exclusions(CATALOGUE, bench, _SV.eval_sealed(bench) if sealed is None else sealed)
            | set().union(*(set(ids) for _c, _r, ids, _s in external_sets())))


# The LM's source-id pool frozen beside it (IDEAS I-269): lm_source_ids rebuilds the pool from the CDLI snapshot (210 MB
# of catalogue and ATF, 78,852 texts for the Ur III v3 LM) on every read, so a read needed the snapshot even for a photo
# in no evaluation set. <lm stem>.sources.json holds the pool, its SHA-1 and the SHA-1 of the LM file it belongs to;
# build_signlm.py writes it at build time and records the pool's SHA-1 in lm.build (source_ids_sha1), and
# python -m cuneiform.lm_source_sidecars wrote it for the LMs built before, from their snapshot. lm_read_problem reads it; a
# sidecar that does not match its LM stops, and the snapshot is used instead only on request (LM_SOURCES_FROM_SNAPSHOT=1,
# printed in the guard's line).
LM_SOURCES_SUFFIX = ".sources.json"
LM_SOURCES_FROM_SNAPSHOT_ENV = "LM_SOURCES_FROM_SNAPSHOT"


def lm_sources_path(lm_path: str | Path) -> Path:
    p = Path(lm_path)
    return p.with_name(p.stem + LM_SOURCES_SUFFIX)


def _source_recipe(build: dict) -> dict:
    return _LC.source_recipe(build, LM_RECIPE_KEYS, _SS.stamp(bench, "v5") if "lm_coverage" in build else None)


def write_lm_sources(lm_path: str | Path, build: dict, ids: Iterable[str], how: str) -> Path:
    """Write LM_PATH's sidecar: the source-id pool IDS of its BUILD's recipe (LM_RECIPE_KEYS), the pool's SHA-1, the LM
    file's SHA-1 and HOW the pool was listed. Written after the LM file, so it names the bytes it belongs to."""
    ids = sorted(set(ids))
    return _LC.write_source(lm_sources_path(lm_path), Path(lm_path), _source_recipe(build), ids, how)


def read_lm_sources(lm_path: str | Path, build: dict) -> set[str]:
    """The source-id pool of the LM at LM_PATH from its sidecar, checked: the ids against their recorded SHA-1 (and
    against lm.build source_ids_sha1 when the build recorded it), the recorded LM SHA-1 against the file, the recipe
    against BUILD's. Any mismatch stops (ValueError): a sidecar of another LM or another pool is never used."""
    f = lm_sources_path(lm_path)
    d = json.loads(f.read_text(encoding="utf-8"))
    ids = d["ids"]
    bad = []
    if _ids_sha(ids) != d["source_ids_sha1"] or len(ids) != d["n"]:
        bad.append("its ids do not match their recorded SHA-1 / count")
    if build.get("source_ids_sha1") not in (None, d["source_ids_sha1"]):
        bad.append(f"lm.build records pool SHA-1 {build['source_ids_sha1'][:10]}, the sidecar {d['source_ids_sha1'][:10]}")
    if _LC.file_sha1(Path(lm_path)) != d["lm_sha1"]:
        bad.append(f"it belongs to LM file SHA-1 {d['lm_sha1'][:10]}, not this file's")
    rec = _source_recipe(build)
    if rec != d["recipe"]:
        bad.append(f"its recipe {d['recipe']} is not the LM's {rec}")
    if bad:
        raise ValueError(f"{f}: " + "; ".join(bad) + f". Rewrite it (python -m cuneiform.lm_source_sidecars {lm_path}) or check "
                         f"the LM from the CDLI snapshot with {LM_SOURCES_FROM_SNAPSHOT_ENV}=1")
    return set(ids)


# {evaluation id: its near-copies} as the LM guard checks them (lm_exclusion_problem; lmbuild.held_tablets, I-436): the
# lists up to near_copies_version(near_copies), each external set's twins and near-copies (I-289), mc-ob-val2's (I-385)
# and the new periods' frozen near-copies (I-541 D6), independent of the version of the global list.
def lm_guard_near_copies(near_copies: str | None = None, *, _period_copies: dict[str, set[str]] | None = None
                         ) -> dict[str, set[str]]:
    if _period_copies is None:
        _period_copies, _ = _LS.period_lm_links(bench, _SS.near_text)
    return _LS.merge_lm_links(near_copies_upto(near_copies), *(external_set_twins(code) for code in EXTERNAL_SETS),
                              mc_ob_val2_near(), _LS.mc_ob_val2_v7_pairs(bench, NEAR_COPY_VERSIONS, mc_ob_val2_pids()),
                              _period_copies)


def lm_exclusion_problem(excluded: Iterable[str] | None, tablet_ids: Iterable[str], lm_name: str = "the LM",
                         allow_unrecorded: bool = False, eval_ids: set[str] | None = None,
                         near_copies: str | None = None, source_ids: Iterable[str] | None = None,
                         same_object: str | None = None) -> str | None:
    """Why a sign LM may not decode these tablets, or None (face_infer stops on it). Every evaluation tablet read must
    be in the LM's recorded exclusions, or its text is in the LM (two old MB LMs lack MB val2, §86 item 21). An LM that
    records no exclusions passes only when allowed explicitly (LM_UNRECORDED=1). View pseudo-tablets (<pid>__v<k>)
    count as their tablet. The near-copies of those tablets (lm_near_copies) must be excluded too: an LM named in
    LEGACY_LMS (built before the list) only prints a warning, any other LM is refused (§86 item 47). near_copies: the
    near-copy version checked (near_copies_version: argument, $NEAR_COPIES, default the list in force; cumulative, so v2 checks
    v1 | v2). source_ids (lm_source_ids of the LM's build, for the strict check of an LM against every frozen set):
    an evaluation tablet or near-copy outside them cannot be in the LM and needs no recorded exclusion (an Ur III LM
    need not list the MB test); any one inside them must still be excluded, so an LM that holds an evaluation text
    is refused as before. same_object (same_object_version: argument, $LM_SAME_OBJECT, default "none"): "v4" also
    requires the other records of each tablet read (museum twins v4) to be excluded, as near-copies are."""
    ev_all = eval_ids if eval_ids is not None else lm_eval_ids()
    ev = read_ids(tablet_ids) & ev_all             # an external set's read unit counts as its text (I-289)
    src = None if source_ids is None else set(source_ids)
    if not ev:
        return None
    if excluded is None:
        return None if allow_unrecorded else (
            f"{lm_name} records no exclusions and {len(ev)} evaluation tablets are read: rebuild it with recorded "
            "exclusions, or set LM_UNRECORDED=1 if its build is known to leave them out")
    omitted = set(excluded)
    missing = (ev if src is None else ev & src) - omitted
    if missing:
        return (f"{lm_name} does not exclude {len(missing)} of the evaluation tablets read (e.g. {sorted(missing)[:3]}): "
                "their text is in the LM")
    copies, records = _LS.period_lm_links(bench, _SS.near_text)
    near = lm_guard_near_copies(near_copies, _period_copies=copies)
    held = _LS.held_lm_links(near, ev, omitted, src)
    if held:
        msg = (f"{lm_name} does not exclude the near-copies of {len(held)} of the evaluation tablets read (e.g. "
               f"{', '.join(f'{t}: {sorted(c)[:2]}' for t, c in sorted(held.items())[:3])}; benchmark/"
               f"{near_copies_rule(near_copies)}): "
               "their text may be in the LM under another id (FINDINGS 86 item 47)") + _LS.mc_ob_val2_v7_note(
                   held, _LS.mc_ob_val2_v7_pairs(bench, NEAR_COPY_VERSIONS, mc_ob_val2_pids()))
        msg += _LS.period_lm_note(held, copies)
        if Path(str(lm_name)).name not in LEGACY_LMS:
            return msg
        print(f"WARNING: {msg}. Built before the near-copy list, so it is allowed (evalsets.LEGACY_LMS; rebuild: "
              "IDEAS I-113); report these tablets apart (scripts/studies/lm_near_copies.py audit).", file=sys.stderr)
    so = same_object_version(same_object)
    if SAME_OBJECT_VERSIONS[so] is None:
        return None
    tw = museum_twins_strict(SAME_OBJECT_VERSIONS[so], records)
    held = _LS.held_lm_links(tw, ev, omitted | ev_all, src)
    if not held:
        return None
    msg = (f"{lm_name} does not exclude the other records of {len(held)} of the evaluation objects read (e.g. "
           f"{', '.join(f'{t}: {sorted(c)[:2]}' for t, c in sorted(held.items())[:3])}; benchmark/"
           f"{SAME_OBJECT_VERSIONS[so]}, {SAME_OBJECT_ENV}={so}): the object's text may be in the LM under another "
           f"record (IDEAS I-252){_LS.period_lm_note(held, records)}")
    if Path(str(lm_name)).name in LEGACY_LMS:
        print(f"WARNING: {msg}. A legacy LM (evalsets.LEGACY_LMS): allowed; report these tablets apart.", file=sys.stderr)
        return None
    return msg


# The same-object check of an LM (IDEAS I-252), chosen like the near-copy list: by argument or $LM_SAME_OBJECT. "none"
# checks nothing more; "v4" also refuses an LM whose source texts hold another record of a tablet read
# (benchmark/museum_key_twins_v4.json "twins", v1 | v2 | v3) that its exclusions lack. An unset one is the check in
# force, DEFAULT_SAME_OBJECT: "none" until I-506 (2026-12-06), v6 since (every period's recipe had named v6 since
# F-0184, 2026-12-05, and the recipe holds no guard version since I-506); face_infer records the version it checks under
# in config.json env, and a config without it was checked under none (cuneiform.nearcopyflip). A read of an older LM
# that the check refuses names its version explicitly ($LM_SAME_OBJECT, a recorded guard exception). The strict check
# of every LM against every frozen set (tests/leakage/test_lm_near_copies_v2.py, slow) runs both.
SAME_OBJECT_VERSIONS = {"none": None, "v4": "museum_key_twins_v4.json", "v5": "museum_key_twins_v5.json",
                        "v6": "museum_key_twins_v6.json"}
SAME_OBJECT_ENV = "LM_SAME_OBJECT"
DEFAULT_SAME_OBJECT = "v6"


def same_object_version(version: str | None = None) -> str:
    """The same-object version an LM check uses: `version`, else $LM_SAME_OBJECT, else DEFAULT_SAME_OBJECT (v6; "none"
    before I-506); an unknown one stops."""
    v = version or _FF.get(SAME_OBJECT_ENV) or DEFAULT_SAME_OBJECT
    if v not in SAME_OBJECT_VERSIONS:
        raise ValueError(f"unknown same-object version {v!r} ({SAME_OBJECT_ENV}): known {sorted(SAME_OBJECT_VERSIONS)}")
    return v


LM_RECIPE_KEYS = ("period", "genre", "texts", "cdli_snapshot")


def lm_read_problem(lm: Any, tablet_ids: Iterable[str], lm_name: str = "the LM", allow_unrecorded: bool = False,
                    near_copies: str | None = None,
                    same_object: str | None = None) -> tuple[str | None, str]:
    """(why the sign LM `lm` may not decode TABLET_IDS or None, how it was checked): the reader's LM guard (face_infer,
    IDEAS I-261 row 3). lm_exclusion_problem with the LM's source texts (lm_source_ids) when its build records its
    recipe (every LM from 2026-11-27's v3 on), as the strict check of every LM against every frozen set does; an LM
    whose build records no recipe (no cdli_snapshot: the v2 LMs and older) is checked without them, the stricter check
    (every evaluation tablet read, near-copy and other record must be in its exclusions). A recipe whose --texts file
    is gone stops (lm_source_ids). near_copies / same_object: as lm_exclusion_problem ($NEAR_COPIES, $LM_SAME_OBJECT).
    The source texts come from the LM's sidecar (read_lm_sources; LM_NAME is the LM's path), never silently from the
    snapshot: without a sidecar the guard stops unless LM_SOURCES_FROM_SNAPSHOT=1 (IDEAS I-269). A read with no
    evaluation tablet needs no pool and passes, as lm_exclusion_problem would."""
    build = getattr(lm, "build", None) or {}
    if "lm_coverage" in build:
        try:
            _LC.verify_stamp(build, _SS.stamp(bench, "v5"))
        except ValueError as exc:
            return str(exc), "supplemental LM measurement"
    nc, so = near_copies_version(near_copies), same_object_version(same_object)
    ev = read_ids(tablet_ids) & lm_eval_ids()
    if not ev:                  # no evaluation tablet read: nothing to check, so no source pool is needed (I-269)
        return None, (f"LM guard {Path(str(lm_name)).name}: near-copies {nc}, same-object {so}, no evaluation tablet "
                      "read (source texts not needed)")
    if all(k in build for k in LM_RECIPE_KEYS):
        side = lm_sources_path(lm_name) if Path(str(lm_name)).is_file() else None
        if side is not None and side.exists():
            src = read_lm_sources(lm_name, build)
            how = (f"with its {len(src)} source texts (recipe: {build['period']}, CDLI {build['cdli_snapshot']}; "
                   f"{side.name}, SHA-1s checked)")
        elif _FF.get(LM_SOURCES_FROM_SNAPSHOT_ENV):
            src = lm_source_ids(build)
            how = (f"with its {len(src)} source texts (recipe: {build['period']}, CDLI {build['cdli_snapshot']}; "
                   f"rebuilt from the CDLI snapshot: {LM_SOURCES_FROM_SNAPSHOT_ENV}=1, no sidecar)")
        else:
            raise ValueError(f"{lm_name}: no {lm_sources_path(lm_name).name} beside the LM (its source-id pool, "
                             f"IDEAS I-269): write it with python -m cuneiform.lm_source_sidecars {lm_name}, or check the LM from "
                             f"the CDLI snapshot with {LM_SOURCES_FROM_SNAPSHOT_ENV}=1")
    else:
        src = None
        how = "without source texts (its build records no recipe: every evaluation id read must be excluded)"
    why = lm_exclusion_problem(getattr(lm, "excluded", None), tablet_ids, lm_name, allow_unrecorded, near_copies=nc,
                               source_ids=src, same_object=so) or _SS.lm_problem(
        (CATALOGUE, bench, lambda i: _SS.table_keys(CATALOGUE, bench, i, museum_keys_union)), read_ids(tablet_ids), getattr(lm, "excluded", None), src,
        (build.get("frozen_relatives") or {}).get("version") or "v4") or _SS.required_problem(
        bench, [c for c, _r, i, _s in (frozen_sets() if _SS.RELATIVES_REQUIRED else ())
                if c in _SS.RELATIVES_REQUIRED and read_ids(tablet_ids) & set(i)], [], build)
    return why, f"LM guard {Path(str(lm_name)).name}: near-copies {nc}, same-object {so}, {how}"


def frozen_sets() -> list[tuple[str, str, list[str], str]]:
    """(set code, role, ids, source file) for every frozen evaluation list (benchmark/README.md): the base sets and
    their forward versions (FORWARD_OF)."""
    base = base_frozen_sets()
    return base + forward_sets({c: (r, ids) for c, r, ids, _s in base})


def forward_sets(base: dict[str, tuple[str, list[str]]], files: tuple[str, ...] | None = None
                 ) -> list[tuple[str, str, list[str], str]]:
    """The forward versions of the FORWARD_SETS files (FORWARD_OF), in file order, each with its base set's role. A
    version's base is a base set or a version of an earlier file (a chain: ob-genres-val -> ob-genres-valv2 ->
    ob-genres-valv3). Together the files must name exactly FORWARD_OF's codes and bases, each code once, and each
    version must be a strict subset of its base, or its base's tablets with the gold of some corrected (the file's
    "gold": a gold version, IDEAS I-367; records.set_gold): anything else stops. FILES: a leading part of
    FORWARD_SETS (what python -m cuneiform.forward_versions derives a later file from)."""
    files = FORWARD_SETS if files is None else tuple(files)
    if files != FORWARD_SETS[:len(files)]:
        raise ValueError(f"{files}: not a leading part of evalsets.FORWARD_SETS {FORWARD_SETS}")
    base, out, seen = dict(base), [], set()
    for f in files:
        d = json.loads(bench(f).read_text(encoding="utf-8"))
        if set(d["sets"]) != set(d["of"]) or d["of"] != {c: FORWARD_OF.get(c) for c in d["of"]} or seen & set(d["of"]):
            raise ValueError(f"benchmark/{f} names {d['of']}, evalsets.FORWARD_OF {FORWARD_OF}")
        for code, b in d["of"].items():
            ids = d["sets"][code]
            if (b not in base or d["roles"][code] != base[b][0]     # a gold version keeps its base's tablets (I-367)
                    or not (set(ids) < set(base[b][1])
                            or (set(ids) == set(base[b][1])
                                and bool(fixed := set(d.get("gold", {}).get(code, {}))) and fixed <= set(ids)))):
                raise ValueError(f"benchmark/{f}: {code} is neither a strict subset of {b} with its role nor its "
                                 "tablets with gold it corrects (\"gold\", IDEAS I-367)")
            out.append((code, base[b][0], ids, f"benchmark/{f}"))
            base[code] = (base[b][0], ids)
        seen |= set(d["of"])
    if files == FORWARD_SETS and seen != set(FORWARD_OF):
        raise ValueError(f"benchmark/{', '.join(FORWARD_SETS)} name {sorted(seen)}, evalsets.FORWARD_OF "
                         f"{sorted(FORWARD_OF)}")
    return out


def forward_chain(code: str) -> list[str]:
    """CODE and the sets it is a forward version of, newest first, down to its base frozen set: ["ob-genres-valv3",
    "ob-genres-valv2", "ob-genres-val"]; [CODE] for a set that is no forward version."""
    out = [code]
    while out[-1] in FORWARD_OF:
        out.append(FORWARD_OF[out[-1]])
    return out


def forward_root(code: str) -> str:
    """The base frozen set a forward version comes from (CODE itself for a base set)."""
    return forward_chain(code)[-1]


# Forward versions (IDEAS I-275, FINDINGS §86 items 115-116; python -m cuneiform.forward_versions): a set less the tablets whose
# photo does not hold the text its gold edits (benchmark/fragment_photo_v0.tsv: fragment_photo, wrong_object), frozen
# 2026-11-30 before any further read and used from the set's next read on: mb-test2v3 by the next MB headline read (its
# single read; mb-test2v2 stays as read), the val versions at their set's next read of record (the reads of record
# name each, cuneiform.records.next_version). A test is never re-scored without them as a headline (post hoc).
# v1 (IDEAS I-325, FINDINGS F-0133; benchmark/reports/census_apart_v0.tsv): the val sets less the tablets the I-315
# worst-tablets census proposed and a re-check of the photos confirmed (gold mostly not on the photo, no sign legible;
# post hoc: gold partial, gold empty), frozen 2026-11-30 before any read of them. ob-genres-valv3 and mb-val3v3 come
# from I-275's versions and replace them as their sets' next read of record before either was read.
# v2 (IDEAS I-325, owner 2026-11-30; frozen 2026-12-01): the four tablets v1 left out as "envelope not photographed"
# return (CDLI photographs each envelope, _e, and the envelope read is unconditional): ur3-val-readv3 (ur3-val-read
# less v1's other two) replaces ur3-val-readv2, and ob-valv2 (which left out only two of them) gives way to ob-val
# itself; neither superseded version was read.
# v3 (IDEAS I-367, owner 2026-12-01; frozen 2026-12-02): the first gold version, nb-ebl-valv2: nb-ebl-val's 150 tablets
# with two gold texts corrected (BM.48770 less the lines of the join BM.49030, which its photo does not show; BM.47185's
# column 4 filed under the reverse, where the photo has it). The corrected texts are the file's "gold" (records.
# set_gold); a read of the version is scored on them (records.run_gold), every other read on the gold files.
# They add no tablet, so eval_pids() and training_exclusions() are their base sets'.
# The files and {version: base} come from the catalogue's records (forward_of; source.file): v0 mb-test2v3, mb-val3v2,
# ob-genres-valv2, mc-ob-val1v2; v1 ur3-val-readv2, ob-valv2, ob-genres-valv3, mb-val3v3, na-valv2; v2 ur3-val-readv3;
# v3 nb-ebl-valv2 (a gold version, records.set_gold). forward_sets() holds them to the files' own "of".
FORWARD_SETS = CATALOGUE.forward_files()
FORWARD_OF = CATALOGUE.forward_of()


def base_frozen_sets() -> list[tuple[str, str, list[str], str]]:
    """frozen_sets() less the forward versions (what python -m cuneiform.forward_versions derives them from): each catalogue
    set that is no forward version or external set, in order, its ids read from its frozen file (setcatalogue
    Catalogue.base_sets: a benchmark file under ROOT, data/<name> under the data root)."""
    return CATALOGUE.base_sets(bench, data_dir())


# Sets defined as subsets of earlier frozen sets (benchmark/multicol_splits_v1.json, 47d20b1226:scripts/data/multicol_v1.py; IDEAS
# I-206, FINDINGS §86 item 66): the tablets of each whose obverse or reverse is in columns (v0 counted seal and edge
# columns), less a documented exclusion list. They add no tablet, so eval_pids() and training_exclusions() are those of
# the sets they come from (v0 stays in SPLITS: frozen first, its tablets stay out of training whatever v1 says).
# Roles: mc-ob-val1 val, mc-ob-test1 test (frozen before mc-ob-test's first read), mc-ur3-val-dev and mc-ur3-test-dev
# dev (mc-ur3-test was read three times), ur3-test2-mc test (the Ur III multi-column test).
SUBSET_OF = CATALOGUE.subset_of()      # the catalogue's subset_of: mc-ob-val1, mc-ob-test1, mc-ur3-val-dev, mc-ur3-test-dev,
#                                         ur3-test2-mc (each from multicol_splits_v1.json)


# --- model lineage (IDEAS I-208, FINDINGS §86 item 63 (b)) -----------------------------------------------------------
# A warm-started model carries what its ancestors trained on: ur3-face-00..02 trained on faces_ur3 (131 of Ur III test2's
# 186 tablets), ob-face-00 on faces_ob (118 of the 120 OB letters), and every later OB, MB and NB model descends from
# them. train_face.py's own guards see only the rows a run trains on, so a read of a guarded set walks the whole
# lineage: meta.json "lineage" (train_face.py writes it since 2026-11-26), else data/models/lineage_backfill.json
# (reconstructed for the older models from jobs/, logs/ and FINDINGS), else the lineage is unknown.
LINEAGE_BACKFILL: Path | None = None    # None: <data dir>/models/lineage_backfill.json (CUNEIFORM_DATA, as the models)
# Weights from outside this pipeline that a model may start from. They hold none of our training sets by id; what they
# were trained on is recorded here instead of being checked (an unlisted file is unknown lineage).
EXTERNAL_WEIGHTS = {
    "detr173_slim.pth": "eBL Deformable DETR sign detector (Zenodo record 17395154, 2025; scripts/ext/EBL_DETR_SETUP.md): "
                        "ImageNet R50 fine-tuned on eBL photos with sign boxes, never with our transliterations "
                        "(FINDINGS §66 as corrected 2026-11-28, I-257: 4 of test150, 4 of OB val, 1 of MB test are photographed "
                        "by eBL, and 0, 1, 1 hand-annotated; the eBL-photo sets NB, NA and mb-kassite-val mostly are photographed). "
                        "The same detector scales every read, so its trunk adds no exposure a read does not already have",
    "convnext_tiny_22k_224.pth": "ConvNeXt-T pretrained on ImageNet-22k classification (Liu et al. 2022; "
                                 "facebookresearch/ConvNeXt, cuneiform.cnxface.WEIGHTS; IDEAS I-081): trained on "
                                 "image class labels, never with our transliterations. Whether ImageNet-22k holds "
                                 "photos of tablets in our sets is not checked",
    "convnext_small_22k_224.pth": "ConvNeXt-S pretrained on ImageNet-22k classification (Liu et al. 2022; "
                                  "facebookresearch/ConvNeXt, cuneiform.cnxface.SIZES; IDEAS I-403): as ConvNeXt-T's "
                                  "entry. Whether ImageNet-22k holds photos of tablets in our sets is not checked",
    "convnext_base_22k_224.pth": "ConvNeXt-B pretrained on ImageNet-22k classification (Liu et al. 2022; "
                                 "facebookresearch/ConvNeXt, cuneiform.cnxface.SIZES; IDEAS I-403): as ConvNeXt-T's "
                                 "entry. Whether ImageNet-22k holds photos of tablets in our sets is not checked",
    # a generic file name (a Hugging Face folder's weights): listed by folder/name, never by "model.safetensors" alone
    "convnext-tiny-pretrain-lvd1689m/model.safetensors": "DINOv3 ConvNeXt-T (Meta; Hugging Face facebook/dinov3-convnext-"
                                                         "tiny-pretrain-lvd1689m, pinned by SHA-256 in "
                                                         "cuneiform.cnxface.INITS; IDEAS I-406): pretrained on "
                                                         "LVD-1689M web images (the DINOv3 README), never with our "
                                                         "transliterations. Whether LVD-1689M holds photos of tablets "
                                                         "in our sets is not checked",
    "hf_rtdetr_v2_r18vd/model.safetensors": "RT-DETR v2 r18vd COCO checkpoint (Hugging Face PekingU/rtdetr_v2_r18vd at "
                                            "the revision and SHA-256 cuneiform.coldet pins; IDEAS I-349): the column "
                                            "detector's start, an object detector of COCO's 80 classes, never trained "
                                            "with our tablets' labels. Whether COCO holds photos of tablets in our sets "
                                            "is not checked",
}


def external_weight(p: str) -> str | None:
    """The EXTERNAL_WEIGHTS key of a recorded weight file: its name, else its folder/name (a file with a generic name,
    such as a Hugging Face folder's model.safetensors, is listed that way); None when it is not listed."""
    q = recorded_path(p)
    return next((k for k in (q.name, "/".join(q.parts[-2:])) if k in EXTERNAL_WEIGHTS), None)
# Sets a model is refused on when its lineage trained on them (face_infer.py, recog_infer.py): the tests and the
# Kassite MB val. The carved-out three (taken out of an existing training pool on 2026-11-25) are also
# refused on a near-copy of a read tablet anywhere in the lineage; for the sets frozen earlier a near-copy only warns
# (every training set they could hold one in was built before the near-copy list, §86 item 48), as
# lm_exclusion_problem does for legacy LMs.
# mb-test2v2 (I-230) is carved out too: 15 of its tablets come from data/train_mb3, a training pool never trained on.
# mb-val and mb-val2 are guarded since part of them was released to training (RELEASE_FILES): a model trained on the
# release is refused on them, as on mb-test; models trained before keep their reads.
# nb-cdli-val (I-242) was drawn on 2026-11-28 from CDLI NB tablets no training set holds; like mb-test2v2's additions it
# is guarded as carved out, so a near-copy or another record of one of its tablets in a lineage stops its read.
# na-val and na-test (I-231), drawn the same day from Neo-Assyrian texts no training set holds, are guarded the same way.
# nb-cdli-test2 (I-372, 2026-12-02), drawn from CDLI NB tablets no model's lineage and no training set holds, likewise.
# The lists come from the catalogue's "guard" (IDEAS I-441), in its order:
#   carved-out  CARVED_OUT_SETS: ur3-test2, ob-letters-test, mb-kassite-val, mb-test2v2, nb-cdli-val, na-val, na-test,
#               nb-cdli-test2, mc-ob-val2 (I-385: carved out of the unused OB multi-column pool) and the forward
#               versions mb-test2v3, na-valv2 (guarded as their bases); iclr34, external, likewise
#   released    RELEASED_SETS_GUARDED: mb-val, mb-val2, mb-val3 (MB's decision val, drawn from tablets held out since the
#               first MB split; a model trained on any of them is refused on it like on the released sets' own tablets)
#               and mb-val3's forward versions mb-val3v2, mb-val3v3
#   guarded     the other tests frozen before 2026-11-25: ur3-t150, ob-tierb, ob-genres, mb-test, mb-test2,
#               nb-ebl-test, nb-cdli-test, mc-ur3-test, mc-ob-test, mc-ob-test1, ur3-test2-mc
# LINEAGE_GUARDED is all of them, the external sets last.
CARVED_OUT_SETS = CATALOGUE.guarded("carved-out")
RELEASED_SETS_GUARDED = CATALOGUE.guarded("released")
LINEAGE_GUARDED = CATALOGUE.lineage_guarded()
# iclr34 (IDEAS I-289): the external benchmark (EXTERNAL_SETS below), guarded as a carved-out set: its texts' twins and
# near-copies in a lineage stop its read, as an unknown part that could hold one does
# The dev subsets mc-ur3-val-dev / mc-ur3-test-dev are not guarded themselves; their tablets are v0's, so a read of
# mc-ur3-test-dev still meets mc-ur3-test's guard (a model whose lineage trained on them is leakage, dev or not).
UNKNOWN_OK_ENV = "LINEAGE_UNKNOWN_OK"


def repo_path(p: str | Path) -> Path:
    """A path recorded relative to the repository (a lineage's "data/faces_ob", a run config's FACES_DIR
    "data/ext/detr_in/ob_val"): data/... resolves under the data root (CUNEIFORM_DATA, as eval_pids), anything else
    under the repository, never against the working directory (IDEAS I-229). An absolute path is returned as it is.
    A backslash is a separator on every OS: paths recorded on Windows ("data\\models\\ob-face-17" in a model's
    meta.json) resolve on Linux too, where pathlib would read them as one file name (IDEAS I-280)."""
    q = Path(p)
    if q.is_absolute() or PureWindowsPath(p).drive:    # C:\...: a Windows path, kept as it is
        return q
    parts = [x for x in str(p).replace("\\", "/").split("/") if x not in ("", ".")]
    if parts and parts[0] == "benchmark":        # a stable benchmark name: the file in its role folder (I-287)
        return _BF.resolve_argument(ROOT.joinpath(*parts), ROOT)
    if parts and parts[0] in ("runs", "jobs"):    # a run or a job file wherever the archive filed it (I-369)
        from cuneiform.paths import repo_files as AR
        return AR.resolve(ROOT.joinpath(*parts), ROOT)
    return data_dir().joinpath(*parts[1:]) if parts and parts[0] == "data" else ROOT.joinpath(*parts)


_resolve = repo_path


def recorded_path(p: str | Path) -> PurePosixPath:
    """A path as a record holds it (a run's config.json "model" or "lm"/"path", its env FACES_DIR, a meta.json
    "averaged_from"), with a backslash read as a separator on every OS, as repo_path reads it: its .name, .stem,
    .parent and .parts are those of the path its writer meant, also off Windows, where the .name of a Path of
    "data\\models\\x" is the whole string (IDEAS I-284). For naming and comparing; to open the file, resolve it with repo_path."""
    return PurePosixPath(str(p).replace("\\", "/"))


def repo_relative(p: Path | str) -> str:
    """A path as a lineage records it: relative to the repository (data/... for the data root) when it is inside."""
    q = Path(p)
    if not q.is_absolute():
        return q.as_posix()
    # runs/ and logs/ before ROOT: in a job worktree (IDEAS I-318) they are junctions, so a resolved path under them
    # is not under the resolved worktree
    from cuneiform.paths import repo_files as AR
    for base, pre in ((data_dir(), "data"), (AR.runs_root(ROOT), "runs"), (ROOT / "logs", "logs"), (ROOT, "")):
        try:
            r = q.resolve().relative_to(base.resolve()).as_posix()
            return AR.stable_path(f"{pre}/{r}") if pre else r     # a run by its stable name (runs/<name>/...)
        except ValueError:
            continue
    return q.as_posix()


_DIR_PIDS: dict[str, tuple[set[str], int]] = {}
# The row file of a data dir a lineage records, one row per training item, each with its "pid": a face or line-strip
# set's index.jsonl, or a column detector's label set's labels.jsonl (python -m cuneiform.column_labels,
# scripts/studies/i349_hand_columns.py; IDEAS I-384). A dir holding both is ambiguous and stops (rule 4).
INDEX_FILES = ("index.jsonl", "labels.jsonl")


def index_file(d: Path | str) -> Path | None:
    """The row file (INDEX_FILES) of data dir D, or None when it has none (gone, or not a data dir)."""
    have = [Path(d) / f for f in INDEX_FILES if (Path(d) / f).is_file()]
    if len(have) > 1:
        raise ValueError(f"{d} holds both {' and '.join(INDEX_FILES)}: which rows it trained on is ambiguous")
    return have[0] if have else None


def dir_pids(d: Path) -> tuple[set[str], int]:
    """(tablet ids, rows) of a data dir's row file (index_file: face sets and line-strip sets, index.jsonl; a column
    detector's labels, labels.jsonl; every row carries "pid"). A dir without one stops (FileNotFoundError)."""
    key = str(Path(d).resolve())
    if key not in _DIR_PIDS:
        f_ = index_file(d)
        if f_ is None:
            raise FileNotFoundError(f"{d}: no {' or '.join(INDEX_FILES)}")
        pids, n = set(), 0
        with open(f_, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    pids.add(json.loads(ln)["pid"]); n += 1
        _DIR_PIDS[key] = (pids, n)
    return _DIR_PIDS[key]


def dir_fingerprint(d: Path) -> dict:
    """{"rows", "pids", "pid_sha1"} of a data dir: row count, tablet count and a SHA-1 of the sorted tablet ids."""
    import hashlib
    pids, n = dir_pids(d)
    return {"rows": n, "pids": len(pids), "pid_sha1": hashlib.sha1("\n".join(sorted(pids)).encode()).hexdigest()}


def _id_file(p: str | None) -> dict[str, Any] | None:
    """{"file", "n", "sha1"} of the id list file P (its distinct ids, sorted), None for no file."""
    if not p:
        return None
    import hashlib
    ids = sorted(set(_BF.resolve_argument(p).read_text(encoding="utf-8").split()))
    return {"file": repo_relative(p), "n": len(ids), "sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest()}


def _backfill_path() -> Path:
    return LINEAGE_BACKFILL or data_dir() / "models" / "lineage_backfill.json"


def _backfill() -> dict:
    return json.loads(require_frozen(_backfill_path()).read_text(encoding="utf-8"))["models"]


def model_lineage(model_dir: Path | str, _seen: frozenset = frozenset()) -> dict:
    """The lineage of a model: {"model", "source" (meta.json | backfill | unknown), "data": [{"dir", ...}], "crnn_init",
    "face_init", "encoder_init", "exclude_pids", "ancestors": [lineage of each init]}. meta.json's own lineage is used
    as written (it holds its ancestors, copied at training time); a backfill entry's inits are resolved here. A model in
    neither is {"model", "source": "unknown", "why"}."""
    md = Path(model_dir)
    name = md.name
    if name in _seen:
        return {"model": name, "source": "unknown", "why": "lineage loops back to itself"}
    from . import ondisk as OD
    meta = md / "meta.json"
    if meta.exists():
        m = OD.ModelMeta.read(meta).as_dict()
        if "lineage" in m:
            return {**m["lineage"], "model": name, "source": "meta.json"}
    bf = _backfill().get(name)
    if bf is None:
        return {"model": name, "source": "unknown",
                "why": f"no lineage in {repo_relative(meta)} and no entry in {repo_relative(_backfill_path())}"}
    if bf.get("planned") and meta.exists():   # written from a job script before training: trusted only when it
        from .plannedlineage import reproduced_n_train          # reproduces the run's n_train (IDEAS I-445)
        got = reproduced_n_train(bf, OD.ModelMeta.read(meta).as_dict(), _resolve)
        if got is not True:
            return {"model": name, "source": "unknown", "why": "its backfill entry was written before training and "
                    f"does not reproduce meta.json n_train ({got})"}
    out = {"model": name, "source": "backfill", **{k: v for k, v in bf.items() if not k.startswith("_")},
           "ancestors": []}
    for k in ("crnn_init", "face_init"):
        v = bf.get(k)
        for i in (v if isinstance(v, list) else [v]):     # a list: one of these, so every one is walked
            if i and i != "unknown":
                out["ancestors"].append(model_lineage(_resolve(i), _seen | {name}))
    return out


def record_lineage(data_dirs: Iterable[str | Path], crnn_init: str | Path | None = None,
                   face_init: str | Path | None = None, encoder_init: str | Path | None = None,
                   exclude_pids: str | None = None,
                   production: dict | None = None, frozen_val_held_out: bool = True) -> dict:
    """What train_face.py (and train_coldet.py, through coldet.lineage) writes to meta.json "lineage": every data dir
    with its fingerprint, the inits, the EXCLUDE_PIDS file, and "ancestors": the lineage of each init, copied, so the
    record is transitive. `production` (IDEAS I-212) marks a production reader; it is copied into every descendant's
    ancestors. frozen_val_held_out=False (IDEAS I-384: a trainer that, unlike train_face.py's FROZEN_VAL split, holds
    no frozen val set out, such as the column detector's) is written as "frozen_val_held_out": false, and
    lineage_problem then checks a read of every frozen set, val included, against this lineage."""
    lin = {"data": [{"dir": repo_relative(d), **dir_fingerprint(Path(d))} for d in data_dirs],
           "crnn_init": repo_relative(crnn_init) if crnn_init else None, "face_init": repo_relative(face_init) if face_init else None,
           "encoder_init": repo_relative(encoder_init) if encoder_init else None, "exclude_pids": _id_file(exclude_pids),
           "ancestors": [model_lineage(Path(i)) for i in (crnn_init, face_init) if i]}
    if production:
        lin["production"] = production
    if not frozen_val_held_out:
        lin["frozen_val_held_out"] = False
    return lin


def _held_out(model: str, like: str | None = None) -> tuple[set[str], set[str]]:
    """(tablets a model kept out of training: its meta.json val_pids and sel_pids; those its kept checkpoint was
    chosen on: all of them unless KEEP=last), read from data/models/<model>, or from data/models/<like> for a
    checkpoint of another run (backfill "held_out_like"); empty when there is no meta.json (then every tablet of its
    dirs counts as trained on)."""
    from . import ondisk as OD
    p = data_dir() / "models" / (like or model) / "meta.json"
    if not p.exists():
        return set(), set()
    m = OD.ModelMeta.read(p).as_dict()
    held = set(m.get("val_pids") or []) | set(m.get("sel_pids") or [])
    return held, (set() if m.get("keep") == "last" else held)


def _ids_sha(ids: Iterable[str]) -> str:
    return _LC.ids_sha(ids)


def _ids_of(p: Path) -> set[str] | None:
    """Tablet ids of a data dir (its row file, index_file) or of an id list file; None when it is neither (gone, or a
    dir without its row file). A lineage bound that is gone bounds nothing: lineage_exposure reports the part it bounded as
    unknown, so the guard gives its "lineage not known" stop (LINEAGE_UNKNOWN_OK can pass it). Until 2026-11-29 a
    missing bound dir was read as an id-list file and the guard crashed with a raw FileNotFoundError on data/lines_v2
    in a fresh clone, before that stop (IDEAS I-269)."""
    if index_file(p) is not None:
        return dir_pids(p)[0]
    return set(p.read_text(encoding="utf-8").split()) if p.is_file() else None


def _teachers(d: Path) -> list[str]:
    """The models whose reads labelled a pseudo-labelled data dir (d/teachers.json, python -m cuneiform.pseudo_selection; IDEAS
    I-067): a model trained on the dir inherits their lineage, as distillation carries what a teacher learned. Keep
    teachers.json when a dir's images are deleted, like index.jsonl."""
    f = d / "teachers.json"
    return list(json.loads(f.read_text(encoding="utf-8"))["teachers"]) if f.exists() else []


def lineage_exposure(model_dir: Path | str, lineage: dict | None = None) -> dict:
    """Walk a model's lineage: {"trained": {"<model>:<dir>": tablet ids known trained on (less the model's held-out
    split and EXCLUDE_PIDS)}, "possible": {key: (ids it may also have trained on, or None for any tablet; why)},
    "external": [weights], "chain": [model names]}. "possible" holds what is not known: a deleted data dir (its
    "contains_at_least" dirs are known, its "contained_in" pools bound it), a dir whose fingerprint no longer matches
    the record, unknown data, an unknown init or model, an unlisted external weight file. LINEAGE (IDEAS I-404's test
    step): a lineage record in model_lineage's form walked in place of MODEL_DIR's record, for a model a later job
    trains (MODEL_DIR not there yet; a predicted lineage: its data dirs, EXCLUDE_PIDS, held-out split by
    "held_out_like" and its init's lineage), so its hits on a set can be checked before it exists; the run checks the
    model's own record."""
    out: dict[str, Any] = {"trained": {}, "selected": {}, "possible": {}, "external": [], "chain": []}

    def unknown(key: str, why: str, ub: set[str] | None = None) -> None:
        out["possible"][key] = (ub, why)

    def walk(lin: dict[str, Any]) -> None:
        name = lin.get("model", "?")
        out["chain"].append(name)
        if lin.get("source") == "unknown":
            return unknown(f"{name}:*", f"{name}: {lin.get('why', 'lineage unknown')}")
        held, chose = _held_out(name, lin.get("held_out_like"))
        ex = lin.get("exclude_pids")
        if ex:
            f = _resolve(ex["file"] if isinstance(ex, dict) else ex)
            if f.exists() and (not isinstance(ex, dict) or ((rec := _id_file(str(f))) is not None and rec["sha1"] == ex["sha1"])):
                held |= set(f.read_text(encoding="utf-8").split())
            else:
                unknown(f"{name}:exclude_pids", f"{name}: EXCLUDE_PIDS file {f} is missing or changed")
        for d in lin.get("data") or [dict[str, Any](dir="unknown")]:   # none listed: training data unknown
            if d == "unknown" or d.get("dir") == "unknown":            # (a backfill entry's bare "unknown")
                unknown(f"{name}:data", f"{name}: training data unknown")
                continue
            p = _resolve(d["dir"])
            key = f"{name}:{d['dir']}"
            if index_file(p) is None:
                bound = {s: _ids_of(_resolve(s)) for s in [*(d.get("contains_at_least") or []),
                                                           *(d.get("contained_in") or []),
                                                           *(d.get("contained_in_sha1") or {}),
                                                           *(d.get("excluding") or [])]}
                lost = [s for s, v in bound.items() if v is None]       # a bound that is gone bounds nothing
                lb = set().union(*(bound[s] or set() for s in d.get("contains_at_least") or []))
                pools = d.get("contained_in")
                ub = (set().union(*(b for s in pools if (b := bound[s]) is not None))
                      if pools and all(bound[s] is not None for s in pools) else None)
                for s_, sha in (d.get("contained_in_sha1") or {}).items():     # a pool that changed bounds nothing
                    if (got := bound[s_]) is None or _ids_sha(got) != sha:
                        ub = None
                if ub is not None:     # lists its builder always left out (build_line_dataset: test150); a gone list
                    ub -= set().union(*(bound[s] or set() for s in d.get("excluding") or []))   # excludes nothing
                out["trained"][key] = lb - held
                unknown(key, f"{name}: {d['dir']} is gone"
                        + (f" (held at least {', '.join(d['contains_at_least'])})" if d.get("contains_at_least") else "")
                        + (f" (drawn only from {', '.join(pools)})" if pools else " (contents unknown)")
                        + (f"; its bounds {', '.join(lost)} are gone too" if lost else ""),
                        None if ub is None else ub - lb - held)
                continue
            if "pid_sha1" in d and dir_fingerprint(p)["pid_sha1"] != d["pid_sha1"]:
                unknown(key, f"{name}: {d['dir']} changed since its fingerprint was recorded")
            out["trained"][key] = dir_pids(p)[0] - held
            if dir_pids(p)[0] & chose:            # held out, but the kept checkpoint was chosen on them
                out["selected"][key] = dir_pids(p)[0] & chose
            for t in _teachers(p):                # pseudo-labels carry what their teachers trained on (I-067)
                walk(model_lineage(_resolve(t)))
        for k in ("crnn_init", "face_init"):
            if lin.get(k) == "unknown":
                unknown(f"{name}:{k}", f"{name}: {k} unknown")
        enc = lin.get("encoder_init")
        if enc and enc not in ("none", "unknown"):
            ext = external_weight(enc)
            if ext:
                out["external"].append(f"{name}: {ext} ({EXTERNAL_WEIGHTS[ext]})")
            else:
                unknown(f"{name}:encoder_init", f"{name}: encoder_init {enc} is not a listed external weight file")
        elif enc == "unknown":
            unknown(f"{name}:encoder_init", f"{name}: encoder_init unknown")
        for a in lin.get("ancestors") or []:
            walk(a)

    walk(lineage if lineage is not None else model_lineage(model_dir))
    return out


def set_twins() -> dict[str, set[str]]:
    return {"ur3-test2": ur3_test2_twins(), "ob-letters-test": ob_letters_test_twins(),
            "mb-kassite-val": mb_kassite_val_twins(), "mb-test2v2": mb_test2v2_twins(),
            "nb-cdli-val": nb_cdli_val_twins(), "na-val": na_set_twins("na-val"),
            "na-test": na_set_twins("na-test"), "mc-ob-val2": mc_ob_val2_twins(),
            "nb-cdli-test2": _LS.nb_cdli_test2_twins(bench),
            **{c: _LS.period_set_twins(bench, c) for p in _LS.PERIOD_SETS for c in (f"{p}-val", f"{p}-test")}}


# --- external benchmarks (IDEAS I-289) ---------------------------------------------------------------------------------
# A benchmark of someone else's, scored by its own scorer on inputs that are not our photos: iclr34, the ICLR 2027 "From
# Signs to Sequences" source-disjoint whole-side test (FINDINGS §49; 34 HeiCuBeDa rendering sides of 13 CDLI texts). Its
# read units are the sides (runs/_iclr34/tablets/HS_1008b_front), not P-numbers, so until 2026-11-29 the lineage guard
# never saw it: ur3-face-12d, trained on both CDLI faces of all 13 texts, would have read it unchecked (IDEAS I-289,
# rule 8). It is not a frozen set (frozen_sets): the Ur III face sets built before hold its texts, and every frozen-set
# test forbids that. Each external set is a benchmark/ file (scripts/data/iclr34_set.py freeze) holding its texts, the
# map from each read unit to its text, and the texts' twins computed with the frozen sets' tools: near-copies by the
# near-copy list v3 method (both CDLI snapshots, both eBL selections, every data dir's targets, hop 2), other records
# of the object by museum key v1 | v2 and the same-object rule v3 (firm: "twins"; hedged: "possible"). The guards read it
# like a carved-out set: a lineage that trained on a text, a twin or a near-copy (or whose unknown part could hold one)
# stops a read (lineage_problem); an LM that holds a text or a twin stops it (lm_read_problem). Training leaves out the
# whole file (external_exclusions: texts, twins, near-copies, possible) only when a job asks for it (EXCLUDE_PIDS): the
# face sets and LMs of record hold the texts, which is why the reads of record need a clean chain.
EXTERNAL_SETS = CATALOGUE.external_files()     # the catalogue's external sets: {"iclr34": "iclr34_v0.json"}
_EXTERNAL: dict[str, dict] = {}
EXTERNAL_KEYS = ("role", "texts", "units", "twins", "near_copies", "possible")


def external_set(code: str, reread: bool = False) -> dict:
    """benchmark/EXTERNAL_SETS[code], checked: its texts (P-numbers), units ({read unit: text}; every text has a unit),
    and the twins / near_copies / possible tables keyed by its texts. A missing file or key, or a table keyed by an id
    that is not one of its texts, stops (rule 4). It is read once per process; REREAD reads it again (after a freeze
    rewrote it)."""
    if code not in EXTERNAL_SETS:
        raise KeyError(f"{code!r} is not an external set (evalsets.EXTERNAL_SETS: {sorted(EXTERNAL_SETS)})")
    if reread or code not in _EXTERNAL:
        f = bench(EXTERNAL_SETS[code])
        d = json.loads(require_frozen(f).read_text(encoding="utf-8"))
        miss = [k for k in EXTERNAL_KEYS if k not in d]
        if miss:
            raise ValueError(f"{f} lacks {miss} (scripts/data/iclr34_set.py freeze writes them)")
        texts = set(d["texts"])
        if set(d["units"].values()) != texts:
            raise ValueError(f"{f}: its units read {sorted(set(d['units'].values()) ^ texts)[:3]} that are not "
                             "exactly its texts")
        for k in ("twins", "near_copies", "possible"):
            if set(d[k]) - texts:
                raise ValueError(f"{f}: {k} is keyed by ids that are not its texts: {sorted(set(d[k]) - texts)[:3]}")
        _EXTERNAL[code] = d
    return _EXTERNAL[code]


def external_sets() -> list[tuple[str, str, list[str], str]]:
    """(code, role, texts, source file) per external set, as frozen_sets() lists the frozen ones."""
    return [(c, external_set(c)["role"], sorted(external_set(c)["texts"]), f"benchmark/{f}")
            for c, f in EXTERNAL_SETS.items()]


def external_units() -> dict[str, tuple[str, str]]:
    """{read unit: (external set code, its text)} over every external set; a unit in two sets stops."""
    out: dict[str, tuple[str, str]] = {}
    for c in EXTERNAL_SETS:
        for u, p in external_set(c)["units"].items():
            if u in out:
                raise ValueError(f"read unit {u} is in external sets {out[u][0]} and {c}")
            out[u] = (c, p)
    return out


def external_set_twins(code: str) -> dict[str, set[str]]:
    """{text: its twins and near-copies} of an external set (what the lineage and LM guards read; not "possible",
    as museum_twins_possible is not read by the guards), the set's own texts left out."""
    d = external_set(code)
    texts = set(d["texts"])
    return {t: (set(d["twins"].get(t, ())) | set(d["near_copies"].get(t, ()))) - texts for t in sorted(texts)}


def external_exclusions(code: str) -> set[str]:
    """Everything a clean training chain or LM for an external set leaves out: its texts, their twins and near-copies,
    and the possible twins (as training_exclusions leaves out museum_twins_possible with SAME_OBJECT=v4)."""
    d = external_set(code)
    return (set(d["texts"]) | set().union(set(), *map(set, d["twins"].values()))
            | set().union(set(), *map(set, d["near_copies"].values()))
            | set().union(set(), *map(set, d["possible"].values())))


def read_ids(tablet_ids: Iterable[str]) -> set[str]:
    """The tablet ids a read reads: a view pseudo-tablet (<pid>__v<k>) counts as its tablet, and an external set's read
    unit (an iclr34 HeiCuBeDa side) as its text's P-number, so the guards see the text behind a rendering."""
    units = external_units()
    out = set()
    for t in tablet_ids:
        t = re.sub(r"__v\d+$", "", t)
        out.add(units[t][1] if t in units else t)
    return out


# The lineage guard's text and object checks (§86 item 77). LINEAGE_TEXT_COPIES: the near-copy version up to which
# copies of a tablet read count as "near", cumulative (lineage_near_copies: v1 | v2 | ... | that version). It is
# NEWEST_NEAR_COPIES, so a list recorded in NEAR_COPY_VERSIONS reaches the guard in the same commit; an older version
# is read only by explicit request (a job replaying a read under the guard of its time sets it for the check:
# jobs/firstread.py guard_versions). Until 2026-12-02 (IDEAS I-392) it was pinned at v3 and read v1 and v3 alone (the
# hits of v3 alone as "near_v3"), so copies listed only in v2, v4, v5 or v6 passed unseen (I-385: 8 column-detector
# label faces copying 6 scored tablets). LINEAGE_MUSEUM: a trained id that is the same object
# as a tablet read, by an eBL fragment's CDLI number (either way) or by a shared museum-number key (MUSEUM_KEY_RULE,
# v1 | v2, every CDLI snapshot; precomputed for every evaluation id against every catalogue record and every eBL
# fragment of both selections in benchmark/museum_key_twins_v1.json, scripts/studies/lm_near_copies.py freeze_museum,
# so a read needs no catalogue), counts as "same_object". Both are reported like near-copies: they stop a read of a
# carved-out set and warn for the sets frozen earlier, except a CDLI-number link, which is the tablet itself under an
# eBL id and stops every guarded read like a direct hit. The twins file records the ids it compared: a read of a
# frozen-set tablet it never compared (a set frozen after it) stops (museum_twins_gap). v0 (2026-11-26) predates the
# I-230 freeze and never compared mb-test2v2's 15 additions; v1 (2026-11-27) does; v2 (2026-11-28) adds nb-cdli-val;
# v3 (2026-11-28) adds na-val and na-test. v4 (2026-11-28, IDEAS I-252, §86 item 95) adds the v3 same-object records
# (SAME_OBJECT_RULE: museum numbers in CDLI designations, registration spellings, eBL accessions and BM links, eBL notes'
# joins and equations; scripts/studies/same_object_v3.py freeze) to "twins", and keeps hedged ones apart ("possible").
# The guard reads the newest version, as it always has: the v3 twins stop a read of a carved-out set and warn for the
# sets frozen earlier, like the v1 | v2 ones.
LINEAGE_TEXT_COPIES = NEWEST_NEAR_COPIES
LINEAGE_MUSEUM: bool = True       # declared bool: the tests turn it off
MUSEUM_TWINS: str = "museum_key_twins_v4.json"
EBL_SELECTION_FILES = ("ext/ebl_photos/selection.jsonl", "ext/ebl_photos_nb/selection.jsonl")   # under the data root
_EBL_CDLI: dict[str, str] | None = None
_MUSEUM_TWINS: dict[str, set[str]] | None = None
_MUSEUM_COVERED: set[str] | None = None


def ebl_cdli_of() -> dict[str, str]:
    """{eBL fragment id: the CDLI number its selection row carries}, both selections; a missing file stops (rule 4)."""
    global _EBL_CDLI
    if _EBL_CDLI is None:
        out = {}
        for f in EBL_SELECTION_FILES:
            with open(require_frozen(data_dir() / f), encoding="utf-8") as fh:
                for ln in fh:
                    if ln.strip():
                        r = json.loads(ln)
                        if r.get("cdli"):
                            out[r["id"]] = r["cdli"]
        _EBL_CDLI = out
    return _EBL_CDLI


def _museum_file(name: str | None = None) -> dict:
    """benchmark/<name> (default MUSEUM_TWINS) as read, cached per path (a missing file stops)."""
    p = bench(name or MUSEUM_TWINS, must_exist=False)
    if str(p) not in _MUSEUM_FILES:
        _MUSEUM_FILES[str(p)] = json.loads(require_frozen(p).read_text(encoding="utf-8"))
    return _MUSEUM_FILES[str(p)]


_MUSEUM_FILES: dict[str, dict] = {}


def museum_twins(name: str | None = None) -> dict[str, set[str]]:
    """{evaluation id: the other catalogue records and eBL fragments of the same object} (benchmark/MUSEUM_TWINS or
    `name`; a missing file stops): v1 | v2 museum-key twins, and from v4 the v3 same-object records (SAME_OBJECT_RULE)."""
    global _MUSEUM_TWINS
    if name is not None:
        return _LS.add_records({k: set(v) for k, v in _museum_file(name)["twins"].items()}, _museum_by_set(),
                               "museum_twins")
    if _MUSEUM_TWINS is None:
        d = json.loads(require_frozen(bench(MUSEUM_TWINS, must_exist=False)).read_text(encoding="utf-8"))
        _MUSEUM_TWINS = _LS.add_records({k: set(v) for k, v in d["twins"].items()}, _museum_by_set(), "museum_twins")
    return _MUSEUM_TWINS


def museum_twins_strict(name: str | None = None, records: dict[str, set[str]] | None = None) -> dict[str, set[str]]:
    """museum_twins less the v1 | v2 pairs a known flaw of those rules made (the file's "weak_v12": "v1 only" prefix
    folding such as "JRL 0046" ~ "JRL Bedale 46", and v2's case folding of Smith's "Sm 1171" ~ Harvard's "SM 1171"; v4
    on). What the strict same-object check of an LM reads; the lineage guard keeps every pair."""
    weak = {k: set(v) for k, v in (_museum_file(name).get("weak_v12") or {}).items()}
    twins = _LS.merge_lm_links(museum_twins(name), records or {})
    return {e: t - weak.get(e, set()) for e, t in twins.items() if t - weak.get(e, set())}


def museum_twins_possible(name: str | None = None) -> dict[str, set[str]]:
    """{evaluation id: records a hedged note or CDLI's 2022 join_information ties to the same object} (v4 on; {} for
    v0-v3, which have none). Training leaves them out (museum_twin_exclusions); the lineage guard does not read them."""
    return _LS.add_records({k: set(v) for k, v in (_museum_file(name).get("possible") or {}).items()}, _museum_by_set(),
                       "museum_twins_possible")


def museum_twin_exclusions(name: str | None = None) -> set[str]:
    """Every museum twin and possible twin of an evaluation id that is not itself an evaluation id of the file (an OB
    val or Ur III val tablet, which trains inside its face set, or a tablet another set holds, stays where it is) and
    is not a twin of a released tablet (released_pids, I-230: its own text trains, so its twins protect nothing).
    In training_exclusions() with SAME_OBJECT=v4 (IDEAS I-252); a file without "evaluation_ids" or "twins" stops."""
    d = _museum_file(name)
    if "evaluation_ids" not in d or "twins" not in d:
        raise ValueError(f"benchmark/{name or MUSEUM_TWINS} records no evaluation_ids or twins")
    ev, rel = set(d["evaluation_ids"]), released_pids()
    out: set[str] = set()
    for tbl in (d["twins"], d.get("possible") or {}):
        for e, v in tbl.items():
            if e not in rel:
                out |= set(v)
    return out - ev


def museum_covered() -> set[str]:
    """The evaluation ids benchmark/MUSEUM_TWINS compared (its "evaluation_ids"), and those a set frozen after it
    compared itself (MUSEUM_BY_SET: its "museum_compared"); a file without them stops."""
    global _MUSEUM_COVERED
    if _MUSEUM_COVERED is None:
        d = json.loads(require_frozen(bench(MUSEUM_TWINS, must_exist=False)).read_text(encoding="utf-8"))
        if "evaluation_ids" not in d:
            raise ValueError(f"benchmark/{MUSEUM_TWINS} records no evaluation_ids: the guard cannot tell which tablets "
                             "it compared (scripts/studies/lm_near_copies.py freeze_museum <new version>)")
        # a held-out benchmark set compared its tablets itself when frozen: its relatives' records hold every museum
        # twin under the same-object rule in force (cuneiform.sealedsets), and its read guard asks a reader's lineage
        # to have left them all out
        _MUSEUM_COVERED = set(d["evaluation_ids"]) | set().union(set(), *(set(x["museum_compared"]) for x in
                                                                          _museum_by_set())) | _SS.ids(CATALOGUE, bench)
    return _MUSEUM_COVERED


# Sets frozen after benchmark/MUSEUM_TWINS that ran the museum-number comparison themselves when frozen (the same rule,
# MUSEUM_KEY_RULE), recording the ids compared ("museum_compared") and their twins ("museum_twins"; hedged ones, when
# the set's comparison read them, "museum_twins_possible"): the guard reads them beside MUSEUM_TWINS rather than a new
# version of it moving every guard at once (IDEAS I-385, mc-ob-val2). Every twins file read, the guard's and the ones the
# LM's same-object check names (museum_twins(name), museum_twins_possible), carries them (IDEAS I-372: nb-cdli-test2's
# record, benchmark/nb_cdli_test2_museum_v0.json, also holds the newest same-object rule's records, firm and hedged).
MUSEUM_BY_SET = ("multicol_splits_v2.json", "nb_cdli_test2_museum_v0.json", *_LS.PERIOD_SETS.values())   # + I-541 D6


def _museum_by_set() -> list[dict]:
    out = []
    for name in MUSEUM_BY_SET:
        d = json.loads(require_frozen(bench(name, must_exist=False)).read_text(encoding="utf-8"))
        if "museum_compared" not in d or d.get("museum_rule") != MUSEUM_KEY_RULE:
            raise ValueError(f"benchmark/{name}: no museum comparison under rule {MUSEUM_KEY_RULE}")
        out.append(d)
    return out


def museum_twins_gap(read: set[str]) -> set[str]:
    """The frozen-set tablets among `read` that benchmark/MUSEUM_TWINS never compared (a set frozen after the file)."""
    frozen = set().union(set(), *(set(ids) for _c, _r, ids, _s in frozen_sets()))
    return (read & frozen) - museum_covered()


def same_object_ids(read: set[str], ids: set[str]) -> dict[str, set[str]]:
    """{"cdli_link": ids that are an eBL fragment carrying a read tablet's CDLI number, or the CDLI number of a read eBL
    fragment; "museum": ids sharing a museum-number key (v1 | v2) with a tablet read}, read ids left out."""
    cdli_of = ebl_cdli_of()
    linked = {cdli_of[t] for t in read if t in cdli_of} | {f for f, p in cdli_of.items() if p in read}
    out = {"cdli_link": (ids & linked) - read, "museum": set()}
    if LINEAGE_MUSEUM:
        tw = museum_twins()
        bad = set().union(set(), *(tw.get(t, set()) for t in read))
        out["museum"] = (ids & bad) - read - out["cdli_link"]
    return out


def lineage_near_copies() -> dict[str, set[str]]:
    """{evaluation id: near-copies} that the lineage guard reads: every recorded list up to LINEAGE_TEXT_COPIES,
    cumulative (setapart.near_map: cached per version, reader and checkout; the caller must not change it)."""
    return _SA.near_map(lm_near_copies, list(NEAR_COPY_VERSIONS), LINEAGE_TEXT_COPIES, ROOT)


def lineage_hits(model_dir: Path | str, tablet_ids: Iterable[str], exposure: dict | None = None) -> dict:
    """Which of the tablets read a model's lineage trained on: {"direct": {key: tablets read}, "twins": {key: twin
    texts of a carved-out set read (its frozen twin list)}, "near": {key: near-copies of the tablets read in every list
    up to LINEAGE_TEXT_COPIES (lineage_near_copies, per tablet)}, "same_object": {key: ids that
    are the tablet read under another record (eBL CDLI link, tagged "cdli:"; museum key, "museum:")}, "unknown": [why,
    for each unknown part that could hold a tablet read or a twin], "unknown_near": [the same for parts that could hold
    only near-copies or same-object ids], "external", "chain"}. View pseudo-tablets (<pid>__v<k>) count as their
    tablet."""
    ex = exposure or lineage_exposure(model_dir)
    read = read_ids(tablet_ids)
    gap = museum_twins_gap(read) if LINEAGE_MUSEUM and read else set()
    if gap:                                    # rule 4: a stale twins file would pass these reads unchecked
        raise GuardError(reason=f"benchmark/{MUSEUM_TWINS} never compared {len(gap)} frozen-set tablets read (e.g. "
                                f"{sorted(gap)[:3]}): it predates their set; write a new version (scripts/studies/"
                                "lm_near_copies.py freeze_museum) and point evalsets.MUSEUM_TWINS at it",
                         guard="museum-twins", ids=tuple(sorted(gap)))
    twins = set()
    sets = {c: set(ids) for c, _r, ids, _s in frozen_sets()}
    for code, tw in set_twins().items():
        if hit := read & sets[code]:      # a new period's set: only the read tablets' own relatives (it shares tablets)
            twins |= _LS.period_set_twins(bench, code, hit) if code in _LS.PERIOD_CODES else tw
    for code, _r, ids, _s in external_sets():        # an external set's twins and near-copies count as twins (I-289)
        if read & set(ids):
            twins |= set().union(set(), *external_set_twins(code).values())
    twins -= read
    near_all = lineage_near_copies() if read else {}
    near = set().union(set(), *(near_all.get(t, set()) for t in read)) - read - twins
    res = {"direct": {}, "twins": {}, "near": {}, "same_object": {}, "selected": {}, "unknown": [],
           "unknown_near": [], "external": ex["external"], "chain": ex["chain"]}
    for key, pids in ex["selected"].items():   # a checkpoint chosen on tablets read (KEEP=best on its val split)
        if pids & read:
            res["selected"][key] = pids & read
    for key, pids in ex["trained"].items():
        for kind, want in (("direct", read), ("twins", twins), ("near", near)):
            h = pids & want
            if h:
                res[kind][key] = h
        if read:
            so = same_object_ids(read, pids)    # a CDLI-number link is the tablet itself, even if also a near-copy
            h = {f"cdli:{i}" for i in so["cdli_link"]} | {f"museum:{i}" for i in so["museum"] - twins - near}
            if h:
                res["same_object"][key] = h
    for ub, why in ex["possible"].values():
        so = same_object_ids(read, ub) if read and ub is not None else {"cdli_link": set(), "museum": set()}
        if ub is None or ub & (read | twins) or so["cdli_link"]:
            res["unknown"].append(why)
        elif ub & near or so["museum"]:
            res["unknown_near"].append(why)
    return res


def without_frozen_val_held_out(model_dir: Path | str) -> list[str]:
    """The models of a lineage (the model and its ancestors, as model_lineage records them) whose trainer held out no
    frozen val set ("frozen_val_held_out": false: the column detectors, IDEAS I-384). train_face.py holds the frozen
    val sets out by construction (its FROZEN_VAL split), which is why lineage_problem checks only the guarded sets
    (LINEAGE_GUARDED) for a reader, and the frozen vals for direct hits only (I-447); a lineage that holds one of these
    is checked on every frozen set."""
    out: list[str] = []

    def walk(lin: dict) -> None:
        if lin.get("frozen_val_held_out") is False:
            out.append(lin.get("model", "?"))
        for a in lin.get("ancestors") or []:
            walk(a)

    walk(model_lineage(model_dir))
    return out


def guarded_sets_read(tablet_ids: Iterable[str]) -> list[str]:
    """The LINEAGE_GUARDED set codes any of these tablets belongs to (the external sets through their read units)."""
    read = read_ids(tablet_ids)
    return [c for c, _r, ids, _s in frozen_sets() + external_sets() if c in LINEAGE_GUARDED and read & set(ids)]


def sealed_read_problem(tablet_ids: Iterable[str], model_dir: Path | str | None = None) -> str | None:
    """Why MODEL_DIR (the reader, or a line model or detector that reads with it) may not read these held-out
    benchmark tablets (IDEAS I-460; cuneiform.sealedsets.guard), or None: a read under any of a benchmark tablet's
    names, by a model whose lineage did not train with the set's frozen file excluded. No read limit (owner
    2026-12-05); MODEL_DIR None checks nothing. And a read of a set that requires the frozen sets' relatives' guard
    (mc-ob-test1, sealedsets.RELATIVES_REQUIRED) by a lineage trained without it stops (I-474;
    sealedsets.relatives_read_problem)."""
    return (_SS.guard((CATALOGUE, bench, lambda i: _SS.table_keys(CATALOGUE, bench, i, museum_keys_union)), read_ids(tablet_ids),
                      None if model_dir is None else Path(model_dir),
                      (model_lineage, lambda d: _SS.label_teachers(d, _resolve), _resolve, external_weight, data_dir()))
            or _SS.relatives_read_problem(
                bench, frozen_sets(), read_ids(tablet_ids), None if model_dir is None else Path(model_dir),
                (model_lineage, lambda d: _SS.label_teachers(d, _resolve), _resolve, external_weight, data_dir())))


def lineage_problem(model_dir: Path | str, tablet_ids: Iterable[str], unknown_ok: bool | None = None,
                    apart: Path | str | Literal[False] | None = None, every_frozen: bool = False) -> str | None:
    """Why this model may not read these tablets, or None (face_infer.py and recog_infer.py stop on it). Checked only
    when a tablet read belongs to a LINEAGE_GUARDED set, or, for a lineage holding a model trained with no frozen val
    set held out (without_frozen_val_held_out: the column detectors, IDEAS I-384), to any frozen set, val included;
    EVERY_FROZEN checks every frozen set whatever the lineage records (a detector's read: column_detect.py and
    face_infer's COLUMNS=detector pass it, so a detector with no lineage record is unknown on a val read, not unchecked).
    A read of the frozen val sets train_face holds out (OB val, Ur III val) is otherwise checked for direct hits by the
    lineage's face models only (cuneiform.frozenval.read_problem, IDEAS I-447; the CRNN line models' known exposure,
    FINDINGS F-0063 (h), is left out there).
    Any ancestor trained on a tablet read, or on a twin of a
    carved-out set read, stops the read. Near-copies of the tablets read (and unknown parts that could hold only
    near-copies) stop a read of a carved-out set (CARVED_OUT_SETS) and only warn for the sets frozen earlier, whose
    training sets were all built before the near-copy list (§86 items 47-48; report those tablets apart). The same
    holds for other records of a tablet read by museum number; the near-copies are every recorded list's up to
    LINEAGE_TEXT_COPIES (NEWEST_NEAR_COPIES unless a check asks for an older one: lineage_near_copies; IDEAS I-392).
    An eBL fragment carrying a read tablet's CDLI number is that tablet and stops every guarded read (§86 item 77).
    Unknown
    lineage that could hold a tablet read (a model with no record, a gone or changed data dir, an unknown init) stops
    the read unless LINEAGE_UNKNOWN_OK=1 (`unknown_ok`), which the run's config.json records.
    A production reader (IDEAS I-212: production_ancestor) is refused on every frozen set, val and dev included: it
    trained on the vals and the tests already read, and its accuracy is quoted from its held-out recipe model.
    APART (or $LINEAGE_APART when APART is None; False: no override whatever the environment says; IDEAS I-308): a
    frozen report-apart file; a twin, near-copy or other record by museum
    number in the lineage whose every linked tablet read is in it no longer stops the read (lineage_apart_override;
    printed as a WARNING, recorded by face_infer in config.json). A tablet read itself, a CDLI-number link, a checkpoint
    chosen on tablets read and unknown lineage still stop.
    The sets' frozen report-apart pairs (IDEAS I-392, cuneiform.setapart): a near-copy hit on a guarded set read passes
    when it is a frozen copy of every tablet read it copies, printed as a WARNING naming the hits and the lists (and
    recorded by face_infer in config.json "set_report_apart", information only: no measurement changes). Any other
    near-copy hit, of a listed tablet or not, still stops (rule 4).
    A held-out benchmark tablet stops a reader whose lineage trained without its exclusion (sealed_read_problem).
    """
    read = read_ids(tablet_ids)
    frozen = [c for c, _r, ids, _s in frozen_sets() + external_sets() if read & set(ids)]
    prod = production_ancestor(model_dir) if frozen else None
    if (sealed := sealed_read_problem(tablet_ids, model_dir)) or prod:
        return sealed or (f"{Path(model_dir).name} is or descends from the production reader {prod}, which trained on "
                          f"the val sets and the tests already read: it is never scored on a frozen set "
                          f"({', '.join(frozen)}); quote its recipe's held-out model instead (meta.json "
                          "production.accuracy_from; IDEAS I-212)")
    guarded = guarded_sets_read(tablet_ids)
    if frozen and (every_frozen or without_frozen_val_held_out(model_dir)):   # a detector: every frozen set (I-384)
        guarded += [c for c in frozen if c not in guarded]
    if not guarded:      # I-447: a frozen val read: direct hits by the lineage's face models (frozenval.read_problem)
        return _FV.read_problem(Path(model_dir).name, read & (ob_val_pids() | ur3_val_pids()),
                                lambda s: lineage_hits(model_dir, s), lambda: model_lineage(model_dir), data_dir() / "models")
    unknown_ok = bool(_FF.get(UNKNOWN_OK_ENV)) if unknown_ok is None else unknown_ok
    h = lineage_hits(model_dir, tablet_ids)
    name, sets = Path(model_dir).name, ", ".join(guarded)
    # False: explicitly no override, whatever the environment says; None: the environment's
    apart = None if apart is False else _FF.get(LINEAGE_APART_ENV) if apart is None else apart
    if apart is not None:
        h, over = lineage_apart_override(h, read, set(id_list(repo_path(apart))))
        if over:
            print(f"WARNING: {name}: {LINEAGE_APART_ENV}={Path(apart).as_posix()} overrides the lineage guard for "
                  + "; ".join(f"{i} ({', '.join(sorted(t))})" for i, t in sorted(over.items()))
                  + ": those tablets are reported apart (IDEAS I-308)", file=sys.stderr)
    h, over, lists = set_apart_override(h, read, guarded)     # the sets' frozen report-apart lists (I-392)
    _SA.warn(name, sets, over, lists)
    carved = any(c in CARVED_OUT_SETS or c in EXTERNAL_SETS for c in guarded)   # external sets: as carved out (I-289)
    fmt = lambda d: "; ".join(f"{k} {len(v)} (e.g. {sorted(v)[:3]})" for k, v in sorted(d.items()))  # noqa: E731
    more = lambda xs: "; ".join(xs[:5]) + (f" (+{len(xs) - 5} more)" if len(xs) > 5 else "")  # noqa: E731
    if h["selected"]:
        return (f"{name} cannot read {sets} cleanly: a model of its lineage chose its checkpoint on tablets read "
                f"({fmt(h['selected'])}; IDEAS I-208)")
    linked = {k: {i for i in v if i.startswith("cdli:")} for k, v in h["same_object"].items()}
    linked = {k: v for k, v in linked.items() if v}
    if h["direct"] or h["twins"] or linked:
        return (f"{name} cannot read {sets} cleanly: its lineage ({' -> '.join(h['chain'])}) trained on "
                + "; ".join(([f"tablets read: {fmt(h['direct'])}"] if h["direct"] else [])
                            + ([f"their twins: {fmt(h['twins'])}"] if h["twins"] else [])
                            + ([f"tablets read under an eBL id (CDLI number link): {fmt(linked)}"] if linked else []))
                + " (IDEAS I-208; scripts/studies/lineage_report.py)")
    musm = {k: v - linked.get(k, set()) for k, v in h["same_object"].items()}
    musm = {k: v for k, v in musm.items() if v}
    for kind, what in (("near", f"near-copies of tablets read (benchmark/{near_copies_rule(LINEAGE_TEXT_COPIES)})"),
                       ("museum", "other records of tablets read by museum number (MUSEUM_KEY_RULE v1 | v2)")):
        d = musm if kind == "museum" else h[kind]
        if not d:
            continue
        msg = f"{name}'s lineage trained on {what}: {fmt(d)}"
        if carved:
            return msg + f": not a clean read of the carved-out set {sets} (IDEAS I-208)"
        print(f"WARNING: {msg}; allowed for {sets} (frozen before the near-copy list): report these tablets apart",
              file=sys.stderr)
    unk = h["unknown"] + (h["unknown_near"] if carved else [])
    if h["unknown_near"] and not carved:
        print(f"WARNING: {name}'s lineage may hold near-copies of tablets read: {more(h['unknown_near'])}",
              file=sys.stderr)
    if unk:
        msg = f"{name}'s lineage is not fully known, so a read of {sets} cannot be shown clean: {more(unk)}"
        if not unknown_ok:
            return msg + f". Record the lineage (data/models/lineage_backfill.json) or set {UNKNOWN_OK_ENV}=1"
        print(f"WARNING: {msg}; {UNKNOWN_OK_ENV}=1 (recorded in config.json)", file=sys.stderr)
    return None


LINEAGE_APART_ENV = "LINEAGE_APART"


def lineage_links(read: set[str], firm_only: bool = False) -> dict[str, set[str]]:
    """{id: the tablets read it is linked to}: their other records (MUSEUM_TWINS, firm and, unless FIRM_ONLY,
    possible) and their near-copies in the lists the lineage guard reads (lineage_near_copies: every list up to
    LINEAGE_TEXT_COPIES), so every near hit the guard finds can be attributed. What
    attributes a lineage hit to the tablets read it concerns (lineage_apart_override); a set twin no map attributes
    stays unattributed."""
    maps = [museum_twins(), lineage_near_copies()] + ([] if firm_only else [museum_twins_possible()])
    out: dict[str, set[str]] = defaultdict(set)
    for t in read:
        for m in maps:
            for i in m.get(t, ()):
                out[i].add(t)
    return dict(out)


def lineage_apart_override(h: dict, read: set[str], apart: set[str]) -> tuple[dict, dict[str, set[str]]]:
    """(lineage_hits H less the hits a report-apart list covers, {hit id: the tablets read it links to}). A hit is
    covered when it is a twin ("twins"), a near-copy ("near") or another record by museum number
    ("museum:" in "same_object") and every tablet read it links to (lineage_links) is in APART. A hit no map attributes
    to a tablet read, a tablet read itself ("direct"), a CDLI-number link ("cdli:"), a checkpoint chosen on tablets
    read ("selected") and unknown lineage are never covered: they still stop (IDEAS I-308)."""
    links, firm = lineage_links(read), lineage_links(read, firm_only=True)

    def keep(i: str, raw: str, lk: dict) -> bool:
        t = lk.get(i, set()) & read
        if t and t <= apart:
            over[raw] = t
            return False
        return True
    over: dict[str, set[str]] = {}
    out = dict(h)
    for kind in ("twins", "near"):
        # a set twin (the set's own flat list, no per-tablet record) passes only on a firm link, so a possible link
        # to a listed tablet cannot pass a twin of an unlisted one (the I-308 review)
        lk = firm if kind == "twins" else links
        out[kind] = {k: v2 for k, v in h.get(kind, {}).items() if (v2 := {i for i in v if keep(i, i, lk)})}
    so = {}
    for k, v in h.get("same_object", {}).items():
        v2 = {i for i in v if not i.startswith("museum:") or keep(i.split(":", 1)[1], i.split(":", 1)[1], links)}
        if v2:
            so[k] = v2
    out["same_object"] = so
    return out, over


def lineage_apart_record(model_dir: Path | str, tablet_ids: Iterable[str], apart: Path | str) -> dict:
    """What the report-apart override does for this read (face_infer's config.json "lineage_apart"): the file, its
    SHA-1 and tablets, and {hit id: tablets read} it overrides."""
    import hashlib
    f = repo_path(apart)
    read = read_ids(tablet_ids)
    ids = set(id_list(f))
    _h, over = lineage_apart_override(lineage_hits(model_dir, tablet_ids), read, ids)
    return {"file": Path(apart).as_posix(), "sha1": hashlib.sha1(f.read_bytes()).hexdigest(), "tablets": sorted(ids),
            "overridden": {i: sorted(t) for i, t in sorted(over.items())}}


def set_apart_override(h: dict, read: set[str], guarded: list[str]) -> tuple[dict, dict[str, set[str]], list[str]]:
    """The near-copy hits of H that the guarded sets' frozen (copy, tablet) pairs pass (setapart.passes, IDEAS
    I-392): (hits left, {hit id: tablets read it copies}, the lists' names)."""
    near, over, lists = _SA.passes(h.get("near", {}), lambda: lineage_links(read), read, guarded,
                                   lambda n: require_frozen(bench(n, must_exist=False)))
    return {**h, "near": near}, over, lists


# --- production readers (IDEAS I-212) ----------------------------------------------------------------------------------
# A production reader is the adopted recipe retrained on all gold for drafting the corpus: the training sets plus every
# val set and every test already read. It is never scored (its accuracy is quoted from the held-out model of the same
# recipe), so lineage_problem refuses it, and every model descending from it, on every frozen set. It is marked by
# its name (PRODUCTION_NAME: "-prod" as a word of the model dir name, e.g. ob-face-prod-01) and by "production" in its
# meta.json lineage (train_face.py PRODUCTION=<held-out model>), which descendants copy with their ancestors.
# A test set stays out of production training until it has been read for its report.
PRODUCTION_NAME = re.compile(r"-prod(-|$)")


def set_reads(runs_dir: Path | None = None) -> dict[str, list[str]]:
    """{frozen set code: the runs/ directories that read it} (frozen_set_of_run; input dirs `_*` are not reads). A run
    counts as a read when at least one of its tablets has a prediction (cuneiform.predstore, either layout): a
    directory left by a refused or killed start is not one (it would let an unread test into production training).
    Counted by run NAME on purpose: what it decides is which test sets a production reader may train on
    (production_sets), and a set only a stray run holds stays out."""
    from cuneiform.paths import repo_files as AR
    from . import predstore as PS  # strict-ok: import-cycle lazy: only whether a run holds a prediction
    out: dict[str, list[str]] = {}
    for p in AR.live_run_dirs(ROOT, runs=runs_dir):      # every run wherever the archive filed it (IDEAS I-369)
        r = p.name
        if r.startswith("_"):
            continue
        fs = frozen_set_of_run(r)
        if fs and PS.layout(p) is not None:
            out.setdefault(fs[0], []).append(r)
    return out


def production_sets(reads: dict[str, list[str]] | None = None) -> tuple[list[str], list[str]]:
    """(set codes a production reader trains on, set codes it must leave out). Left out: a test set (role test) with
    no read in runs/, and a subset (SUBSET_OF) of a set left out. Every other frozen set joins: the vals, the dev subsets
    and the tests already read."""
    reads = set_reads() if reads is None else reads
    roles = {c: r for c, r, _i, _s in frozen_sets()}
    held = [c for c, r in roles.items() if r == "test" and not reads.get(c)]
    held += [c for c, parent in SUBSET_OF.items() if parent in held and c not in held]
    return [c for c in roles if c not in held], held


def production_exclusions(reads: dict[str, list[str]] | None = None, mus: dict[str, set[str]] | None = None) -> set[str]:
    """Ids a production reader must not train on: the tablets of every set production_sets() leaves out, their frozen
    twins (set_twins), their near-copies (every list up to the newest), their other records in the museum twins file
    (museum_twins: other CDLI records and eBL fragments of the same object), any joining id sharing a museum-number key
    (v1 | v2, MUSEUM_KEY_RULE) with one of them, every near-twin of §69 (near_twins(): one list for all sets, so kept
    out whole), and the evaluation pools that are no frozen set (eval_pids() less the frozen sets that join). What
    joins: every tablet of a joining set that is in no left-out set, and the near-copies of joining sets."""
    join, held = production_sets(reads)
    sets = {c: set(ids) for c, _r, ids, _s in frozen_sets()}
    held_ids = set().union(set(), *(sets[c] for c in held))
    join_ids = set().union(set(), *(sets[c] for c in join)) - held_ids
    tw = set_twins()
    out = held_ids | set().union(set(), *(tw[c] for c in held if c in tw)) | near_twins()
    near = near_copies_latest()    # every list up to the newest in force (until 2026-11-27 v1 | v2 alone)
    out |= set().union(set(), *(near.get(t, set()) for t in held_ids))
    tw_m = museum_twins()
    out |= set().union(set(), *(tw_m.get(t, set()) for t in held_ids))
    out |= eval_pids() - join_ids
    mus = catalogue_museum_numbers() if mus is None else mus
    bad_keys = set().union(set(), *(id_museum_keys(i, None, mus) for i in held_ids))
    out |= {i for i in join_ids if id_museum_keys(i, None, mus) & bad_keys}
    return out


def production_training_problem(pids: Iterable[str], reads: dict[str, list[str]] | None = None,
                                mus: dict[str, set[str]] | None = None) -> tuple[str | None, dict]:
    """(why a production run must stop, or None; the record train_face.py writes to meta.json "production": the
    frozen sets it trains on with their tablet counts, the sets left out, and which joining sets were read)."""
    pids = {re.sub(r"__v\d+$", "", p) for p in pids}
    reads = set_reads() if reads is None else reads
    join, held = production_sets(reads)
    sets = {c: set(ids) for c, _r, ids, _s in frozen_sets()}
    bad = pids & production_exclusions(reads, mus)
    rec = {"trained_on_sets": {c: len(pids & sets[c]) for c in join if pids & sets[c]}, "held_out_sets": held,
           "read_sets_joined": sorted(c for c in join if reads.get(c) and pids & sets[c])}
    if bad:
        return (f"production data holds {len(bad)} tablets of an unread test set, its twins, near-copies or "
                f"museum-number matches, or of a non-frozen evaluation pool (e.g. {sorted(bad)[:5]}; held-out sets "
                f"{', '.join(held)}; IDEAS I-212)"), rec
    return None, rec


def _lineage_production(lin: dict) -> str | None:
    """The first production model (by name or by its lineage's "production" record) in a lineage tree, or None."""
    name = lin.get("model", "")
    if lin.get("production") or PRODUCTION_NAME.search(name):
        return name
    for a in lin.get("ancestors") or []:
        hit = _lineage_production(a)
        if hit:
            return hit
    return None


def production_ancestor(model_dir: Path | str) -> str | None:
    """The production model this model is or descends from (IDEAS I-212), or None."""
    md = Path(model_dir)
    if PRODUCTION_NAME.search(md.name):
        return md.name
    return _lineage_production(model_lineage(md))


def frozen_set_of_run(run: str) -> tuple[str, set[str]] | None:
    """(set code, frozen ids) of the evaluation set a run reads, from its name (runs/<code>[-sel|-seld].<model>...),
    or None for runs of no frozen set (inputs `_*`, the backlog, probes)."""
    code = re.sub(r"-seld?$", "", run.split(".", 1)[0])
    for c, _role, ids, _src in frozen_sets():
        if c == code:
            return c, set(ids)
    return None
