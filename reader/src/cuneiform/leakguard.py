"""The one leak guard of every training input (the owner's request of 2026-12-13; the relatives policy of F-0187; record
notebook/findings/records/2026-12-13_guard-consolidation.md). Every builder from I-472 on (face sets, sign LMs,
pseudo-label and self-training pools, reading pairs, the clean subsets' census) calls this module, and train_face
checks the rows of a set built under it against it.

Four classes, one test and one source each:
  own text       the evaluation, held-out and sealed tablets themselves, by every id (idaliases)
  same object    the object's other records: aliases, museum twins and hedged joins (museum_key_twins v7 with the
                 training_exclusions v5 / v6 / v8 lists: SAME_OBJECT), the relatives file's same-object records, the
                 sealed sets' records. At run time (a tablet no list names), a museum key shared with an evaluation
                 object (museum_keys: v1 | v2 and the "(+)" join form); an LM build applies the held-out benchmark's
                 key rule to its pool before fitting and records what it left out (lmbuild.museum_key_left_out,
                 I-638: a key match, not a confirmed same object)
  near-verbatim  a text that carries an evaluation text: copygrams.near_verbatim, the one test (sign 3-grams with the
                 line break, Jaccard >= .8 or .8 of a gold of >= 20 3-grams held). Over the pools it was measured on:
                 the near-copy lists up to NEAR_COPIES (frozen at v7, I-510), the near twins and per-set twin lists,
                 the relatives file's "near_verbatim" (v5: the test over its pool), the sealed files' texts under a
                 near-copy rule (sealedsets.NEAR_RULES); at run time (a text no list measured: a sealed gold against
                 new data, a composite exemplar pool, reading pairs) the test itself
  flagged        other manuscripts of a composition and shared formulae: they TRAIN; the relatives file names them and
                 cuneiform.cleansubset reports every set on all its tablets and on its clean subset

exclusions() removes the first three from every input. The version of the design is the behaviour frozen_relatives
(VERSION, settings.feature_flags), stamped on every build (stamp()); the guard versions that existing models, LMs, pair
files and runs record (frozen_relatives v4, near-copy lists v1-v6, SAME_OBJECT none-v7, the sealed composition rule)
stay readable for those stamps: evalsets.training_exclusions / text_exclusions keep their v4 meaning, and the read
guards judge an LM or model by the version it records.

Nothing below evalsets imports this module (sealedsets, compositions and wordpairs read the test from copygrams)."""
from __future__ import annotations

import re

VERSION = "v5"              # the behaviour frozen_relatives this design is; v4 is the I-474 guard (a "derived" class)
NEAR_COPIES = "v7"          # the near-copy list family, cumulative to its newest (frozen at v7, I-510)
SAME_OBJECT = "v8"          # evalsets.same_object_exclusions: museum twins v7 and the v5 / v6 / v8 lists


def museum_keys(m: str) -> set[str]:
    """The museum-number keys of a museum number the same-object test matches on: museumkeys.museum_keys_union (v1 |
    v2, tagged), and the v1 keys of the number with CDLI's "(+)" join notation turned into "+" (v1 carried the previous
    prefix into a piece starting with ")": "CBS 07844 (+) N 5302" gave CBS|5302, never N|5302)."""
    from . import museumkeys as MK
    return MK.museum_keys_union(m) | {f"1:{k}" for k in MK.museum_keys(re.sub(r"[()]", " ", (m or "").replace("(+)", "+")))}


def exclusions(text: bool, relatives: str | None = None) -> set[str]:
    """Every id a build must leave out: own text, same object and near-verbatim, by every id (with_aliases). TEXT: a
    text-only build (an LM, pairs, a pseudo-label or exemplar pool); a face build (TEXT false) keeps OB val and Ur III
    val in its set (train_face splits them off inside it) and their near-copies that are themselves val tablets. The
    sealed sets' tablets and relatives are out whatever PRE_SEAL says: a build under this guard starts a new lineage.
    RELATIVES: the relatives version (None: VERSION; a candidate only once sealedsets.register_candidate named it)."""
    from . import evalsets as E, sealedsets as SS
    v = relatives or VERSION
    rel = E.released_pids()
    keep = E.ob_val_pids() | E.ur3_val_pids()
    near = set().union(set(), *(c for t, c in E.near_copies_upto(NEAR_COPIES).items() if t not in rel))
    out = (E.training_exclusions(SAME_OBJECT, relatives=v) | SS.exclusions(E.CATALOGUE, E.bench, v)
           | SS.with_aliases(near if text else near - keep, keep | rel))
    return out | E.text_only_exclusions() if text else out


def stamp() -> dict[str, str]:
    """What a build records of the guard: the relatives file's stamp (sealedsets.stamp: version and SHA-1) and the
    near-copy and same-object lists it read."""
    from . import evalsets as E, sealedsets as SS
    return {**SS.stamp(E.bench), "near_copies": NEAR_COPIES, "same_object": SAME_OBJECT}
