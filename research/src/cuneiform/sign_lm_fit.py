"""Build the sign n-gram LM used by CTC beam decoding (recog_infer.py LM_PATH).
Training texts: all corpus texts of PERIOD, minus what the leak guard leaves out of a text build (cuneiform.leakguard
.exclusions(True), from 2026-12-13: own text, same object, near-verbatim; before, cuneiform.evalsets.text_exclusions:
every frozen evaluation pid and its near-twin texts, OB val and test150, Tier B, the manifests, the MB, multi-column and ob-genres sets,
benchmark/README.md, plus benchmark/near_twins_v0.txt, §69, and every near-copy of an evaluation text of any frozen set,
benchmark/lm_near_copies_v1.json, with hop 2, §86 items 47-48: LMs built before 2026-11-26 kept those, evalsets.LEGACY_LMS) and minus pids listed in any
extra --exclude file (one pid per line, or a JSON list of {"pid": ...}).
No defaults for the recipe (I-261 audit row 8, 2026-11-28: the old defaults, CDLI 2022, near-copies v1, Ur III,
Administrative, rebuilt the superseded recipe silently): --period and --genre (a CDLI genre, or "all" for every genre,
recorded as "" in lm.build as every earlier LM records it), $CDLI_SNAPSHOT (2022 | 2026) and the near-copy version
(--near-copies, or $NEAR_COPIES) must all be given; a missing one stops the build.
usage: CDLI_SNAPSHOT=2022|2026 build_signlm.py OUT.pkl --period "Ur III" --genre Administrative|all --near-copies v1|v2|v3
                       [--n 4] [--exclude FILE ...]
                       [--texts FILE.jsonl ...]   extra texts ({"pid", "atf"} in C-ATF, e.g. eBL fragments keyed by museum
                                                  number), added to the corpus texts; the same exclusions apply
                       [--selection FILE.jsonl ...]  required with --texts: the eBL selection rows ({"id", "cdli"}) of
                                                  those fragments; a fragment that is another record of an excluded
                                                  object (evalsets.ebl_exclusions: BM.98744 is a piece of the NB test
                                                  fragment K.2341) is left out too (signlm_nb_4g held it; IDEAS I-113)
                       [--near-copies v1|v2]      the near-copy list excluded (evalsets.near_copies_version: this, else
                                                  $NEAR_COPIES, else v1; v2 = v1 | benchmark/lm_near_copies_v2.json, on
                                                  the CDLI 2026 snapshot, §86 item 70); recorded in lm.build
                       [--relatives-candidate FILE]  the exclusions and the pool check read this candidate
                                                  frozen_relatives file (a proposed version, with <stem>_pool.txt
                                                  beside it; cuneiform.relativescandidate) instead of the version in
                                                  force, for this build only; lm.build "frozen_relatives" records its
                                                  version, SHA-1 and file. Nothing in force changes, and no read guard
                                                  accepts the LM until that version is adopted
                       [--edited-before DAY]      also leave out every corpus text whose ATF was entered or last revised
                                                  on DAY or later (corpus.edited_since; Tier B candidates, I-211: they
                                                  stay out until they settle). Needs a snapshot with revisions (2026)
The committed data/derived/signlm_ur3_4g.pkl (905,268 lines, V 1484) was built before 2026-11-23, when the exclusion
did not yet cover the MB and multi-column splits; a rebuild now also leaves out the multi-column Ur III val/test texts.
Beside OUT.pkl it writes OUT.sources.json, the LM's source-id pool (what evalsets.lm_source_ids lists from the recipe) with
its SHA-1 and the LM file's SHA-1, and records the pool's SHA-1 and size in lm.build (source_ids_sha1, source_ids_n):
the reader's LM guard reads the pool from there instead of rebuilding it from the CDLI snapshot (IDEAS I-269).
The texts are read under the gold parse $GOLD_PARSE names (unset: the recipe's, atf.GOLD_PARSE, which recipe.py
adopted-check holds equal to benchmark/current_recipe.json's), recorded in lm.build "gold_parse" (IDEAS I-524: an LM's
signs are its reader's targets'; an LM built before recorded none: lmbuild.lm_gold_parse)."""
import argparse
import os

from cuneiform.errors import ConfigError, CuneiformError
from cuneiform import lmcoverage
from cuneiform import atf as A, corpus as C, evalsets as E, relativescandidate as RC, sealedsets as SS
from cuneiform.reader import decode as D
from cuneiform.settings import feature_flags as FF
from cuneiform.evalsets import (NEAR_COPIES_ENV, _ids_sha,
                                lm_sources_path, near_copies_rule, write_lm_sources)
from cuneiform.museumkeys import MUSEUM_KEY_RULE
# the selection (frozen evaluation sets + near-twins, §69; near-copies, §86 items 47, 70), shared with build_signlm_v4.py
from cuneiform.lmbuild import lm_inputs, same_object_of_build


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--period", required=True, help="comma-separated exact CDLI periods")
    ap.add_argument("--genre", required=True, help='an exact CDLI genre, or "all" for every genre')
    ap.add_argument("--exclude", nargs="*", default=[]); ap.add_argument("--texts", nargs="*", default=[])
    ap.add_argument("--selection", nargs="*", default=[])
    ap.add_argument("--near-copies", default=None, help="v1 | v2 | v3 (or $NEAR_COPIES; one of the two is required)")
    ap.add_argument("--edited-before", default=None, metavar="DAY",
                    help="leave out corpus texts entered or revised on DAY (YYYY-MM-DD) or later")
    ap.add_argument("--relatives-candidate", default=None, metavar="FILE",
                    help="a candidate frozen_relatives file the exclusions read instead of the version in force")
    ap.add_argument("--measured-r2", action="store_true",
                    help="Use the verified r2 text measurements for the two F-0598 v7 fits. Keep v5 exclusions.")
    a = ap.parse_args()
    if not a.genre.strip():
        raise ConfigError(reason='--genre is empty: name a CDLI genre, or "all" for every genre', setting="--genre")
    genre = "" if a.genre == "all" else a.genre        # recorded as "" (all genres), as every earlier LM records it
    if not os.environ.get("CDLI_SNAPSHOT", ""):
        raise ConfigError(reason="CDLI_SNAPSHOT is not set: name the CDLI snapshot the LM reads (2022 or 2026); there "
                                 "is no default", setting="CDLI_SNAPSHOT")
    if not (a.near_copies or FF.get("NEAR_COPIES")):
        raise ConfigError(reason=f"no near-copy version: give --near-copies (or ${NEAR_COPIES_ENV}); there is no "
                                 "default", setting="--near-copies")
    if a.texts and not a.selection:
        raise ConfigError(reason="--texts needs --selection (the eBL selection.jsonl of those fragments), for "
                                 "evalsets.ebl_exclusions", setting="--selection")
    gold_parse = FF.get("GOLD_PARSE") or A.GOLD_PARSE
    try:
        A.gold_parse_options(gold_parse)            # an unknown version stops
        if a.measured_r2 and a.relatives_candidate:
            raise ValueError("Use the production exclusions with --measured-r2")
        coverage = {"lm_coverage": lmcoverage.stamp(a.period)} if a.measured_r2 else {}
        relatives = None if a.relatives_candidate is None else RC.register(a.relatives_candidate)
        pids, ex, tx, n_edited, nc, keyed = lm_inputs(
            {"period": a.period, "genre": genre, "texts": a.texts, "selection": a.selection, "exclude": a.exclude,
             "near_copies": a.near_copies, "edited_before": a.edited_before, "gold_parse": gold_parse, **coverage},
            relatives)
    except (ValueError, FileNotFoundError) as e:
        raise CuneiformError(reason=str(e)) from e
    print(f"gold parse {gold_parse}", flush=True)
    if relatives is not None:
        print(f"frozen_relatives: candidate {relatives} ({a.relatives_candidate}), not the version in force "
              f"({SS.relatives_version()})", flush=True)
    if keyed:   # I-638: the held-out guard's museum-key rule left these out (matches, not confirmed same objects)
        print(f"museum-key matches of held-out tablets left out: {len(keyed)} ({sorted(keyed)[:10]})", flush=True)
    lm = D.SignLM(a.n).fit([p for p in pids if p not in ex], texts=tx, gold_parse=gold_parse)
    lm.excluded = sorted(ex)            # recorded so leakage can be tested
    # the recipe, so a rebuild needs no archaeology (the LMs before 2026-11-26 recorded none; IDEAS I-113)
    lm.build = {"n": a.n, "period": a.period, "genre": genre, "texts": a.texts, "exclude": a.exclude,
                "selection": a.selection, "near_copies": near_copies_rule(nc),
                "edited_before": a.edited_before, "edited_left_out": n_edited if a.edited_before else None,
                "museum_key_rule": MUSEUM_KEY_RULE if a.selection else None, "texts_used": len(set(pids) - ex),
                # the same-object list in the exclusions (leakguard.SAME_OBJECT; I-436: the LMs built before recorded
                # none and ran with it unset, "none")
                "same_object": same_object_of_build(), "gold_parse": gold_parse,
                # the frozen sets' same-object guard (IDEAS I-474; its records are in ex): the file's version and
                # SHA-1; mc-ob-test1's LM guard requires the file in force (sealedsets.required_problem)
                "frozen_relatives": SS.stamp(E.bench, relatives) | (
                    {"candidate_file": str(a.relatives_candidate).replace("\\", "/")} if relatives is not None else {}),
                "same_object_confirmed": SS.confirmed_stamp(E.bench),   # I-598: in ex too; recorded, not compared
                # the pool texts the held-out guard's museum-key rule left out ({pid: shared keys}, in ex; I-638):
                # matches under the rule, not confirmed same objects
                "museum_key_left_out": keyed,
                **C.snapshot_record()}
    lm.build.update(coverage)
    # the pool the reader's LM guard checks against, frozen here (IDEAS I-269): every text the fit could read, the
    # corpus texts of its periods and genre in this snapshot and the --texts ids, as evalsets.lm_source_ids lists them
    # from the recipe (tests/leakage/test_lm_sources.py, slow, checks every sidecar against it)
    src = set(pids)
    lm.build.update(source_ids_sha1=_ids_sha(src), source_ids_n=len(src), source_ids_file=lm_sources_path(a.out).name)
    lm.save(a.out)
    write_lm_sources(a.out, lm.build, src, "scripts/recog/build_signlm.py at build time")
    print(f"texts {len(pids)} excluded {len(ex)} lines {sum(lm.lines.values())} unigrams {lm.total} V {lm.V}")


if __name__ == "__main__":
    main()
