"""What a sign LM is built from, and the pieces of the v4 build (IDEAS I-360).

lm_inputs(): the texts an LM build reads from its recipe (period, genre, --texts, --selection, --exclude, near-copy
version, --edited-before): scripts/recog/build_signlm.py's selection, shared with 47d20b1226:scripts/recog/build_signlm_v4.py.
base_inputs(): a recorded v3 LM's inputs rebuilt from its lm.build, checked against the LM itself: the exclusions are
its recorded ones, the pool is its sidecar's, and the n-gram counts and complete lines of the rebuilt lines equal the
LM's, so a v4 LM built from them reads exactly what v3 read (the leakage guards then pass identically).
heldout(): the seeded tenth of a pool's texts held out to fit mixture weights or measure held-out perplexity (training
text only, never val or test). em_weights(): the mixture weights by EM. mixture_excluded(): what a mixture of LMs
counts as excluded, so the guard checks it as one LM."""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from cuneiform.paths import repo_files as BF
from . import corpus as C
from cuneiform.reader import decode as D
from . import evalsets as E
from . import sealedguard as SG

if TYPE_CHECKING:
    from collections.abc import Container, Iterable, Mapping, Sequence

    StrPath = str | Path

    class NormalisedLM(Protocol):
        """An LM with a normalised p(hist, w) over its last n-1 history entries (SignLMKN, MixLM)."""
        n: int

        def p(self, hist: tuple[str, ...], w: str, /) -> float: ...


# the largest share of the unigram (sign) counts by which today's parse of v3's texts may differ from v3's (base_inputs,
# and of the number of lines): the parser's corrections since v3 move them by well under 1% (MB v3b: signs 0.32%,
# mostly "R" no longer read as a sign; NB v3: signs 0.26%, lines 0.23%); more would mean other inputs. Every order's
# difference is recorded
PARSE_DRIFT_MAX = 0.01

# when each gold parse became atf.parse's default on main (the merges that moved atf.GOLD_PARSE and parse()'s defaults,
# local time to the minute after, as an LM sidecar's "written"); v0 before the first. An LM built before its build
# recorded "gold_parse" (IDEAS I-524) read the default of its build time (lm_gold_parse)
PARSE_DEFAULT_SINCE = (("v1", "2026-11-28 21:04"), ("v2", "2026-11-29 02:24"), ("v3", "2026-11-29 10:23"),
                       ("v4", "2026-12-02 18:43"), ("v5", "2026-12-06 13:48"))


LATE_SIDECAR = "scripts/recog/lm_sources.py"     # its sidecars were written after their LMs (2026-11-29)


def default_parse_at(stamp: str) -> str:
    """The gold parse atf.parse read by default at STAMP ("YYYY-MM-DD HH:MM", PARSE_DEFAULT_SINCE)."""
    v = "v0"
    for ver, since in PARSE_DEFAULT_SINCE:
        if stamp >= since:
            v = ver
    return v


def lm_gold_parse(lm_path: StrPath, build: dict[str, Any], named: str | None = None) -> str:
    """The gold parse the LM at LM_PATH (lm.build BUILD) read its texts under: BUILD's "gold_parse" (every build since
    IDEAS I-524); for an LM built before, the default when it was built, from its sidecar written by its builder
    ("written", default_parse_at). Otherwise (no sidecar, or one scripts/recog/lm_sources.py wrote after the LM: the
    LMs before I-269) NAMED, the version the caller names; with none, ValueError. A NAMED that differs from the
    known one stops (ValueError)."""
    f = E.lm_sources_path(lm_path)
    d = json.loads(f.read_text(encoding="utf-8")) if "gold_parse" not in build and f.is_file() else {}
    known = build.get("gold_parse") or (default_parse_at(d["written"]) if d.get("how") and
                                        not d["how"].startswith(LATE_SIDECAR) else None)
    if known is None and named is None:
        raise ValueError(f"{Path(lm_path).name}: no recorded gold parse and no sidecar written at its build: name the "
                         "version it was built under")
    if named not in (None, known) and known is not None:
        raise ValueError(f"{Path(lm_path).name} was built under gold parse {known}, not {named}")
    return known if known is not None else str(named)


def classes_split_by(itos: Iterable[str], gold_parse: str) -> list[str]:
    """The reader classes among ITOS (a model's vocab.itos) that gold parse GOLD_PARSE reads as several signs: a v5
    model's class `7,30` under v6, a v4 model's `35(DISZ)` under v5 (IDEAS I-541's review, point 5). An LM built under
    that parse never holds such a class as a token: decode.beam_lines scores it as the LM's unknown sign (its floor),
    and the scorer reads the class's predicted token under the run's parse, as its split signs, so the read scores as
    the parse says. The LM prior on the class is the only thing lost, and was next to nothing: the v4 NB LM of the
    recipe holds 12 place-value unigrams of count 1-2 (I-541's record). Readers print these classes with their LM's
    parse (face_infer.py), so a mismatch is stated, not silent."""
    from . import atf as A
    from . import score as S
    from . import writing as WR
    opts = S.token_options(gold_parse)             # an unknown version stops
    out = []
    for c in itos:
        signs = [x for x in A.tokenize(WR.class_token(c), named=False, **opts) if isinstance(x, A.Sign)]
        if len(signs) > 1:
            out.append(c)
    return out


def class_parse_report(itos: Sequence[str], lm_path: StrPath, lm: object) -> str:
    """The line a reader prints for its LM (face_infer.py): the gold parse the LM at LM_PATH was built under
    (lm_gold_parse) and the reader classes ITOS that parse reads as several signs (classes_split_by: scored as the
    LM's unknown sign). An LM with no recorded parse is said so."""
    try:
        gp = lm_gold_parse(lm_path, getattr(lm, "build", None) or {})
    except ValueError as e:
        return f"LM gold parse not recorded ({e}): its classes are not compared with the reader's"
    split = classes_split_by(itos, gp)
    return (f"LM gold parse {gp}; reader classes it reads as several signs (scored as its unknown sign): {len(split)}"
            + (f" ({' '.join(split[:12])})" if split else ""))


def read_excl(f: StrPath) -> set[str]:
    """An --exclude file: one pid per line, or a JSON list of pids or {"pid": ...}. An existing path is read as it is;
    else data/... resolves under the data root (evalsets.repo_path: a v3 recipe records its data/derived/... file), and
    benchmark/... in its role folder (repo_files.resolve_argument)."""
    q = Path(f)
    if not q.exists() and str(f).replace("\\", "/").removeprefix("./").startswith("data/"):
        q = E.repo_path(f)
    t = BF.resolve_argument(q).read_text(encoding="utf-8").strip()
    if t.startswith("["):
        return {x["pid"] if isinstance(x, dict) else x for x in json.loads(t)}
    return set(t.split())


def lm_inputs(recipe: Mapping[str, Any], relatives: str | None = None
              ) -> tuple[list[str], set[str], dict[str, str] | None, int, str, dict[str, list[str]]]:
    """What an LM build reads, from its RECIPE (lm.build's keys RECIPE_KEYS: period, genre, texts, selection, exclude,
    near_copies, the near-copy version's name, and edited_before): (pids in fit order, exclusions, texts or None for the corpus, the pool
    texts left out by the date alone, the near-copy version, {pid: museum keys} of the pool texts left out by the
    held-out guard's museum-key rule alone: museum_key_left_out, in the exclusions). The exclusions are the leak guard's
    (leakguard.exclusions(True): own text, same object and near-verbatim, every near-copy list up to v7 among them,
    so the recorded near-copy version is held whatever it names). genre "" is every genre. --texts / --selection
    paths resolve as recorded (evalsets.repo_path: data/... under the data root). A --texts fragment missing from
    --selection stops (ValueError): its other records could not be checked. RELATIVES: the frozen_relatives version the
    exclusions and the pool check read (None: the one in force; a candidate registered by build_signlm.py
    --relatives-candidate, sealedsets.register_candidate)."""
    from . import leakguard as LG
    period, genre, texts, selection, exclude, near_copies, edited_before = (recipe[k] for k in RECIPE_KEYS)
    nc = E.near_copies_version(near_copies)      # an unknown name stops here
    ex = LG.exclusions(True, relatives)
    edited = C.edited_since(edited_before) if edited_before else set()
    listed = set().union(set(), *(read_excl(f) for f in exclude))
    base = set(ex)
    ex |= edited | listed
    pids = [p for per in period.split(",") for p in C.select(period=per.strip(), genre=genre or None)]
    n_edited = len((set(pids) & edited) - base)    # pool texts left out by the date alone
    tx = None
    if texts:
        tx, extra_ids = dict(C.texts()), set()
        for f in texts:
            with open(E.repo_path(f), encoding="utf-8") as fh:
                extra = {r["pid"]: r["atf"] for r in map(json.loads, fh)}
            tx.update(extra); pids += sorted(extra); extra_ids |= set(extra)
        sel = []
        for f in selection:
            with open(E.repo_path(f), encoding="utf-8") as fh:
                sel += [json.loads(ln) for ln in fh if ln.strip()]
        unlisted = extra_ids - {r["id"] for r in sel}
        if unlisted:
            raise ValueError(f"{len(unlisted)} --texts fragments are not in --selection (e.g. {sorted(unlisted)[:3]}): "
                             "their other records cannot be checked")
        ex |= E.ebl_exclusions(sel, base | listed)     # the pieces of what this build's own guard leaves out
    keyed = museum_key_left_out(pids, ex, tx)
    ex |= set(keyed)
    if "lm_coverage" in recipe:
        sealed_check(pids, ex, tx, relatives, measured=recipe)
    else:
        sealed_check(pids, ex, tx, relatives)
    return pids, ex, tx, n_edited, nc, keyed


RECIPE_KEYS = ("period", "genre", "texts", "selection", "exclude", "near_copies", "edited_before")


def museum_key_left_out(pids: Iterable[str], ex: Container[str],
                        tx: dict[str, str] | None) -> dict[str, list[str]]:
    """{pid: the museum keys it shares with a held-out benchmark tablet} of the PIDS outside EX that have a text (in TX,
    or the corpus when None: the texts sealed_check reads; a textless id is never fitted): the build-time guard's
    museum-key rule (sealedguard.museum_key_matches) applied to the pool before fitting, so a build leaves them out
    instead of failing at sealed_check (I-638: two historical Ur III records, P332631 and P521780). The rule is
    unchanged: a match is left out whether or not it is the same object, and the build records the keys
    (build_signlm.py: lm.build "museum_key_left_out", and printed). sealed_check still runs on what remains, so its
    museum-key refusal cannot fire inside a build any more; its id and text refusals, train_face's check and the read
    guards are unchanged."""
    src = tx if tx is not None else C.texts()
    return SG.museum_key_matches([p for p in pids if p not in ex and p in src])


def sealed_check(pids: list[str], ex: set[str], tx: dict[str, str] | None, relatives: str | None = None,
                 *, measured: Mapping[str, Any] | None = None) -> None:
    """The build-time guards on the texts an LM is fitted on: the frozen sets' relatives file (of RELATIVES; None: the
    one in force) measured every one (sealedguard.lm_unmeasured, IDEAS I-474: train_face's pool check), and the sealed
    sets' (sealedguard.text_problem: none may be a sealed tablet or relative or carry a sealed gold's text; nothing
    when no set is sealed); ValueError when one fails."""
    ids = [p for p in pids if p not in ex]
    if measured is None:
        SG.lm_unmeasured(ids, relatives)
    else:
        if relatives is not None:
            raise ValueError("Supplemental LM measurements require production exclusions")
        SG.measured_lm(measured, ids, tx)
    if not E.CATALOGUE.sealed():
        return
    src = tx if tx is not None else C.texts()
    why = SG.text_problem({p: src[p] for p in pids if p not in ex and p in src})
    if why:
        raise ValueError(why)


def same_object_of_build() -> str:
    """The same-object list an LM build's exclusions read (leakguard.SAME_OBJECT), as lm.build records it
    ("same_object", I-436); a $SAME_OBJECT naming another stops (ValueError): the guard has one list."""
    from cuneiform.settings import feature_flags as FF
    from . import leakguard as LG
    v = FF.get(E.SAME_OBJECT_EXCLUDE_ENV) or LG.SAME_OBJECT
    if v != LG.SAME_OBJECT:
        raise ValueError(f"{E.SAME_OBJECT_EXCLUDE_ENV}={v!r}: the leak guard reads {LG.SAME_OBJECT} (leakguard.SAME_OBJECT)")
    return v


def held_tablets(excluded: set[str] | list[str] | None, tablet_ids: list[str] | set[str], near_copies: str | None = None,
                 source_ids: set[str] | None = None, eval_ids: set[str] | None = None) -> dict[str, set[str]]:
    """{evaluation tablet of TABLET_IDS: the ids an LM with these exclusions (and source pool) may hold for it: the
    tablet itself, unexcluded, or its near-copies (evalsets.lm_guard_near_copies)}: the tablets the reader's LM guard
    (evalsets.lm_exclusion_problem) refuses the LM on, each with its reason, in one pass over a set (I-436: the tablets
    where an LM's leak can live). Same-object twins are not counted (the guard's LM_SAME_OBJECT check is apart)."""
    ev_all = eval_ids if eval_ids is not None else E.lm_eval_ids()
    ev = E.read_ids(tablet_ids) & ev_all
    ex = set(excluded or ())
    near = E.lm_guard_near_copies(near_copies)
    out: dict[str, set[str]] = {}
    for t in ev:
        pool = set(source_ids) if source_ids is not None else {t} | near.get(t, set())
        held = (({t} | near.get(t, set())) - ex) & pool
        if held:
            out[t] = held
    return out


# a 4-gram "moves" between two LMs when the new one lost at least this share of its count (IDEAS I-497): where a
# rebuild's change of the LM's score lives; the other counts it lowers are shared formulae it barely changes
MOVED_SHARE = 0.5


def moved_grams(ng_old: dict[tuple[str, ...], int], ng_new: dict[tuple[str, ...], int],
                share: float = MOVED_SHARE) -> set[tuple[str, ...]]:
    """The n-grams of NG_OLD (one order's counts, e.g. lm.ng[4]) that NG_NEW lost at least SHARE of the count of."""
    return {g for g, c in ng_old.items() if c - ng_new.get(g, 0) >= share * c}


def moved_tablets(moved: set[tuple[str, ...]], tablet_ids: Iterable[str], texts: dict[str, str], n: int = 4, *,
                  gold_parse: str) -> list[str]:
    """The tablets of TABLET_IDS (read_ids) whose text in TEXTS, as an LM reads it (decode.lm_text_lines, under the
    LMs' GOLD_PARSE), holds an n-gram of MOVED (moved_grams): the tablets where a rebuild that only takes texts out can
    change the read (I-497's held tablets: lmswap held_by "moved_grams"). A tablet with no text in TEXTS is not
    counted."""
    out = []
    for t in sorted(E.read_ids(tablet_ids)):
        for seq in D.lm_sequences(D.lm_text_lines([t], texts, gold_parse=gold_parse)):
            if any(tuple(seq[i:i + n]) in moved for i in range(len(seq) - n + 1)):
                out.append(t)
                break
    return out


def near_copies_of_rule(rule: str) -> str:
    """The near-copy version whose rule (evalsets.near_copies_rule) a build recorded; an unknown rule stops."""
    for v in E.NEAR_COPY_VERSIONS:
        if E.near_copies_rule(v) == rule:
            return v
    raise ValueError(f"no near-copy version records the rule {rule!r}")


def sha1_file(p: StrPath) -> str:
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()


def base_inputs(base_path: StrPath, gold_parse: str | None = None) -> dict[str, Any]:
    """A v3 LM's inputs rebuilt from its recorded recipe and checked against it (any mismatch stops, ValueError):
    {"rows": lm_text_lines rows, "pids", "excluded", "pool", "build", "name", "sha1", "n_edited", ...}. The texts are
    read under the gold parse the LM was built under (lm_gold_parse, recorded in the returned build's "gold_parse");
    GOLD_PARSE names it for an LM whose parse is not on record, and must equal it for one whose is. The exclusions
    are lm.excluded as recorded (today's lists hold more, for sets frozen since: those inside the pool are returned as
    newer_exclusions_in_pool, texts v3 holds). Checks: $CDLI_SNAPSHOT is the build's snapshot; the rebuilt pool is the
    sidecar's (read_lm_sources, which checks the LM file's SHA-1 too); the date filter left out as many texts as
    recorded; the rebuilt lines are v3's up to the parser's corrections since (parse_drift, every order's count
    difference recorded: the sign counts and the number of lines within PARSE_DRIFT_MAX)."""
    base_path = Path(base_path)
    lm = D.SignLM.load(base_path)
    if type(lm) is not D.SignLM:
        raise ValueError(f"{base_path.name}: a {D.lm_kind(lm)} LM, not a stupid-backoff SignLM (v3)")
    b = dict(getattr(lm, "build", None) or {})
    need = ("n", "period", "genre", "texts", "exclude", "selection", "near_copies", "edited_before", "cdli_snapshot")
    if any(k not in b for k in need):
        raise ValueError(f"{base_path.name}: lm.build lacks {[k for k in need if k not in b]}: its inputs cannot be rebuilt")
    b["gold_parse"] = gp = lm_gold_parse(base_path, b, gold_parse)
    snap = os.environ.get("CDLI_SNAPSHOT")
    if snap != b["cdli_snapshot"]:
        raise ValueError(f"CDLI_SNAPSHOT is {snap!r}; {base_path.name} read CDLI {b['cdli_snapshot']}: set it to that")
    pids, ex_now, tx, n_edited, _nc, _keyed = lm_inputs({**b, "near_copies": near_copies_of_rule(b["near_copies"])})
    # the exclusions are the recorded ones: today's lists have grown (sets frozen since), and v4 reads exactly what
    # v3 read; the growth inside the pool is reported (texts v3 holds that a rebuild today would leave out)
    ex = set(lm.excluded)    # (some recorded ones may be off today's lists, e.g. a near-copy list revised: kept out)
    ex |= SG.exclusions()   # but never a sealed tablet or relative (I-460): those leave whatever v3 recorded,
    keyed = museum_key_left_out(pids, ex, tx)   # nor a museum-key match of one (I-638: lm_inputs' rule, recorded),
    ex |= set(keyed)
    sealed_check(pids, ex, tx, measured=b if "lm_coverage" in b else None)
    b["museum_key_left_out"] = keyed
    pool = E.read_lm_sources(base_path, b)
    if set(pids) != pool:
        raise ValueError(f"{base_path.name}: the rebuilt pool differs from its sidecar "
                         f"(+{len(set(pids) - pool)} / -{len(pool - set(pids))})")
    if b.get("edited_left_out") is not None and n_edited != b["edited_left_out"]:
        raise ValueError(f"{base_path.name}: the date filter left out {n_edited} texts, the build {b['edited_left_out']}")
    rows = list(D.lm_text_lines([p for p in pids if p not in ex], tx, gold_parse=gp))
    ng = [Counter() for _ in range(lm.n + 1)]
    lines = Counter()
    for _p, _sf, s, full in rows:
        if full:
            lines[tuple(s)] += 1
    for seq in D.lm_sequences(rows):
        for k in range(1, lm.n + 1):
            for i in range(len(seq) - k + 1):
                ng[k][tuple(seq[i:i + k])] += 1
    # the ATF parser has been corrected since the v3 LMs were built (e.g. I-226), so today's lines of the same texts
    # differ from v3's in a few signs: measured, recorded, and stopped above PARSE_DRIFT_MAX of the tokens
    per_order: dict[int, float] = {}
    for k in range(1, lm.n + 1):
        keys = set(ng[k]) | set(lm.ng[k])
        per_order[k] = sum(abs(ng[k].get(g, 0) - lm.ng[k].get(g, 0)) for g in keys) / max(1, sum(lm.ng[k].values()))
    lkeys = set(lines) | set(lm.lines)
    nl, nl3 = sum(1 for _ in rows), lm.ng[1].get(("</s>",), 0)
    drift = {**per_order, "complete_lines": sum(abs(lines.get(g, 0) - lm.lines.get(g, 0)) for g in lkeys)
             / max(1, sum(lm.lines.values())), "lines": (nl, nl3)}
    if per_order[1] > PARSE_DRIFT_MAX or abs(nl - nl3) > PARSE_DRIFT_MAX * nl3:
        raise ValueError(f"{base_path.name}: the rebuilt lines do not reproduce it: {drift} (sign counts or the number "
                         f"of lines differing by over {PARSE_DRIFT_MAX:.0%})")
    # the frozen sets' same-object records (IDEAS I-474) leave the rows whatever the base held: a base fitted before
    # the guard held some, and no LM may (build_signlm_v4.record stamps the file and the texts so left out)
    from . import sealedsets as SS
    same = sorted(SS.frozen_exclusions(E.bench) & (set(pids) - ex))
    rows = [r for r in rows if r[0] not in set(same)]
    b["frozen_relatives"] = {**SS.stamp(E.bench), "same_object_left_out": same}
    b["same_object_confirmed"] = SS.confirmed_stamp(E.bench)   # I-598: recorded, not compared
    return {"rows": rows, "pids": pids, "excluded": sorted(set(lm.excluded) | set(same) | set(keyed)), "pool": pool,
            "build": b,
            "name": base_path.name, "sha1": sha1_file(base_path), "n_edited": n_edited, "n": lm.n,
            "lines": lines, "newer_exclusions": len(ex_now - ex),
            "newer_exclusions_in_pool": sorted((ex_now - ex) & pool), "recorded_not_today": len(ex - ex_now),
            "parse_drift": drift}


def heldout(pids: Iterable[str], seed: int, k: int = 10) -> set[str]:
    """The texts held out: those whose SHA-1 of "<seed>:<pid>" is 0 mod k (a seeded tenth for k = 10)."""
    return {p for p in set(pids) if int(hashlib.sha1(f"{seed}:{p}".encode()).hexdigest(), 16) % k == 0}


def em_weights(probs: Sequence[Sequence[float]], iters: int = 1000, tol: float = 1e-10) -> list[float]:
    """Mixture weights maximising sum_t log sum_c w_c probs[t][c] (EM from uniform; probs: per token, per component)."""
    m = len(probs[0])
    w = [1.0 / m] * m
    for _ in range(iters):
        acc = [0.0] * m
        for pr in probs:
            z = sum(wc * pc for wc, pc in zip(w, pr))
            for c in range(m):
                acc[c] += w[c] * pr[c] / z
        new = [a / len(probs) for a in acc]
        if max(abs(x - y) for x, y in zip(new, w)) < tol:
            return new
        w = new
    return w


def mixture_excluded(parts: Iterable[tuple[Iterable[str], Container[str]]]) -> set[str]:
    """What a mixture counts as excluded, from its components' (excluded, pool) pairs: an id excluded by some component
    and by every component whose pool holds it. The guard checks ids inside the union of the pools, so an evaluation
    id passes only if no component that could have read it did."""
    out = set().union(*(set(x) for x, _ in parts))
    return {i for i in out if all(i in set(x) for x, pool in parts if i in pool)}


def perplexity(lm: NormalisedLM, seqs: Iterable[Sequence[str]]) -> tuple[float, int]:
    """(per-token perplexity, tokens) of a normalised LM (p(hist, w)) on token sequences: every token after the first
    (<s>) is scored with the history before it."""
    lp, n = 0.0, 0
    for s in seqs:
        for i in range(1, len(s)):
            lp += math.log(lm.p(tuple(s[max(0, i - lm.n + 1):i]), s[i]))
            n += 1
    return math.exp(-lp / n), n
