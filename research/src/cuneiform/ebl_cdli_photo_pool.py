"""eBL transliterations whose only photo is a CDLI one (IDEAS I-245, FINDINGS §86 item 90): pool, URL check, fetch,
face builds and a report, per period. Run from the repository root that holds data/ (the CDLI snapshots resolve there).

Why: scripts/data/ebl_photos.py selects only fragments with an eBL photo, so an eBL transliteration whose fragment eBL
never photographed, but whose CDLI record (externalNumbers.cdliNumber) has a photo, was never collected in any period.
Periods by eBL's script period (the gold is eBL's): ob Old Babylonian, mb Middle Babylonian, nb Neo-Babylonian are
fetched and built; na Neo-Assyrian and hel Hellenistic are counted only (pool and HEAD, nothing fetched).

  pool   no network. From the eBL export (data/ext/ebl_api/retrieve_all_*.json, 2026-11-23): fragments of the period
         with an ATF of >= MIN_LINES numbered lines and a CDLI number whose record has a photo (a photo asset in the
         2026 artifact_assets.csv, or the 2026 catalogue's photo_up flag). Left out, first reason counted:
           eBL has its own photo (ebl_photos.py's route, not this gap); a frozen-set tablet (every frozen set, the part
           of a released set still held out: evalsets.guarded_ids), as the fragment, its CDLI record or another eBL
           record of that object; held out (training_exclusions, text_exclusions with the newest near-copy list, OB val,
           Ur III val, eval_pids, every near-copy v1 | v2 | v3 and every museum twin of an evaluation tablet); the same
           object as a held-out record by CDLI link or museum-number key (MUSEUM_KEY_RULE v1 | v2, every snapshot; the
           fragment's own number and its CDLI record's); in a training or photo data dir (any data/*/index.jsonl,
           data/train_*/ids.txt, data/ext/ebl_photos*/ids.txt; eBL ids also by their CDLI numbers) or the same object as
           one (museum key); several eBL records carry the CDLI number (the photo shows a join the gold covers only in
           part); the eBL ATF converted (atf.ebl_to_cdli, as NB val's gold) that the parser refuses or that has <
           MIN_SIGNS visible signs; a near-copy (§69: sign 3-gram Jaccard >= .8 or containment >= .8 of >= 20 3-grams)
           of any frozen or evaluation tablet's text, or the same composition (nb_cdli_dedup's looser rule, with which
           nb-cdli-val was drawn: Jaccard >= .5 or containment >= .6 of >= 30 3-grams). This collection's own dirs never
           count as trained.
         Writes data/derived/ebl_cdliphoto_pool.json, and ebl_cdliphoto_pool.left_out.jsonl (cuneiform.droplog, I-412:
         every fragment of a period left out, with its reason and period as "group"; the funnel's stages too, marked
         "funnel": counted only before).
  head   HEAD https://cdli.earth/dl/photo/<P>.jpg for every pool candidate of every period (a photo record is not a main
         photo: collect_train_mb3.py found 475 of 504 MB records answering 404), at most RATE requests a second;
         data/derived/ebl_cdliphoto_head.jsonl (resumable). Detail photos (_d) are not used: they need an eye check.
  fetch  GET the main photo of each candidate of ob, mb, nb whose HEAD answered 200 with an image, originals as served,
         into data/train_<k>_cdliphoto/photos/<P>.jpg with a provenance sidecar, at most RATE requests a second;
         fetch_failures.jsonl lists every one not fetched. Then writes the folder in the layout build_face_dataset.py
         reads: ids.txt (P-numbers fetched), texts.jsonl ({"pid": P, "atf": the eBL gold in C-ATF}), manifest.jsonl
         (eBL id, CDLI record, both catalogues' periods, museum numbers, genre, HEAD), SOURCE.txt.
  build  today's builder with the options of each period's current face sets (LONG_BANDS=1, LONE_COLUMN1=single,
         dollars, PYTHONIOENCODING=utf-8): faces_ob_cdlip, faces_nb_cdlip, faces_mb_cdlip and, as MB trains on column
         sets, faces_mb_cdlip_cols (COLUMNS=1). An existing face set is never rebuilt.
  check  the conversion on a seeded sample of candidates against what the face builder expects (surfaces, columns,
         excerpt lines, non-sign tokens), and the built sets against every guard (frozen sets, exclusions, museum keys,
         CDLI links, other face sets).
  report per period: candidates, main photos, fetched, faces and gold signs, and their share of the period's current
         training faces and signs; data/derived/ebl_cdliphoto_report.json.
  sheet  a contact sheet of SHEET_N seeded faces per period with the photo they come from and the face's first gold
         line, for the eye check: data/derived/ebl_cdliphoto_sheet_<k>_<n>.jpg (5 faces each).
usage: collect_ebl_cdliphoto.py pool | head | fetch | build | check | report | sheet"""
from __future__ import annotations

from typing import Any, cast
import csv
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from cuneiform.errors import CheckFailedError, CuneiformError, MissingInputError
from cuneiform import atf as A, corpus as C, evalsets as E, ondisk_rows as ODR
from cuneiform.processes import console
from cuneiform.droplog import DropLog, beside, saved_groups, through
from cuneiform import ondisk_files as ODF
from cuneiform import facetarget as FT
from cuneiform import ebl_cdli_pool_guards as PG
from cuneiform import face_sheet as FS
from cuneiform.museumkeys import MUSEUM_KEY_RULE

PERIODS = {"ob": "Old Babylonian", "mb": "Middle Babylonian", "nb": "Neo-Babylonian", "na": "Neo-Assyrian",
           "hel": "Hellenistic"}
BUILD = ("ob", "mb", "nb")
FACE_SETS = {"ob": {"faces_ob_cdlip": False}, "nb": {"faces_nb_cdlip": False},
             "mb": {"faces_mb_cdlip": False, "faces_mb_cdlip_cols": True}}     # name: COLUMNS
# what each period trains on now: OB ob-face-17c / I-215 (faces_ebl4_d holds its MB and MA eBL faces too), NB
# nb-face-02's faces_nb2t relabelled, MB I-073's five sets (mb-face-05's three relabelled + I-230's release)
BASELINE = {"ob": ("faces_ob1sbu_d", "faces_ebl4_d"), "nb": ("faces_nb2tt",),
            "mb": ("faces_mb_ct", "faces_mb2_cols_ct", "faces_ebl4_mbt", "faces_mb4", "faces_mb4_cols")}
BUILD_ENV = {"PYTHONIOENCODING": "utf-8"}   # the long bands and the lone column-1 routing: behaviour (I-338)
MIN_LINES, MIN_SIGNS = 3, 3
RATE = 2.0
URL = "https://cdli.earth/dl/photo/{p}.jpg"
SEED = "I-245 2026-11-28"
SHEET_N = 20
OWN = re.compile(r"^(faces_(ob|mb|nb)_cdlip(_cols)?|train_(ob|mb|nb)_cdliphoto)$")
# rebuilds of a FACE_SETS set from the same photos and manifest (the I-276 / I-277 refreshes, gold parse v3 and the
# I-124 lists): the same tablets as the set they rebuild, so never "another face set" and never trained data here
REBUILDS = {"faces_nb3_cdlip": "faces_nb_cdlip", "faces_ob_cdlip2": "faces_ob_cdlip",
            # I-537's retired experiment set (unread x as <x>; 0f87a18708:scripts/data/unread_targets.py): the same photos
            "faces_nb3_cdlip_unread": "faces_nb_cdlip",
            # I-330 (scripts/data/view_filter_rebuild.py): faces_nb3_cdlip rebuilt under the view filter
            "faces_nb3vf_cdlip": "faces_nb_cdlip",
            "faces_nb3vf2_cdlip": "faces_nb_cdlip",   # and again under the view filter v1 (the v2 rebuild)
            # I-244 (scripts/data/mb_round.py): faces_mb_cdlip's period-agreeing tablets, converter v1 / gold parse v3
            "faces_mb_cdlip2": "faces_mb_cdlip", "faces_mb_cdlip2_cols": "faces_mb_cdlip_cols"}


def data() -> Path:
    return E.data_dir()


def pool_file() -> Path:
    return data() / "derived" / "ebl_cdliphoto_pool.json"


def head_file() -> Path:
    return data() / "derived" / "ebl_cdliphoto_head.jsonl"


def train_dir(k: str) -> Path:
    return data() / f"train_{k}_cdliphoto"


def h(s: str) -> str:
    return hashlib.sha1((SEED + s).encode("utf-8")).hexdigest()


def numbered_lines(atf: str) -> int:
    return sum(1 for ln in (atf or "").splitlines() if ln[:1].isdigit())


def load_ebl() -> dict[str, dict[str, Any]]:
    files = sorted((data() / "ext" / "ebl_api").glob("retrieve_all_*.json"))
    if not files:
        raise MissingInputError(reason=f"{data() / 'ext' / 'ebl_api'}/retrieve_all_*.json missing "
                                       "(scripts/data/ebl_retrieve_all.py)", path=str(data() / "ext" / "ebl_api"))
    return {x["_id"]: x for f in files for x in json.load(open(f, encoding="utf-8"))["fragments"]}


def cdli_of_export(ebl: dict[str, Any]) -> dict[str, str]:
    return {i: c for i, x in ebl.items() if (c := (x.get("externalNumbers") or {}).get("cdliNumber") or "")}


def photo_records(cat26: dict[str, Any]) -> dict[str, str]:
    """{P: how the 2026 snapshot records a photo}: an artifact_assets.csv photo asset, the catalogue's photo_up flag."""
    f = C.snapshot_dir("2026") / "artifact_assets.csv"
    out: dict[str, str] = {}
    with open(f, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["asset_type"] == "photo":
                out[r["P"]] = "photo asset"
    if not out:
        raise MissingInputError(reason=f"no photo assets in {f}", path=str(f))
    for p, r in cat26.items():
        if (r.get("photo_up") or "").strip() and p not in out:
            out[p] = "photo_up flag"
    return out


def own(path: Path) -> bool:
    return bool(OWN.match(path.name)) or path.name in REBUILDS


def trained_ids(link: dict[str, str]) -> tuple[set[str], dict[str, str]]:
    """({every id in a training or photo data dir, plus the CDLI numbers its eBL ids carry}, {id: where}) less this
    collection's own dirs: data/*/index.jsonl, data/train_*/ids.txt, data/ext/ebl_photos*/ids.txt."""
    where: dict[str, str] = {}
    idx = [f for f in sorted(data().glob("*/index.jsonl")) if not own(f.parent)]
    if not idx:
        raise MissingInputError(reason=f"no {data()}/*/index.jsonl: the training sets cannot be listed (rule 4)",
                                path=str(data()))
    for f in idx:
        for p in E.dir_pids(f.parent)[0]:
            where.setdefault(p, f.parent.name)
    for f in [*sorted(data().glob("train_*/ids.txt")), *sorted((data() / "ext").glob("ebl_photos*/ids.txt"))]:
        if own(f.parent):
            continue
        for p in f.read_text(encoding="utf-8").split():
            where.setdefault(p, f.parent.name)
    sel = E.ebl_cdli_of()
    for i in list(where):
        for c in (link.get(i), sel.get(i)):
            if c not in (None, ""):
                where.setdefault(c, f"{where[i]} (CDLI record of {i})")
    return set(where), where


def visible(gold: str, pid: str) -> tuple[int, int]:
    """(visible gold signs on every surface, on the obverse and reverse) of a C-ATF text; the parser may raise."""
    t = A.parse(gold, pid)
    n = fr = 0
    for ln in t.lines:
        k = sum(1 for z in ln.signs if z.visible and z.reading != "x")
        n += k
        fr += k if ln.surface in ("obverse", "reverse") else 0
    return n, fr


def composition_hits(cands: dict[str, str], ref: dict[str, str]) -> dict[str, list[str]]:
    """{candidate: reference ids it shares a composition with}: nb_cdli_dedup's looser rule (sign 3-grams without the
    line break, Jaccard >= .5 or containment >= .6 of >= 30 3-grams), with which nb-cdli-val was drawn against the NB
    sets; formulaic receipts of one archive (SPAB) meet it below the §69 near-copy line. A reference text the parser
    refuses stops the run (rule 4)."""
    from cuneiform import composition_groups as D
    rg = {k: D.grams(t) for k, t in ref.items()}
    inv: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for k, gs in rg.items():
        for x in gs:
            inv[x].add(k)
    out = {}
    for p, t in cands.items():
        q = D.grams(t)
        if not q:
            continue
        n = Counter(j for x in q for j in inv.get(x, ()))
        hit = []
        for j, m in n.items():
            small = min(len(q), len(rg[j]))
            if m / len(q | rg[j]) >= D.JACC or (small >= 30 and m / small >= D.CONT):
                hit.append(j)
        if hit:
            out[p] = sorted(hit)
    return out


class Guards:
    """The sets a candidate is checked against (pool): frozen {id: set code}, excl (held-out ids), held_keys {museum
    key: a held-out id}, held_cdli (CDLI records of held-out eBL ids), trained (ids in training or photo data dirs),
    trained_keys (their museum keys), by_cdli {CDLI number: the eBL ids carrying it}."""

    def __init__(self, frozen: dict[str, str], excl: set[str], held_keys: dict[str, str], held_cdli: set[str],
                 trained: set[str], trained_keys: set[str], by_cdli: dict[str, set[str]]) -> None:
        self.frozen, self.excl, self.held_keys, self.held_cdli = frozen, excl, held_keys, held_cdli
        self.trained, self.trained_keys, self.by_cdli = trained, trained_keys, by_cdli


def left_out_reason(x_id: str, p: str, *, has_eph: bool, keys: set[str], g: Guards) -> str | None:
    """Why eBL fragment x_id, carrying CDLI record p (museum keys `keys`), stays out of the pool, first reason first;
    None when it is a candidate. The fragment, its record and every other eBL record of that number are checked."""
    links = {x_id, p} | g.by_cdli.get(p, set())
    if has_eph:
        return "eBL has its own photo (the ebl_photos.py route)"
    for j in sorted(links):
        if j in g.frozen:
            return f"frozen set ({g.frozen[j]})"
    if links & g.excl:
        return "held out (exclusions, near-copies, museum twins)"
    if p in g.held_cdli:
        return "same object as a held-out record (CDLI link)"
    hit = sorted(keys & g.held_keys.keys())
    if hit:
        j = g.held_keys[hit[0]]
        return f"same object as a held-out record (museum key; {g.frozen.get(j, 'excluded')})"
    if links & g.trained:
        return "in a training or photo data dir"
    if keys & g.trained_keys:
        return "same object as a trained record (museum key)"
    if g.by_cdli.get(p, set()) - {x_id}:
        return "several eBL records carry the CDLI number"
    return None


def _pool_guards(link: dict[str, str], sel_link: dict[str, str], mus: dict[str, Any]) -> Guards:
    """pool's Guards: LINK, SEL_LINK: eBL id -> CDLI number (the export's, the selections'); MUS: the catalogue's
    museum numbers."""
    by_cdli: dict[str, set[str]] = defaultdict(set)
    for i, c in {**sel_link, **link}.items():
        by_cdli[c].add(i)
    frozen, excl, hk, held_cdli = PG.held_out(link, sel_link, mus)
    tr, _where = trained_ids(link)
    tk = set().union(set(), *(E.id_museum_keys(i, link.get(i) or sel_link.get(i), mus) for i in tr))
    return Guards(frozen=frozen, excl=excl, held_keys=hk, held_cdli=set(held_cdli), trained=tr, trained_keys=tk,
                  by_cdli=by_cdli)


def pool() -> None:
    from cuneiform import frozen_copies as M
    console.utf8()
    ebl = load_ebl()
    link = cdli_of_export(ebl)
    sel_link = E.ebl_cdli_of()
    cat26, cat22 = C.catalogue("2026"), C.catalogue("2022")
    tx26, tx22 = C.texts("2026"), C.texts("2022")
    photo = photo_records(cat26)
    mus = E.catalogue_museum_numbers()
    g = _pool_guards(link, sel_link, mus)
    funnel: dict[str, Counter[str]] = {k: Counter() for k in PERIODS}
    why: dict[str, DropLog] = {k: DropLog() for k in PERIODS}
    cands: list[dict[str, Any]] = []
    per_key = {v: k for k, v in PERIODS.items()}
    for x_id, x in sorted(ebl.items()):
        k = per_key.get((x.get("script") or {}).get("period") or "")
        if k in (None, ""):
            continue
        atf = x.get("atf") or ""
        funnel[k]["eBL fragments"] += 1
        p = link.get(x_id, "")
        if not through(funnel[k], why[k], x_id, (
                (f"with >= {MIN_LINES} numbered lines", numbered_lines(atf) >= MIN_LINES,
                 f"fewer than {MIN_LINES} numbered lines"), ("and a CDLI number", bool(p), "no CDLI number"),
                ("whose CDLI record has a photo record", p in photo, "its CDLI record has no photo record"))):
            continue
        has_eph = bool(x.get("hasPhoto"))
        funnel[k]["of which eBL has a photo too"] += has_eph
        r = left_out_reason(x_id, p, has_eph=has_eph, keys=E.id_museum_keys(x_id, p, mus), g=g)
        if r not in (None, ""):
            why[k].add(x_id, r)
            continue
        gold = A.ebl_to_cdli(atf)
        try:
            n_vis, n_face = visible(gold, p)
        except Exception as e:                       # noqa: BLE001  (counted by reason; the builder would drop it)
            why[k].add(x_id, f"converted eBL ATF the parser refuses ({type(e).__name__})")
            continue
        if n_vis < MIN_SIGNS:
            why[k].add(x_id, f"fewer than {MIN_SIGNS} visible gold signs")
            continue
        c26 = cat26.get(p) or {}
        cands.append({"P": p, "ebl_id": x_id, "period": k, "ebl_period": PERIODS[k],
                      "cdli_period": (cat26.get(p) or cat22.get(p) or {}).get("period") or "",
                      "photo_record": photo[p], "cdli_atf": p in tx26 or p in tx22,
                      "museum_no": c26.get("museum_no") or (cat22.get(p) or {}).get("museum_no") or "",
                      "designation": c26.get("designation") or "", "provenience": c26.get("provenience") or "",
                      "cdli_genre": c26.get("genre") or "", "join": "+" in (c26.get("museum_no") or ""),
                      "ebl_genres": [" > ".join(g["category"]) for g in x.get("genres") or []],
                      "site": (x.get("archaeology") or {}).get("site") or "", "lines": numbered_lines(atf),
                      "visible_signs": n_vis, "face_signs": n_face, "gold": gold})
    # near-copies of a frozen or evaluation text (§69), as the MB census checked its candidates
    ref_ids = set(g.frozen) | E.eval_pids() | E.ob_val_pids() | E.ur3_val_pids()
    ref = M.frozen_texts(ref_ids, {**tx22, **tx26})
    del tx22, tx26
    hits, unparsed = M.near_copy_hits({c["P"]: c["gold"] for c in cands}, ref)
    if unparsed:
        raise CheckFailedError(reason=f"near-copy check: the parser refused {len(unparsed)} candidates it had parsed: "
                                      f"{unparsed[:5]}", check="invariant", ids=tuple(map(str, unparsed)))
    comp = composition_hits({c["P"]: c["gold"] for c in cands if not hits.get(c["P"], [])}, ref)
    kept = PG.drop_text_copies(cands, hits, comp, why)
    out = {"date": str(date.today()), "seed": SEED, "periods": PERIODS, "ebl_converter": A.EBL_CONVERTER,
           "ebl_export": "data/ext/ebl_api/retrieve_all_*.json (eBL /fragments/retrieve-all, 2026-11-23)",
           "cdli_snapshot": C.snapshot_record("2026"), "near_copies": E.near_copies_rule(E.LATEST_NEAR_COPIES),
           "museum_key_rule": MUSEUM_KEY_RULE, "museum_twins": E.MUSEUM_TWINS,
           "near_copy_reference_texts": len(ref), "near_copy_hits": hits, "composition_hits": comp,
           "funnel": {k: dict(v) for k, v in funnel.items()},
           "left_out": saved_groups(beside(pool_file()), why), "candidates": kept}
    pool_file().write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    _print_pool(kept, funnel, why, len(ref), len(hits))


def _print_pool(kept: list[dict[str, Any]], funnel: dict[str, Counter[str]], why: dict[str, DropLog], n_ref: int,
                n_hits: int) -> None:
    """pool's summary: per period its funnel, the reasons left out and the candidates KEPT; then the near-copy check
    (N_REF reference texts, N_HITS hits)."""
    for k in PERIODS:
        n = sum(c["period"] == k for c in kept)
        print(f"{k}: {dict(funnel[k])}\n    left out {dict(why[k].most_common())}\n    candidates {n}")
    print(f"near-copy check against {n_ref} frozen/evaluation texts: {n_hits} hits -> {pool_file()}")


# ---- HEAD and fetch --------------------------------------------------------------------------------------------------
class Rate:
    """At most `per_s` request starts a second over all threads."""

    def __init__(self, per_s: float) -> None:
        self.gap, self.next, self.lock = 1.0 / per_s, time.monotonic(), threading.Lock()

    def wait(self) -> None:
        with self.lock:
            t = max(self.next, time.monotonic())
            self.next = t + self.gap
        time.sleep(max(0.0, t - time.monotonic()))


def read_head() -> dict[str, dict[str, Any]]:
    f = head_file()
    if not f.exists():
        return {}
    return {r["pid"]: r for r in map(json.loads, open(f, encoding="utf-8")) if r.get("status") is not None}


def main_photo(r: dict[str, Any] | None) -> bool:
    return bool(r and r.get("status") == 200 and str(r.get("type", "")).startswith("image"))


def candidates() -> list[dict[str, Any]]:
    if not pool_file().exists():
        raise MissingInputError(reason=f"{pool_file()} missing (run pool)", path=str(pool_file()))
    return json.loads(pool_file().read_text(encoding="utf-8"))["candidates"]


def pool_converter() -> str:
    """The eBL converter the pool's golds were converted with (its "ebl_converter"; a pool written before the field,
    by its date: atf.dated_converter, IDEAS I-298)."""
    pd = json.loads(pool_file().read_text(encoding="utf-8"))
    return cast("str", pd.get("ebl_converter") or A.dated_converter(pd["date"], str(pool_file())))


def head() -> None:
    import requests
    from cuneiform import http
    cs = candidates()
    have = read_head()
    todo = sorted({c["P"] for c in cs} - set(have))
    S = requests.Session(); S.headers["User-Agent"] = http.USER_AGENT
    rate, lock, rows = Rate(RATE), threading.Lock(), dict(have)

    def one(p: str) -> None:
        url = URL.format(p=p)
        try:
            rate.wait()
            r = S.head(url, timeout=60, allow_redirects=True)
            v = {"pid": p, "url": url, "status": r.status_code, "type": r.headers.get("Content-Type", ""),
                 "length": r.headers.get("Content-Length"), "date": time.strftime("%Y-%m-%d %H:%M")}
        except requests.RequestException as e:
            v = {"pid": p, "url": url, "status": None, "error": type(e).__name__}
        with lock:
            rows[p] = v
    print(f"HEAD {len(todo)} of {len(cs)} candidates at <= {RATE} requests/s", flush=True)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(one, todo))
    head_file().write_text("".join(json.dumps(rows[p]) + "\n" for p in sorted(rows)), encoding="utf-8", newline="\n")
    for k in PERIODS:
        ps = [c["P"] for c in cs if c["period"] == k]
        print(f"{k}: {len(ps)} candidates, main photo {sum(main_photo(rows.get(p)) for p in ps)}, "
              f"{dict(Counter(str(rows.get(p, {}).get('status')) for p in ps))}")
    print(f"-> {head_file()}")


def fetch() -> None:
    import requests
    from cuneiform import cdli, http, provenance as Prov
    cs = candidates()
    hd = read_head()
    missing = sorted(c["P"] for c in cs if c["P"] not in hd)
    if missing:
        raise MissingInputError(reason=f"{len(missing)} candidates never HEAD-checked (run head): {missing[:5]}",
                                ids=tuple(missing))
    S = requests.Session(); S.headers["User-Agent"] = http.USER_AGENT
    rate = Rate(RATE)
    for k in BUILD:
        d = train_dir(k)
        (d / "photos").mkdir(parents=True, exist_ok=True)
        mine = [c for c in cs if c["period"] == k]
        log, lock = cdli.FetchLog(d / "fetch_failures.jsonl"), threading.Lock()

        def one(c: dict[str, Any], d: Path = d, log: cdli.FetchLog = log, lock: threading.Lock = lock) -> None:
            p = c["P"]
            fp = d / "photos" / f"{p}.jpg"
            if not main_photo(hd[p]):
                with lock:
                    log.fail(p, f"HEAD {hd[p].get('status') or hd[p].get('error')} {hd[p].get('type', '')}".strip())
                return
            if fp.exists():
                return
            try:
                rate.wait()
                x = S.get(URL.format(p=p), timeout=180)
                why = cdli.photo_outcome(x.status_code, x.content)
                if why == "ok":
                    fp.write_bytes(x.content)
            except requests.RequestException as e:
                why = cdli.photo_outcome(None, None, type(e).__name__)
            if why == "ok":
                Prov.record(fp, source="CDLI", image_url=URL.format(p=p), page_url=f"{cdli.BASE}/artifacts/{int(p[1:])}",
                            note=f"main photo of {p}, the CDLI record of eBL fragment {c['ebl_id']} (gold: eBL's "
                                 f"transliteration; IDEAS I-245)")
            else:
                with lock:
                    log.fail(p, why)
        todo = [c for c in mine if main_photo(hd[c["P"]]) and not (d / "photos" / f"{c['P']}.jpg").exists()]
        print(f"{k}: GET {len(todo)} of {sum(main_photo(hd[c['P']]) for c in mine)} main photos ({len(mine)} "
              f"candidates)", flush=True)
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(one, mine))
        print(log.save(), flush=True)
        write_dir(k, mine, hd, pool_converter())


def write_dir(k: str, mine: list[dict[str, Any]], hd: dict[str, Any], converter: str) -> None:
    """The training dir of period K: texts.jsonl (the pool's golds, eBL converter CONVERTER: pool_converter) with its
    sidecar, ids.txt, manifest.jsonl and SOURCE.txt."""
    d = train_dir(k)
    got = [c for c in mine if (d / "photos" / f"{c['P']}.jpg").exists()]
    A.write_texts(d / "texts.jsonl", ({"pid": c["P"], "atf": c["gold"]} for c in got), converter=converter,
                  source="eBL export ATF (data/ext/ebl_api) through atf.ebl_to_cdli (collect_ebl_cdliphoto.py)")
    (d / "ids.txt").write_text("".join(f"{c['P']}\n" for c in got), encoding="utf-8", newline="\n")
    with open(d / "manifest.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps({**{a: b for a, b in c.items() if a != "gold"}, "head": hd.get(c["P"]),
                                 "fetched": (d / "photos" / f"{c['P']}.jpg").exists()}, ensure_ascii=False) + "\n"
                     for c in mine)
    (d / "SOURCE.txt").write_text(
        f"{PERIODS[k]} eBL transliterations whose only photo is a CDLI one, collected {date.today()} by "
        f"scripts/data/collect_ebl_cdliphoto.py (IDEAS I-245, FINDINGS §86 item 90).\n"
        f"Ids are CDLI P-numbers (the photo's record); manifest.jsonl gives each one's eBL fragment (ebl_id).\n"
        f"GOLD: texts.jsonl, the eBL export's ATF (data/ext/ebl_api/retrieve_all_*.json, 2026-11-23) converted by "
        f"atf.ebl_to_cdli, as NB val's gold; never the CDLI corpus (build with this folder's texts.jsonl).\n"
        f"Pool: data/derived/ebl_cdliphoto_pool.json ({len(mine)} candidates; rules in the script's docstring; "
        f"near-copies {E.near_copies_rule(E.LATEST_NEAR_COPIES)}; museum keys {MUSEUM_KEY_RULE}). Photos: "
        f"https://cdli.earth/dl/photo/<P>.jpg, HEAD-checked first (data/derived/ebl_cdliphoto_head.jsonl), originals "
        f"as served, each with a .prov.json; {len(got)} fetched, {len(mine) - len(got)} not (fetch_failures.jsonl, "
        f"with the reason).\n", encoding="utf-8", newline="\n")
    print(f"{d}: {len(got)} of {len(mine)} candidates with a photo")


# ---- build -------------------------------------------------------------------------------------------------------------
def build() -> None:
    script = Path("scripts/data/build_face_dataset.py")
    if not script.exists():
        raise MissingInputError(reason=f"{script} missing: run from the repository root", path=str(script))
    for k in BUILD:
        src = train_dir(k)
        if not (src / "ids.txt").exists():
            raise MissingInputError(reason=f"{src}/ids.txt missing (run fetch)", path=f"{src}/ids.txt")
        for name, cols in FACE_SETS[k].items():
            out = data() / name
            if (out / "index.jsonl").exists():
                print(f"{out} exists; never rebuilt")
                continue
            env = dict(os.environ, **BUILD_ENV)
            env.pop("COLUMNS", None)
            for v in ("SWAP_FILE", "DROP_FILE", "IDS_FILE", "TEXTS_FILE", "EXCLUSIONS"):
                env.pop(v, None)
            if cols:
                env["COLUMNS"] = "1"
            print(f"== {name} ({'COLUMNS=1 ' if cols else ''}{' '.join(f'{a}={b}' for a, b in BUILD_ENV.items())})",
                  flush=True)
            subprocess.run([sys.executable, str(script), str(src), str(out), "2"], check=True, env=env)
            (out / "SOURCE.txt").write_text(
                f"Faces of {src.name} ({PERIODS[k]} eBL transliterations on their CDLI photos; IDEAS I-245), built "
                f"{date.today()} by scripts/data/collect_ebl_cdliphoto.py build: "
                f"{'COLUMNS=1 ' if cols else ''}PYTHONIOENCODING=utf-8 "
                f"build_face_dataset.py data/{src.name} data/{name} 2 (rows carry dollars; gold: {src.name}/texts.jsonl, "
                f"eBL ATF via atf.ebl_to_cdli). No swap or drop list: none has been made for these photos.\n",
                encoding="utf-8", newline="\n")


# ---- check ---------------------------------------------------------------------------------------------------------------
FACES = ("obverse", "reverse")   # build_face_dataset.FACES: the faces the builder crops
SIGN_OK = re.compile(r"^(\|[^|\s]+\||[A-Z0-9][A-Za-z0-9@~×%&+.()\-'/]*|<nl>)$")   # the faces-nb2t job's check


def check() -> None:
    console.utf8()
    cs = candidates()
    # (a) conversion: what the builder will take from each candidate's gold
    agg, bad_tok = PG.conversion_counts(cs, BUILD, FACES, SIGN_OK)
    for k in BUILD:
        print(f"{k}: {dict(agg[k])}; non-sign-looking tokens {sum(bad_tok[k].values())} {bad_tok[k].most_common(8)}")
    sample = sorted((c for c in cs if c["period"] in BUILD), key=lambda c: h(c["P"]))[:6]
    for c in sample:
        t = A.parse(c["gold"], c["P"])
        print(f"\n--- {c['P']} = eBL {c['ebl_id']} ({c['period']}): C-ATF head and the builder's targets")
        print("\n".join(c["gold"].splitlines()[:8]))
        for s in FACES:
            gl = [ln for ln in t.lines if ln.surface == s]
            if gl:
                seq, nvis, cf = FT.face_target(gl)
                print(f"  {s}: {len(gl)} lines, {nvis} visible signs, clean {cf}: {' '.join(seq[:24])}")
    other = Counter(ln.split(None, 1)[0] for c in cs if c["period"] in BUILD for ln in c["gold"].splitlines()
                    if ln.strip() and not ln[:1].isdigit() and ln[:1] in "@$#&")
    print("\nnon-numbered line kinds:", other.most_common(25))
    # (b) guards on the built sets, once they exist
    if all((data() / n / "index.jsonl").exists() for k in BUILD for n in FACE_SETS[k]):
        guards()
    else:
        print("face sets not built yet: guards not checked")


def built_rows() -> dict[str, list[dict[str, Any]]]:
    out = {}
    for k in BUILD:
        for name in FACE_SETS[k]:
            f = data() / name / "index.jsonl"
            if not f.exists():
                raise MissingInputError(reason=f"{f} missing (run build)", path=str(f))
            out[name] = [json.loads(ln) for ln in ODR.file_lines(f) if ln.strip()]
    return out


def manifest(k: str) -> dict[str, dict[str, Any]]:
    return {r["P"]: r for r in map(json.loads, open(train_dir(k) / "manifest.jsonl", encoding="utf-8"))}


def guards() -> None:
    """Every built tablet against every guard, from scratch (not from the pool's bookkeeping): stops on a hit."""
    mus = E.catalogue_museum_numbers()
    frozen = set().union(*(set(E.guarded_ids(c, ids)) for c, _r, ids, _s in E.frozen_sets()))
    near = E.near_copies_latest()
    ex = (E.training_exclusions() | E.text_exclusions(E.LATEST_NEAR_COPIES) | E.ob_val_pids() | E.ur3_val_pids()
          | set(near) | set().union(set(), *near.values()) | set().union(set(), *E.museum_twins().values()))
    ex -= E.released_pids(training=True)
    ebl = load_ebl()
    link = {**E.ebl_cdli_of(), **cdli_of_export(ebl)}
    rows = built_rows()
    others: dict[str, set[str]] = {}
    for f in sorted(data().glob("faces_*/index.jsonl")):
        if f.parent.name not in rows and f.parent.name not in REBUILDS:
            others[f.parent.name] = E.dir_pids(f.parent)[0]
    problems = PG.built_problems(rows, manifest, (frozen, ex), others, (link, mus))
    print(f"guards: {sum(len({r['pid'] for r in rs}) for rs in rows.values())} built tablets against {len(frozen)} "
          f"frozen ids, {len(ex)} exclusions, {len(others)} other face sets: {len(problems)} problems")
    if problems:
        raise CuneiformError(reason="\n".join(problems[:30]))


# ---- report ------------------------------------------------------------------------------------------------------------
def face_stats(name: str) -> dict[str, Any]:
    f = data() / name / "index.jsonl"
    if not f.exists():
        raise MissingInputError(reason=f"missing {f}", path=str(f))
    faces = signs = 0
    pids = set()
    for ln in ODR.file_lines(f):
        if ln.strip():
            r = json.loads(ln)
            faces += 1
            pids.add(r["pid"])
            signs += sum(1 for s in r["signs"] if s != "<nl>")
    return {"faces": faces, "tablets": len(pids), "signs": signs}


def report() -> None:
    pd = json.loads(pool_file().read_text(encoding="utf-8"))
    cs = pd["candidates"]
    hd = read_head()
    out = {"date": str(date.today()), "baseline_sets": BASELINE, "periods": {}}
    for k in PERIODS:
        mine = [c for c in cs if c["period"] == k]
        row = {"period": PERIODS[k], "funnel": pd["funnel"][k], "left_out": pd["left_out"][k],
               "candidates": len(mine), "candidate_visible_signs": sum(c["visible_signs"] for c in mine),
               "head_checked": sum(c["P"] in hd for c in mine),
               "main_photo": sum(main_photo(hd.get(c["P"])) for c in mine),
               "head_status": dict(Counter(str(hd.get(c["P"], {}).get("status")) for c in mine)),
               "cdli_period_agrees": sum(c["cdli_period"].startswith(PERIODS[k]) for c in mine),
               "cdli_has_atf": sum(c["cdli_atf"] for c in mine), "joins": sum(c["join"] for c in mine)}
        if k in BUILD:
            d = train_dir(k)
            row["fetched"] = len((d / "ids.txt").read_text(encoding="utf-8").split()) if (d / "ids.txt").exists() else 0
            built = {n: face_stats(n) for n in FACE_SETS[k] if (data() / n / "index.jsonl").exists()}
            drops = {n: ODF.FaceSetDrops.read(data() / n / "drops.json").as_dict()["dropped"]
                     for n in built if (data() / n / "drops.json").exists()}
            base = {n: face_stats(n) for n in BASELINE[k]}
            tot = {a: sum(v[a] for v in built.values()) for a in ("faces", "signs")}
            tab = len(set().union(set(), *({json.loads(ln)["pid"] for ln in ODR.file_lines(data() / n / "index.jsonl")}
                                           for n in built)))
            btot = {a: sum(v[a] for v in base.values()) for a in ("faces", "signs")}
            row |= {"built": built, "drops": drops, "faces": tot["faces"], "face_tablets": tab, "gold_signs": tot["signs"],
                    "baseline": base, "baseline_faces": btot["faces"], "baseline_signs": btot["signs"],
                    "pct_faces": round(100 * tot["faces"] / btot["faces"], 1),
                    "pct_signs": round(100 * tot["signs"] / btot["signs"], 1)}
        out["periods"][k] = row
    f = data() / "derived" / "ebl_cdliphoto_report.json"
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{'period':6} {'cands':>6} {'main':>5} {'fetched':>7} {'tablets':>7} {'faces':>6} {'signs':>7} "
          f"{'%faces':>7} {'%signs':>7}")
    for k, r in out["periods"].items():
        print(f"{k:6} {r['candidates']:6} {r['main_photo']:5} {r.get('fetched', '-'):>7} {r.get('face_tablets', '-'):>7} "
              f"{r.get('faces', '-'):>6} {r.get('gold_signs', '-'):>7} {r.get('pct_faces', '-'):>7} "
              f"{r.get('pct_signs', '-'):>7}")
    print(f"-> {f}")


# ---- contact sheet -----------------------------------------------------------------------------------------------------
def sheet() -> None:
    """SHEET_N seeded faces per period, PER_SHEET to an image: the photo (left), the face crop (right) and the row."""
    import cv2
    from PIL import Image, ImageDraw
    rows = built_rows()
    font = FS.sheet_font()
    W, TH, PER_SHEET = 1400, 300, 5
    for k in BUILD:
        rs = [(n, r) for n, v in rows.items() if n.split("_")[1] == k for r in v]
        pick = sorted(rs, key=lambda nr: h(nr[1]["file"]))[:SHEET_N]
        man = manifest(k)
        for s0 in range(0, len(pick), PER_SHEET):
            part = pick[s0:s0 + PER_SHEET]
            canvas = Image.new("RGB", (W, TH * len(part)), "white")
            dr = ImageDraw.Draw(canvas)
            for i, (name, r) in enumerate(part):
                y = i * TH
                ph = cv2.imread(str(train_dir(k) / "photos" / f"{r['pid']}.jpg"), cv2.IMREAD_REDUCED_COLOR_2)
                if ph is None:
                    raise MissingInputError(subject=r["pid"], reason="photo unreadable",
                                            path=str(train_dir(k) / "photos" / f"{r['pid']}.jpg"), ids=(r["pid"],))
                x0 = FS.paste_pair(canvas, ph, data() / name / "faces" / r["file"], y, (W, TH))
                m = man[r["pid"]]
                first = list(itertools.takewhile(lambda t: t != "<nl>", r["signs"]))
                tag = (f"{' col ' + str(r['column']) if 'column' in r else ''}"
                       f"{' band ' + str(r['band']) if 'band' in r else ''}")
                txt = (f"{s0 + i + 1}. {r['pid']} ({m['museum_no'][:30]}) = eBL {m['ebl_id']}   {r['face']}{tag}, "
                       f"{r['n_lines']} gold lines   CDLI: {m['designation'][:40]}, {m['cdli_period'][:22]}\n"
                       f"line 1: {' '.join(first)[:140]}")
                dr.text((x0, y + TH - 66), txt, fill="black", font=font)
                dr.line([(0, y + TH - 1), (W, y + TH - 1)], fill=(160, 160, 160))
            f = data() / "derived" / f"ebl_cdliphoto_sheet_{k}_{s0 // PER_SHEET + 1}.jpg"
            canvas.save(f, quality=88)
            print(f"-> {f}")
        print(f"{k}: {len(pick)} faces of {len(rs)}")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"pool": pool, "head": head, "fetch": fetch, "build": build, "check": check, "report": report,
     "sheet": sheet}.get(cmd, lambda: sys.exit(__doc__))()
