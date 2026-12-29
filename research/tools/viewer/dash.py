"""Dashboards over the registry (IDEAS I-246): the corpus explorer, the tablet lookup, the headlines, the work page,
training runs and the ideas browser. Read only; no torch, no GPU.

Corpus explorer (#corpus): a pivot over the registry's corpus table (cuneiform.registry.coverage.corpus_view, the view behind
`reg.py coverage`). It is aggregated in DuckDB on the server: the corpus table is built once per registry generation
(regstore: in the background from the viewer's start, the pages' cheaper tables first; about 5 s warm, a minute or more
when cache parts must be recomputed: until then the page shows the build's progress), reduced to the slim table `cx` (one
row per text: the dimensions as display keys, the measures as flags), and every pivot is a GROUP BY over cx, cached per
query string. A generation is replaced in the background when the sources change or after regstore.TTL seconds, while
the old one keeps answering; `refresh=1` (the page's reload) starts that now.

  dimensions  DIMS: period, provenience, collection (where held; the catalogue's collection, else the museum-number
              prefix), genre, language, object type, source (which catalogue holds the text), transliteration (cdli /
              ebl / both / none), photo check (photo_state), reader period, photo kind, status. A missing value is
              the key "(none)", as in reg.py coverage.
  measures    MEASURES: texts, transliterated, untransliterated, signs, the photo kinds, photo record unconfirmed, no
              record unchecked, never checked (shown with its share of the row), usable photo, both, photo with no
              transliteration, downloaded, trained, held out, excluded, free, same object used, new trainable, new
              photo only (IDEAS I-297; the words are registry.DEFINITIONS'); each with the row condition a
              click-through lists (signs: the transliterated).
  filters     f.<dim>=<key> (repeatable: any of the keys), x.<dim>=<key> (none of them: the "other" row), has=<measure>
              (repeatable: rows the measure counts).

Tablet lookup (#tablet?id=; dash_tablets.py): by P-number, museum number (normalised: case, dots, spaces and leading zeros ignored),
eBL id or designation; everything the registry knows about the text and the ids linked to it.
The reads of record (dash_reports.headlines(): the Results page, #results), the queue (#work), training runs (#training, formerly #curves), ideas (#ideas) and findings
(#findings, IDEAS I-304: the F-NNNN records, also shown beside each read of record and each model's training
curves): see tools/viewer/README.md."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs

import pandas as pd

import regstore as RS
import viewer_core as V

from cuneiform.registry import database as RG
from cuneiform.registry import coverage as RCOV

if TYPE_CHECKING:
    from collections.abc import Callable

HERE = Path(__file__).resolve().parent
# the checkout whose runs/, logs/, jobs/, notebook/ and benchmark/ history the work and headline pages read (a worktree
# points it at the main checkout, where the runner runs); the frozen sets are always this package's (evalsets)
ROOT = Path(os.environ.get("CUNEIFORM_ROOT") or V.ROOT).resolve()
MAKE: Callable[[], RG.Registry] | None = None   # tests replace it: a function returning a Registry

USABLE = ", ".join(f"'{k}'" for k in RCOV.USABLE_KINDS)
# key -> (label, SQL of the display key over the corpus table, what it is)
DIMS: dict[str, tuple[str, str, str]] = {
    "period": ("period", RCOV.PERIOD_KEY,
               ("CDLI catalogue period; an eBL-only row: eBL's script period; a CDLI record with none: \"(eBL: <period>)\", "
                "the script period of its linked eBL fragments (not CDLI's value), else (none)")),
    "provenience": ("provenience", "coalesce(nullif(provenience, ''), '(none)')", "where it was found (CDLI catalogue)"),
    "collection": ("collection", "coalesce(nullif(collection, ''), '(none)')",
                   "where it is held: the CDLI catalogue's collection, else the museum-number prefix (collection_from)"),
    "genre": ("genre", "coalesce(nullif(genre, ''), '(none)')", "CDLI catalogue genre; an eBL-only row: eBL's genre"),
    "language": ("language", "coalesce(nullif(language, ''), '(none)')", "CDLI catalogue language"),
    "object_type": ("object type", "coalesce(nullif(object_type, ''), '(none)')", "CDLI catalogue object type"),
    "source": ("source", ("CASE WHEN id_kind = 'ebl' THEN 'eBL only' WHEN in_2022 AND in_2026 THEN 'CDLI 2022 + 2026' "
                          "WHEN in_2026 THEN 'CDLI 2026 only' ELSE 'CDLI 2022 only' END"),
               "which catalogue holds the text: both CDLI snapshots, one, or eBL only (no CDLI record)"),
    "translit": ("transliteration", "coalesce(translit, 'none')", "whose transliteration has signs: cdli, ebl, both, none"),
    "photo_state": ("photo check", "photo_state",
                    ("confirmed (a usable photo) | photo record, unconfirmed (never checked; CDLI holds a photo asset "
                     "record, which predicted a photo 94-100% of the time in the photo check) | no record, unchecked | "
                     "checked, none | no CDLI record (an eBL fragment with no CDLI number)")),
    "reader_period": ("reader period", "coalesce(reader_period, '(no reader)')",
                      "the recipe period (benchmark/current_recipe.json) whose reader covers the text, else (no reader)"),
    "photo_kind": ("photo kind", "photo_kind",
                   ("first of main, detail, lineart, photo (held, URL not recorded); none = checked absent; no CDLI "
                    "record = an eBL fragment with no CDLI number (nothing to check); unknown = a CDLI photo never checked")),
    "status": ("status", ("CASE WHEN status = 'free' AND translit IS NOT NULL AND usable_photo THEN 'free' "
                          "WHEN status = 'free' THEN 'not usable yet' ELSE status END"),
               ("local status, the first that applies: held out, excluded, trained, else free (transliterated and a "
                "usable photo: the free measure, reg.py coverage's) or not usable yet (lacks one of them)")),
}
# key -> (label, aggregate over cx, row condition over cx (None: every row), what it counts)
_C = "count(*) FILTER (WHERE {})"
_NO_CDLI = f"photo_kind = '{RCOV.NO_CDLI}'"
MEASURES: dict[str, tuple[str, str, str | None, str]] = {
    "texts": ("texts", "count(*)", None, "texts: a CDLI P-number of either snapshot, or an eBL fragment with no CDLI record"),
    "transliterated": ("transliterated", _C.format("tr"), "tr", "CDLI ATF or an eBL text with signs read"),
    "untransliterated": ("untransliterated", _C.format("NOT tr"), "NOT tr",
                         "no CDLI ATF and no eBL text with signs read (texts minus transliterated)"),
    "signs": ("signs", "coalesce(sum(signs), 0)", "tr", "signs read: the newest CDLI snapshot's ATF parse, else the eBL text's"),
    "main": ("main photo", _C.format("photo_kind = 'main'"), "photo_kind = 'main'", "a CDLI main photo (checked or downloaded)"),
    "detail": ("detail", _C.format("photo_kind = 'detail'"), "photo_kind = 'detail'", "a CDLI detail photo and no main"),
    "lineart": ("line art", _C.format("photo_kind = 'lineart'"), "photo_kind = 'lineart'", "CDLI line art only"),
    "photo": ("photo (URL?)", _C.format("photo_kind = 'photo'"), "photo_kind = 'photo'",
              "a photo we hold whose URL was not recorded (main or detail: not known)"),
    "ebl": ("eBL photo", _C.format("ebl_only"), "ebl_only", "an eBL photo and no CDLI one of the usable kinds"),
    "none": ("no photo", _C.format("photo_kind = 'none'"), "photo_kind = 'none'", "main and detail checked absent"),
    "no_cdli": ("no CDLI record", _C.format(_NO_CDLI), _NO_CDLI,
                "an eBL fragment with no CDLI number: no CDLI photo to check (its eBL photo counts under eBL photo)"),
    "record": ("photo record, unconfirmed", _C.format(f"photo_state = '{RCOV.PHOTO_RECORD}'"),
               f"photo_state = '{RCOV.PHOTO_RECORD}'", RCOV.DEFINITIONS["record"]),
    "unknown": ("no record, unchecked", _C.format(f"photo_state = '{RCOV.PHOTO_UNCHECKED}'"),
                f"photo_state = '{RCOV.PHOTO_UNCHECKED}'", RCOV.DEFINITIONS["unknown"]),
    "unchecked": ("never checked", _C.format("unchecked"), "unchecked", RCOV.DEFINITIONS["unchecked"]
                  + " (the page shows its share of the row's texts)"),
    "usable_photo": ("usable photo", _C.format("usable_photo"), "usable_photo",
                     "a main / detail photo, line art, a held photo or an eBL photo"),
    "both": ("both", _C.format("tr AND usable_photo"), "tr AND usable_photo", "transliterated and a usable photo"),
    "photo_untranslit": ("photo, no transliteration", _C.format("usable_photo AND NOT tr"), "usable_photo AND NOT tr",
                         "a usable photo and no transliteration: the backlog a reader would serve"),
    "downloaded": ("downloaded", _C.format("downloaded"), "downloaded", "a photo of it is on disk here (local_photos)"),
    "trained": ("in training", _C.format("status = 'trained'"), "status = 'trained'",
                "in a face or line training set (pseudo-label sets too), not held out or excluded"),
    "held_out": ("held out", _C.format("status = 'held out'"), "status = 'held out'", "in a frozen evaluation set still held out"),
    "excluded": ("excluded", _C.format("status = 'excluded'"), "status = 'excluded'",
                 "a training exclusion (near-copy, twin, evaluation list) that is not held out"),
    "free": ("free", _C.format("status = 'free' AND tr AND usable_photo"), "status = 'free' AND tr AND usable_photo",
             "both, and not trained, held out or excluded"),
    "same_object_used": ("same object used", _C.format("so_used"), "so_used", RCOV.DEFINITIONS["same_object_used"]),
    "new_trainable": ("new trainable", _C.format("new_trainable"), "new_trainable", RCOV.DEFINITIONS["new_trainable"]),
    "new_photo_only": ("new photo only", _C.format("new_photo_only"), "new_photo_only",
                       RCOV.DEFINITIONS["new_photo_only"]),
}
# reg.py coverage's columns -> the measure counting the same (COVERAGE_KINDS and COVERAGE_NEW are named alike)
COVERAGE_MAP = {"texts": "texts", "transliterated": "transliterated", "usable_photo": "usable_photo", "both": "both",
                "trained": "trained", "held_out": "held_out", "excluded": "excluded", "free": "free"}
LIST_COLS = ("id", "id_kind", "designation", "museum_no", "period", "provenience", "collection", "genre", "language",
             "object_type", "translit", "signs", "photo_kind", "photo_state", "usable_photo", "downloaded", "status",
             "held_out", "exclusion", "same_object_used", "new_trainable", "local_photos", "ebl_ids")


def _norm_museum(col: str) -> str:
    """SQL: a museum number or eBL id compared loosely (upper case; dots, commas-free spacing; no leading zeros)."""
    return (f"regexp_replace(regexp_replace(upper(trim(coalesce({col}, ''))), '[\\s.]+', ' ', 'g'), "
            f"'(^|[^0-9])0+([0-9])', '\\1\\2', 'g')")


def norm_museum(s: str) -> str:
    """Python twin of _norm_museum (tested to agree)."""
    s = re.sub(r"[\s.]+", " ", (s or "").strip().upper())
    return re.sub(r"(^|[^0-9])0+([0-9])", r"\1\2", s)


# ---- the store: the registry tables each page needs (regstore: built in the background, IDEAS I-333) -----------------
def make_registry() -> RG.Registry:
    return MAKE() if MAKE else RG.Registry(root=ROOT, data=V.DATA, quiet=True)


def _cx(reg: RG.Registry) -> None:
    """cx: the corpus table reduced to what the pivot groups by (one row per text: the dimensions as display keys, the
    measures as flags), built once per generation after the corpus table."""
    dims = ", ".join(f"{sql} AS d_{k}" for k, (_l, sql, _w) in DIMS.items())
    reg.con.execute(f"""CREATE OR REPLACE TABLE cx AS SELECT id, {dims},
        translit IS NOT NULL AS tr,
        CASE WHEN coalesce(atf_signs, 0) > 0 THEN atf_signs ELSE coalesce(ebl_signs, 0) END AS signs,
        photo_kind, photo_kind NOT IN ({USABLE}) AND ebl_photo IS NOT NULL AS ebl_only,
        coalesce(usable_photo, false) AS usable_photo, coalesce(downloaded, false) AS downloaded, status,
        photo_state, photo_state IN ('{RCOV.PHOTO_RECORD}', '{RCOV.PHOTO_UNCHECKED}') AS unchecked,
        same_object_used IS NOT NULL AS so_used, coalesce(new_trainable, false) AS new_trainable,
        coalesce(new_photo_only, false) AS new_photo_only,
        {_norm_museum('museum_no')} AS m_norm,
        {_norm_museum("CASE WHEN id_kind = 'ebl' THEN id END")} AS e_norm
        FROM corpus""")


def Store() -> RS.Store:     # noqa: N802 (a factory: tests make a fresh one)
    return RS.Store(make_registry, extra={"cx": (("corpus",), _cx)})


STORE = Store()
_LIST: dict[str, RS.Store] = {}


def list_store() -> RS.Store:
    """The store of the Explorer's tablet list (registry.py: tablets, issues, labels). Those tables come from the
    benchmark files of this code's checkout (V.ROOT), as the frozen sets do; STORE reads CUNEIFORM_ROOT's runs, logs
    and jobs. One store when they are the same checkout, else a second one (a worktree's viewer pointed at the main
    checkout: main's benchmark files are not this code's, and its newer lists stopped the tablets table)."""
    if Path(V.ROOT).resolve() == ROOT:
        return STORE
    if "store" not in _LIST:
        _LIST["store"] = RS.Store(lambda: MAKE() if MAKE else RG.Registry(root=V.ROOT, data=V.DATA, quiet=True))
    return _LIST["store"]
# what each registry page needs (regstore.NEEDS lists the warm-up's groups)
CORPUS = ("cx",)
CARD = ("cx", "photo_evidence", "corpus_atf", "ebl_fragments", "copies", "sets", "faces", "line_sets", "scores",
        "unscored", "models", "lineage")
# the Results page needs the reads of record's scores only (record_scores, IDEAS I-368): another run that cannot be
# scored never stops it, and a record run that cannot be is said on its row
HEADLINES = ("runs", "record_scores", "records", "record_recipe")
TRAINING = ("epochs", "models", "lineage", "comparisons", "vocab")


# ---- the pivot -------------------------------------------------------------------------------------------------------------
def _qs(q: str | dict[str, Any]) -> dict[str, list[str]]:
    return parse_qs(q, keep_blank_values=False) if isinstance(q, str) else {k: v if isinstance(v, list) else [v]
                                                                            for k, v in q.items()}


def _dim(k: str) -> str:
    if k not in DIMS:
        raise ValueError(f"unknown dimension {k!r} (one of {', '.join(DIMS)})")
    return f"d_{k}"


def _measure(k: str) -> tuple[str, str, str | None, str]:
    if k not in MEASURES:
        raise ValueError(f"unknown measure {k!r} (one of {', '.join(MEASURES)})")
    return MEASURES[k]


def where(q: dict[str, list[str]]) -> tuple[str, list[str]]:
    """The WHERE clause of the filters f.<dim>, x.<dim> and has=<measure>."""
    parts: list[str] = []
    args: list[str] = []
    for k, vals in sorted(q.items()):
        if k.startswith(("f.", "x.")):
            col = _dim(k[2:])
            ph = ", ".join("?" * len(vals))
            parts.append(f"{col} {'NOT ' if k[0] == 'x' else ''}IN ({ph})")
            args += vals
    for m in q.get("has", []):
        cond = _measure(m)[2]
        if cond is not None:
            parts.append(f"({cond})")
    return (" WHERE " + " AND ".join(parts)) if parts else "", args


def _int(q, k, d, lo=1, hi=100000):
    v = q.get(k, [str(d)])[0]
    try:
        return max(lo, min(hi, int(v)))
    except ValueError:
        raise ValueError(f"{k}={v!r}: a number") from None


def _num(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else (int(v) if float(v).is_integer() else float(v))


def pivot(query: str | dict[str, Any], *, refresh: bool = False) -> dict[str, Any]:
    """The pivot of the query (rows=<dim>, cols=<dim> optional, measure=<m> (with cols), sort=texts|key|<measure>,
    limit, climit, stack=<dim> (stacked bars per row), the filters)."""
    q = _qs(query)
    if refresh:
        STORE.refresh()
    R = STORE.need(*CORPUS)
    key = tuple(sorted((k, tuple(v)) for k, v in q.items() if k != "refresh"))
    return {**STORE.cached(R, ("pivot", key), lambda: _pivot(R, q)), "store": STORE.info()}


def _fold(keys_by_total: list[str], limit: int) -> tuple[list[str], list[str]]:
    return keys_by_total[:limit], keys_by_total[limit:]


def _pivot(R, q: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    rows = q.get("rows", ["period"])[0]
    rcol = _dim(rows)
    cols = q.get("cols", [""])[0] or None
    measure = q.get("measure", ["texts"])[0]
    _measure(measure)
    sort = q.get("sort", ["texts"])[0]
    if sort not in ("texts", "key") and sort not in MEASURES:
        raise ValueError(f"sort={sort!r}: texts, key or a measure")
    limit, climit = _int(q, "limit", 30, hi=2000), _int(q, "climit", 10, hi=200)
    w, args = where(q)
    out: dict[str, Any] = {"rows_dim": rows, "cols_dim": cols, "measure": measure, "sort": sort, "limit": limit}
    if cols is None:
        aggs = ", ".join(f"{agg} AS \"{k}\"" for k, (_l, agg, _c, _w) in MEASURES.items())
        df = R.df(f"SELECT {rcol} AS k, {aggs} FROM cx{w} GROUP BY 1", args)
        tot = R.df(f"SELECT {aggs} FROM cx{w}", args)
        out.update(_pivot_rows(df, tot, sort, limit))
    else:
        ccol = _dim(cols)
        agg = MEASURES[measure][1]
        df = R.df(f"SELECT {rcol} AS r, {ccol} AS c, {agg} AS v, count(*) AS n FROM cx{w} GROUP BY 1, 2", args)
        out.update(_pivot_table(df, sort, limit, climit))
    stack = q.get("stack", [""])[0]
    if stack:
        scol = _dim(stack)
        sdf = R.df(f"SELECT {rcol} AS r, {scol} AS s, count(*) AS n FROM cx{w} GROUP BY 1, 2", args)
        out["stack"] = {"dim": stack, **_pivot_stack(sdf, {r["key"] for r in out["rows"]})}
    out["seconds"] = round(time.time() - t0, 3)
    return out


def _pivot_rows(df, tot, sort: str, limit: int) -> dict[str, Any]:
    """The pivot without columns: every measure of each row key (df), the folded rest and the total (tot)."""
    recs = {r["k"]: {m: _num(r[m]) for m in MEASURES} for r in df.to_dict("records")}
    order = sorted(recs, key=(lambda k: k.lower()) if sort == "key" else (lambda k: (-recs[k][sort], k)))
    shown, rest = _fold(order, limit)
    return {"rows": [{"key": k, "m": recs[k]} for k in shown],
            "other": ({"n_keys": len(rest), "m": {m: sum(recs[k][m] for k in rest) for m in MEASURES}}
                      if rest else None),
            "total": {m: _num(tot[m].iloc[0]) for m in MEASURES},
            "n_keys": len(order)}


def _pivot_table(df, sort: str, limit: int, climit: int) -> dict[str, Any]:
    """The pivot with columns: one measure per (row, column) cell with its texts (df: r, c, v, n), rows and columns
    folded past their limits into "(other)"."""
    rt, ct, rn, cells = {}, {}, {}, {}
    for r, c, raw_v, raw_n in df.itertuples(index=False):
        v, n = _num(raw_v) or 0, int(raw_n)
        rt[r] = rt.get(r, 0) + v
        rn[r] = rn.get(r, 0) + n
        ct[c] = ct.get(c, 0) + v
        cells[(r, c)] = (v, n)
    rkey = {"key": lambda k: k.lower(), "texts": lambda k: (-rn[k], k)}.get(sort, lambda k: (-rt[k], k))
    rorder = sorted(rt, key=rkey)
    corder = sorted(ct, key=lambda k: (-ct[k], k))
    rshown, rrest = _fold(rorder, limit)
    cshown, crest = _fold(corder, climit)

    def row(keys):
        cl = {}
        for c in cshown:
            v = sum(cells.get((r, c), (0, 0))[0] for r in keys)
            n = sum(cells.get((r, c), (0, 0))[1] for r in keys)
            if n:
                cl[c] = [v, n]
        if crest:
            v = sum(cells.get((r, c), (0, 0))[0] for r in keys for c in crest)
            n = sum(cells.get((r, c), (0, 0))[1] for r in keys for c in crest)
            if n:
                cl["(other)"] = [v, n]
        return {"cells": cl, "total": sum(rt[r] for r in keys), "texts": sum(rn[r] for r in keys)}
    out: dict[str, Any] = {"cols": cshown + (["(other)"] if crest else []), "other_cols": len(crest),
                           "rows": [{"key": r, **row([r])} for r in rshown],
                           "other": {"n_keys": len(rrest), **row(rrest)} if rrest else None,
                           "col_totals": {c: ct[c] for c in cshown}}
    if crest:
        out["col_totals"]["(other)"] = sum(ct[c] for c in crest)
    out["col_texts"] = {}
    for c in cshown:
        out["col_texts"][c] = sum(n for (r, cc), (_v, n) in cells.items() if cc == c)
    if crest:
        out["col_texts"]["(other)"] = sum(n for (r, cc), (_v, n) in cells.items() if cc in set(crest))
    out["grand"] = sum(rt.values())
    out["grand_texts"] = sum(rn.values())
    out["n_keys"] = len(rorder)
    return out


def _pivot_stack(sdf, shown_rows: set[str]) -> dict[str, Any]:
    """Each shown row's texts by the stack dimension's top 7 keys (sdf: r, s, n), the rest of the rows and keys as
    "(other)"."""
    stot: dict[str, Any] = {}
    for _r, s, n in sdf.itertuples(index=False):
        stot[s] = stot.get(s, 0) + int(n)
    skeys = sorted(stot, key=lambda k: (-stot[k], k))
    sshown = skeys[:7] + (["(other)"] if len(skeys) > 7 else [])
    sset = set(skeys[:7])
    seg: dict[str, Any] = {}
    for r, s, n in sdf.itertuples(index=False):
        rk = r if r in shown_rows else "(other)"
        sk = s if s in sset else "(other)"
        d = seg.setdefault(rk, {})
        d[sk] = d.get(sk, 0) + int(n)
    return {"keys": sshown, "rows": seg}


def values(query: str | dict[str, Any]) -> dict[str, Any]:
    """The keys of one dimension under the other filters, with their texts (top 500): the filter pickers."""
    q = _qs(query)
    dim = q.get("dim", [""])[0]
    col = _dim(dim)
    qq = {k: v for k, v in q.items() if k not in (f"f.{dim}", f"x.{dim}", "dim")}
    w, args = where(qq)
    key = tuple(sorted((k, tuple(v)) for k, v in q.items()))

    R = STORE.need(*CORPUS)

    def run():
        df = R.df(f"SELECT {col} AS k, count(*) AS n FROM cx{w} GROUP BY 1 ORDER BY n DESC, k LIMIT 500", args)
        return {"dim": dim, "values": [[k, int(n)] for k, n in df.itertuples(index=False)]}
    return STORE.cached(R, ("values", key), run)


def tablets(query: str | dict[str, Any], *, paginate: bool = True) -> dict[str, Any]:
    """The texts of a pivot cell (the filters, plus the cell's row and column keys as f.<dim>, and its measure as
    has=): the corpus table's columns LIST_COLS, by id, `per` a page."""
    q = _qs(query)
    w, args = where(q)
    page, per = _int(q, "page", 1), _int(q, "per", 100, hi=1000)
    R = STORE.need(*CORPUS)
    n = int(R.df(f"SELECT count(*) AS n FROM cx{w}", args)["n"].iloc[0])
    lim = f" LIMIT {per} OFFSET {(page - 1) * per}" if paginate else ""
    cols = ", ".join(f"c.{c}" if c != "signs" else "x.signs" for c in LIST_COLS)
    df = R.df(f"SELECT {cols} FROM (SELECT * FROM cx{w} ORDER BY id{lim}) x JOIN corpus c USING (id) ORDER BY id",
                  args)
    rows = [{k: (None if (isinstance(v, float) and pd.isna(v)) or v is pd.NA else (bool(v) if isinstance(v, bool) else v))
             for k, v in r.items()} for r in df.astype(object).to_dict("records")]
    return {"total": n, "page": page, "per": per, "rows": rows, "store": STORE.info()}


def tablets_csv(query: str | dict[str, Any]) -> str:
    import csv
    import io
    res = tablets(query, paginate=False)
    buf = io.StringIO()
    w = csv.DictWriter(buf, LIST_COLS)
    w.writeheader()
    for r in res["rows"]:
        w.writerow(r)
    return buf.getvalue()


def meta() -> dict[str, Any]:
    return {"dims": {k: {"label": lab, "what": what} for k, (lab, _s, what) in DIMS.items()},
            "measures": {k: {"label": lab, "what": what, "cond": cond is not None}
                         for k, (lab, _a, cond, what) in MEASURES.items()}}

