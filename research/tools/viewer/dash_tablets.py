"""The tablet lookup of the dashboards (split from dash.py, I-417): #tablet?id= by P-number, museum number, eBL id
or designation, its card (everything the registry knows about the text), photos, crops and the ATF; dash.STORE
and dash.ROOT are read at call time (tests override them there)."""
from __future__ import annotations

from typing import Any, TypedDict
import bisect
import json
import re
from array import array
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from cuneiform import provenance as PROV
import viewer_core as V


import dash as D


# ---- tablet lookup -----------------------------------------------------------------------------------------------------
def lookup(text: str) -> dict[str, Any]:
    """Ids matching `text`: a P-number, an eBL id or museum number (loosely), else a designation substring."""
    s = (text or "").strip()
    if not s:
        raise ValueError("lookup: give a P-number, museum number, eBL id or designation")
    R = D.STORE.need(*D.CORPUS)
    hits: list[tuple[str, str]] = []
    m = re.fullmatch(r"[Pp]?(\d{1,6})", s)
    if m:
        p = f"P{int(m.group(1)):06d}"
        hits += [(r, "P-number") for r in R.df("SELECT id FROM corpus WHERE id = ? OR ebl_cdli = ?", [p, p])["id"]]
    n = D.norm_museum(s)
    if not hits:
        hits += [(r, "eBL id") for r in R.df("SELECT id FROM corpus WHERE id = ?", [s])["id"]]
        hits += [(r, "museum number") for r in R.df(
            "SELECT id FROM cx WHERE m_norm = ? OR e_norm = ? ORDER BY id LIMIT 50", [n, n])["id"]]
        hits += [(r, "eBL id of the text") for r in R.df(
            "SELECT id FROM corpus WHERE list_contains(string_split(coalesce(ebl_ids, ''), '; '), ?) ORDER BY id",
            [s])["id"]]
    if not hits:
        hits += [(r, "designation") for r in R.df(
            "SELECT id FROM corpus WHERE designation ILIKE ? ORDER BY id LIMIT 50", [f"%{s}%"])["id"]]
    seen, out = set(), []
    for i, how in hits:
        if i not in seen:
            seen.add(i)
            out.append((i, how))
    if not out:
        return {"q": s, "matches": []}
    ids = [i for i, _ in out]
    d = R.df("SELECT id, designation, museum_no, period, provenience FROM corpus WHERE id IN (SELECT unnest(?))",
                 [ids]).set_index("id")
    return {"q": s, "matches": [{"id": i, "how": how, **{k: (None if pd.isna(v) else v) for k, v in d.loc[i].items()}}
                                for i, how in out if i in d.index]}


def clean(v):
    if isinstance(v, float) and pd.isna(v):
        return None
    if v is pd.NA or v is pd.NaT:
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: clean(v) for k, v in r.items()} for r in df.astype(object).to_dict("records")]


class SourceInfo(TypedDict):
    path: str
    reader: str
    kind: str | None
    why: str


def _source_info() -> dict[str, SourceInfo]:
    from cuneiform.registry import photo_evidence as PE
    return {name: SourceInfo(path=path, reader=reader, kind=kind, why=why)
            for name, path, reader, kind, why in PE.PHOTO_SOURCES}


URL_RULE = {"main": "https://cdli.earth/dl/photo/{id}.jpg", "detail": "https://cdli.earth/dl/photo/{id}_d.jpg",
            "lineart": "https://cdli.earth/dl/lineart/{id}_l.jpg", "ebl": "https://www.ebl.lmu.de/api/fragments/{id}/photo"}


def local_photo(source: str, kind: str, i: str) -> Path | None:
    """The file of a local photo-evidence row: <data>/<source path>/<id>.jpg (data/img's line art <id>_lineart.jpg)."""
    info = _source_info().get(source)
    if not info or info["reader"] not in ("dir", "manifest", "prov"):
        return None
    name = f"{i}_lineart.jpg" if info["reader"] == "prov" and kind == "lineart" else f"{i}.jpg"
    return V.DATA / info["path"] / name


def _rel(p: Path) -> str:
    """A path as the registry writes it: data/... under the data root, else as is."""
    try:
        return "data/" + p.resolve().relative_to(V.DATA).as_posix()
    except ValueError:
        return str(p)


def _index_rows(idx: Path, ids: set[str]) -> list[dict[str, Any]]:
    """Rows of an index.jsonl for these ids (a substring test before parsing: the files are large)."""
    out = []
    if not idx.is_file():
        return out
    keys = [f'"{i}"' for i in ids]
    with open(idx, encoding="utf-8") as f:
        for ln in f:
            if any(k in ln for k in keys):
                r = json.loads(ln)
                if r.get("pid") in ids:
                    out.append(r)
    return out


class AtfIndex:
    """Byte offsets of each text in a CDLI snapshot's ATF file (built on first use, ~1 s per file; a few MB)."""

    def __init__(self, path: Path):
        self.path, self.key, self.pids, self.offs = path, None, array("i"), array("q")

    def _build(self):
        st = self.path.stat()
        key = (st.st_size, st.st_mtime)
        if key == self.key:
            return
        pairs = []
        with open(self.path, "rb") as f:
            off = 0
            for ln in f:
                if ln.startswith(b"&P"):
                    m = re.match(rb"&P(\d+)", ln)
                    if m:
                        pairs.append((int(m.group(1)), off))
                off += len(ln)
        pairs.append((10**9, st.st_size))
        order = sorted(range(len(pairs) - 1), key=lambda k: pairs[k][0])
        self.pids = array("i", [pairs[k][0] for k in order])
        ends = {k: pairs[k + 1][1] for k in range(len(pairs) - 1)}
        self.offs = array("q", [x for k in order for x in (pairs[k][1], ends[k])])
        self.key = key

    def text(self, pid: str) -> str | None:
        if not self.path.is_file():
            return None
        self._build()
        n = int(pid[1:])
        k = bisect.bisect_left(self.pids, n)
        if k >= len(self.pids) or self.pids[k] != n:
            return None
        a, b = self.offs[2 * k], self.offs[2 * k + 1]
        with open(self.path, "rb") as f:
            f.seek(a)
            return f.read(min(b - a, 400_000)).decode("utf-8", errors="replace")


_ATF: dict[str, AtfIndex] = {}


def atf_text(snapshot: str, pid: str) -> str | None:
    from cuneiform import corpus as C
    d = C.SNAPSHOTS.get(snapshot)
    if d is None:
        return None
    p = V.DATA / d.name / C.ATF_FILE
    if snapshot not in _ATF or _ATF[snapshot].path != p:
        _ATF[snapshot] = AtfIndex(p)
    return _ATF[snapshot].text(pid)


def ebl_text(source: str | None, ebl_id: str) -> str | None:
    """The ATF of an eBL fragment from its export page (or delta file), as ebl_fragments recorded its source."""
    if source is None:
        return None
    p = Path(source)
    p = V.DATA / p.relative_to("data") if p.parts[:1] == ("data",) else (D.ROOT / p if not p.is_absolute() else p)
    if not p.is_file():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    frs = j.get("fragments") if isinstance(j, dict) and "fragments" in j else [j]
    for fr in frs or []:
        if isinstance(fr, dict) and fr.get("_id") == ebl_id:
            atf = fr.get("atf")
            assert atf is None or isinstance(atf, str), f"{p}: fragment {ebl_id}'s atf is not text"
            return atf
    return None


def tablet_card(i: str) -> dict[str, Any]:
    """Everything the registry holds about one text (a corpus id) and the ids linked to it. 404 only for a text not in
    the corpus table: a file missing while the card is made is an error that names it (it read "not found" before)."""
    R = D.STORE.need(*D.CARD)
    row = R.df("SELECT * FROM corpus WHERE id = ?", [i])
    if row.empty:
        raise FileNotFoundError(i)
    try:
        return _card(R, i, row)
    except FileNotFoundError as e:
        raise RuntimeError(f"the card of {i} needs a file that is missing: {e}") from e


def _card(reg, i: str, row) -> dict[str, Any]:
    r = records(row)[0]
    linked = sorted({i, *(x for x in (r.get("ebl_ids") or "").split("; ") if x), *([r["ebl_cdli"]] if r.get("ebl_cdli") else [])})
    photos = _card_photos(reg, linked)
    atf = records(reg.df("SELECT * FROM corpus_atf WHERE pid IN (SELECT unnest(?)) ORDER BY snapshot", [linked]))
    ebl = records(reg.df("SELECT * FROM ebl_fragments WHERE ebl_id IN (SELECT unnest(?)) ORDER BY ebl_id", [linked]))
    copies = records(reg.df("SELECT * FROM copies WHERE eval_id IN (SELECT unnest(?)) OR copy_id IN (SELECT unnest(?)) "
                             "ORDER BY list, eval_id, copy_id", [linked, linked]))
    sets = records(reg.df("SELECT * FROM sets WHERE pid IN (SELECT unnest(?)) ORDER BY role, set_code", [linked]))
    faces = records(reg.df("SELECT * FROM faces WHERE pid IN (SELECT unnest(?)) ORDER BY face_set, face, col, band",
                            [linked]))
    lsets = records(reg.df("SELECT * FROM line_sets WHERE pid IN (SELECT unnest(?)) ORDER BY line_set", [linked]))
    scores = records(reg.df("SELECT * FROM scores WHERE pid IN (SELECT unnest(?)) ORDER BY kind, run", [linked]))
    # the runs not in scores (their per-tablet scores could not be read): whether they read this tablet is unknown
    unscored = records(reg.df("SELECT * FROM unscored ORDER BY kind, run"))
    texts = _card_texts(atf, ebl, linked)
    ids = set(linked)
    crops = _card_crops(faces, lsets, ids)
    models = _card_models(reg, faces, lsets, ids)
    reads = []
    for s in scores:
        p = s["matched_pred"] / s["pred_signs"] if s["pred_signs"] else 0.0
        rc = s["matched_visible"] / s["gold_visible"] if s["gold_visible"] else 0.0
        reads.append({**s, "p": p, "r": rc, "f1": 2 * p * rc / (p + rc) if p + rc else 0.0,
                      "explore": V.PS.has(V.run_dir(s["run"]), s["pid"])})
    return {"id": i, "row": r, "linked": linked, "photos": photos, "texts": texts, "copies": copies, "sets": sets,
            "faces": faces, "line_sets": lsets, "crops": crops, "models": models, "reads": reads,
            "unscored": unscored, "store": D.STORE.info()}


def _card_photos(reg, linked: list[str]) -> list[dict[str, Any]]:
    """The photo evidence of the linked ids: each with its URL (recorded, else the source's URL rule), local file and
    credit."""
    src = _source_info()
    ev = reg.df("SELECT * FROM photo_evidence WHERE id IN (SELECT unnest(?)) ORDER BY kind, source", [linked])
    photos = []
    for e in records(ev):
        info = src.get(e["source"], {})
        lp = local_photo(e["source"], e["kind"], e["id"]) if e["local"] else None
        prov = None
        url, url_how = None, None
        if e["source"] == "img" and lp is not None:
            pj = lp.with_name(lp.name + ".prov.json")
            if pj.is_file():
                prov = json.loads(pj.read_text(encoding="utf-8"))
                url, url_how = prov.get("image_url"), "recorded (.prov.json)"
        if url is None and e["kind"] in URL_RULE and e["outcome"] == "ok":
            url, url_how = URL_RULE[e["kind"]].format(id=e["id"]), "the source's URL rule (photoevidence.PHOTO_SOURCES)"
        photos.append({**e, "why": info.get("why"), "url": url, "url_how": url_how,
                       "path": _rel(lp) if lp else None, "exists": bool(lp and lp.is_file()),
                       "kb": round(lp.stat().st_size / 1024) if lp and lp.is_file() else None,
                       "credit": PROV.credit_line(prov) if prov is not None else None})   # I-694: never an inferred holder
    return photos


def _card_texts(atf: list[dict[str, Any]], ebl: list[dict[str, Any]], linked: list[str]) -> list[dict[str, Any]]:
    """The transliterations of the linked ids: CDLI's (each snapshot), eBL's, then the gold ATF of data/gold."""
    texts = [{"source": f"CDLI {a['snapshot']}", "id": a["pid"], "lines": a["lines"], "signs": a["signs"],
              "visible": a["visible"], "lang": a["atf_lang"], "error": a["error"],
              "atf": atf_text(a["snapshot"], a["pid"])} for a in atf]
    texts.extend({"source": "eBL", "id": e["ebl_id"], "lines": e["lines"], "signs": e["signs"], "visible": e["visible"],
                  "lang": e["atf_lang"], "error": e["error"], "atf": ebl_text(e["source"], e["ebl_id"]),
                  "genre": e["genre"], "period": e["script_period"], "from": e["source"]} for e in ebl)
    gold = [x for x in linked if (V.DATA / "gold" / f"{x}.atf").is_file()]
    texts.extend({"source": "gold (data/gold)", "id": g, "atf": (V.DATA / "gold" / f"{g}.atf").read_text(
        encoding="utf-8", errors="replace")} for g in gold)
    return texts


def _card_crops(faces: list[dict[str, Any]], lsets: list[dict[str, Any]], ids: set[str]) -> list[dict[str, Any]]:
    """Face and line crops: the set's own files where they are kept (data/<set>/faces/, data/<set>/strips/)."""
    crops = []
    for fs in sorted({f["face_set"] for f in faces}):
        for x in _index_rows(V.DATA / fs / "index.jsonl", ids):
            f = V.DATA / fs / "faces" / x.get("file", "")
            crops.append({"set": fs, "kind": "face", "face": x.get("face"), "file": x.get("file"),
                          "n_lines": x.get("n_lines"), "exists": f.is_file()})
    for ls in sorted({x["line_set"] for x in lsets}):
        for x in _index_rows(V.DATA / ls / "index.jsonl", ids)[:40]:
            f = V.DATA / ls / "strips" / x.get("file", "")
            crops.append({"set": ls, "kind": "line", "face": x.get("face"), "file": x.get("file"),
                          "signs": " ".join(x.get("signs") or []), "exists": f.is_file()})
    return crops


def _card_models(reg, faces: list[dict[str, Any]], lsets: list[dict[str, Any]], ids: set[str]) -> list[dict[str, Any]]:
    """Models: those whose data dirs hold one of its face or line sets, each judged as evalsets.lineage_exposure does
    (its held-out split and EXCLUDE_PIDS are not trained on), and every model descending from one trained on it."""
    mods = records(reg.df("SELECT model, data_dirs FROM models"))
    lin = records(reg.df("SELECT model, ancestor, depth FROM lineage"))
    fsets = {f"data/{f['face_set']}" for f in faces} | {f"data/{x['line_set']}" for x in lsets}
    models, trained = [], set()
    for m in mods:
        via = sorted(set(json.loads(m["data_dirs"] or "[]")) & fsets)
        if via:
            how = model_exposure(m["model"], ids)
            models.append({"model": m["model"], "via": via, "how": how})
            if how.startswith("trained on"):
                trained.add(m["model"])
    desc = sorted({x["model"] for x in lin if x["ancestor"] in trained} - {m["model"] for m in models})
    models += [{"model": k, "via": sorted(x["ancestor"] for x in lin if x["model"] == k and x["ancestor"] in trained),
                "how": "descends from"} for k in desc]
    return models


def model_exposure(model: str, ids: set[str]) -> str:
    """How a model whose data dirs hold one of `ids` used it, by evalsets.lineage_exposure's rule: its meta.json
    val_pids / sel_pids (held out of training; the kept checkpoint was chosen on them unless KEEP=last) and its
    EXCLUDE_PIDS file are not trained on; a model without meta.json trained on every tablet of its dirs."""
    from cuneiform import evalsets as E
    held, chose = E._held_out(model)
    if ids & held:
        return "held out of training (its val split" + ("; the kept checkpoint was chosen on it)" if ids & chose else ")")
    ex = E.model_lineage(V.DATA / "models" / model).get("exclude_pids")
    if ex:
        f = E._resolve(ex["file"] if isinstance(ex, dict) else ex)
        if not f.is_file():
            return "unknown (its EXCLUDE_PIDS file is missing)"
        if ids & set(f.read_text(encoding="utf-8").split()):
            return "left out (EXCLUDE_PIDS)"
    meta = V.DATA / "models" / model / "meta.json"
    return "trained on" if meta.is_file() else "trained on (no meta.json: every tablet of its dirs counts)"


def crop_file(set_name: str, file: str) -> Path:
    """data/<set>/faces/<file> or data/<set>/strips/<file> of a face or line set (names checked)."""
    set_name, file = V.safe(set_name), V.safe(file)
    if not set_name.startswith(("faces_", "lines_")):
        raise ValueError("a face or line set")
    p = V.DATA / set_name / ("faces" if set_name.startswith("faces_") else "strips") / file
    if not p.is_file():
        raise FileNotFoundError(file)
    return p


def photo_file(source: str, kind: str, i: str) -> Path:
    p = local_photo(V.safe(source), V.safe(kind), V.safe(i))
    if p is None or not p.is_file():
        raise FileNotFoundError(i)
    return p


_THUMBS: OrderedDict[tuple[str, float, int], bytes] = OrderedDict()


def thumb(p: Path, side: int = 360) -> bytes:
    """A JPEG of the image at most `side` px on its long side (small LRU)."""
    k = (str(p), p.stat().st_mtime, side)
    if k in _THUMBS:
        return _THUMBS[k]
    import cv2
    import numpy as np
    im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"not an image: {p.name}")
    h, w = im.shape[:2]
    sc = min(1.0, side / max(h, w))
    if sc < 1:
        im = cv2.resize(im, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    body = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    _THUMBS[k] = body
    while len(_THUMBS) > 64:
        _THUMBS.popitem(last=False)
    return body
