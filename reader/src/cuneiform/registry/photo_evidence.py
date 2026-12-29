"""Photo evidence for the registry's corpus coverage view (IDEAS I-238): what we know about each text's photos, only
from sources that checked a URL or downloaded a photo, each source named (PHOTO_SOURCES). registry.py caches one part
per source (table photo_evidence) and derives each text's photo kind in the `corpus` view from them: a text no source
checked has kind "unknown", never a guess. A record in CDLI's 2026 asset list is not a photo (collect_train_mb3.py: 475
of 504 MB photo records answered 404); it is kept as kind asset_photo / asset_lineart, outcome "record", and never
makes a photo kind. Kept apart from corpusview.py so that a new source does not recompute the ATF parse."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pandas as pd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

# ---- photo evidence ------------------------------------------------------------------------------------------------------
# Every source of what we know about a text's photos, under the data root: (name, path, reader, kind, why). A listed
# source that is missing stops the build (rule 4); a new collection is added here. Readers:
#   assets    the 2026 snapshot's artifact_assets.csv: kind asset_photo / asset_lineart, outcome "record" (not a check)
#   head      a HEAD log, one JSON line per id ("pid"): status 200 with an image type -> ok, 404 -> absent, else error;
#             kind detail when its url ends in _d.jpg, else KIND; detail_status / detail_type (the MB census) -> detail
#   outcomes  collect_ur3_more.py's outcomes.jsonl: "main" ("ok" | "http 404" | other) and "detail" ("photo" | ...)
#   review    train_mb3's detail_review.json: decision "use" -> detail ok, "reject" -> detail rejected
#   twins     cdli_twin_photos.py's manifests: "P", "url", "outcome" ("ok" | "http 404" | other)
#   dir       a photo folder (<id>.jpg) whose collector fetched one URL kind only (KIND; `why` names the script); local
#   manifest  a photo folder whose manifest.jsonl names each photo's kind ("photo_kind" or "kind", by "P" or "pid")
#   prov      a photo folder of mixed sources (data/img): each photo's .prov.json image_url gives the kind (/dl/photo/<P>.jpg
#             main, <P>_d.jpg detail, /dl/lineart/ lineart, ebl.lmu.de ebl); none -> kind "photo" (URL not recorded);
#             <id>_lineart.jpg is a line art of <id>; <id>_thumb.jpg is skipped
# kind "photo": a photo we hold whose URL nobody recorded (main or detail: not known). Not listed: data/train_ur3_d,
# data/ext/cdli_twins_i204/by_id, data/ext/na_val_cdli/by_id and data/backlog_mb (hard links to photos listed here under their own folders).
PHOTO_SOURCES: tuple[tuple[str, str, str, str | None, str], ...] = (
    ("assets_2026", "bulk_2026/artifact_assets.csv", "assets", None, "CDLI 2026 asset records (cdli_snapshot.py)"),
    ("head_ebl_cdliphoto", "derived/ebl_cdliphoto_head.jsonl", "head", "main", "collect_ebl_cdliphoto.py head (I-245)"),
    ("head_nb_cdli_val", "derived/nb_cdli_val_head.jsonl", "head", "main", "nb-cdli-val photo HEADs (I-242)"),
    ("head_mb_census", "ext/mb_census_cdli_heads.jsonl", "head", "main", "mb_gold_census.py fetch-cdli (I-219)"),
    ("head_mb3", "train_mb3/head.jsonl", "head", "main", "collect_train_mb3.py HEADs"),
    ("head_selftrain_mb", "ext/selftrain_census/mb/cdli_heads.jsonl", "head", "main",
     "selftrain_census.py head-cdli: a sample of MB backlog texts of unknown photo kind (I-077)"),
    ("head_selftrain_nb", "ext/selftrain_census/nb/cdli_heads.jsonl", "head", "main",
     "selftrain_census.py head-cdli: a sample of NB backlog texts of unknown photo kind (I-077)"),
    ("head_photo_check", "ext/cdli_photo_check/heads.jsonl", "head", "main",
     "cdli_photo_check.py: main, else detail photo HEAD of the transliterated texts never checked (I-281), "
     "then of the untransliterated ones with a CDLI photo record (I-299)"),
    ("head_mb3_detail", "train_mb3/detail/head.jsonl", "head", "detail", "collect_train_mb3.py fetch_detail"),
    ("review_mb3_detail", "train_mb3/detail_review.json", "review", "detail", "train_mb3 detail photos judged by eye"),
    ("outcomes_ur3_more", "train_ur3_more/outcomes.jsonl", "outcomes", None, "collect_ur3_more.py HEAD/GET (I-210)"),
    ("twins_nb", "ext/cdli_twins_i204/manifest_nb.jsonl", "twins", None, "cdli_twin_photos.py (I-204)"),
    ("twins_kassite", "ext/cdli_twins_i204/manifest_kassite.jsonl", "twins", None, "cdli_twin_photos.py (I-204)"),
    ("twins_na", "ext/na_val_cdli/manifest_na.jsonl", "twins", None, "cdli_twin_photos.py na (I-328)"),
    ("img", "img", "prov", None, "evaluation and eBL photos: each .prov.json"),
    ("train_ur3", "train_ur3/photos", "dir", "main", "collect_ur3_photos.py GET /dl/photo/<P>.jpg"),
    ("train_ur3_more", "train_ur3_more/photos", "dir", "main", "collect_ur3_more.py GET /dl/photo/<P>.jpg"),
    ("train_ur3_detail", "train_ur3_detail/photos", "dir", "detail", "collect_ur3_detail.py GET /dl/photo/<P>_d.jpg"),
    ("train_ob", "train_ob/photos", "dir", "main", "collect_ob_photos.py GET /dl/photo/<P>.jpg"),
    ("train_ob_lineart", "train_ob_lineart/photos", "dir", "lineart", "collect_ob_lineart.py GET /dl/lineart/<P>_l.jpg"),
    ("train_mb", "train_mb/photos", "dir", "photo", "collector not in the repository: URL not recorded"),
    ("train_mb2", "train_mb2/photos", "dir", "photo", "collector not in the repository: URL not recorded"),
    ("train_mb3", "train_mb3/photos", "manifest", None, "collect_train_mb3.py (manifest photo_kind)"),
    ("train_mb4", "train_mb4/photos", "dir", "photo", "hard links to data/img or train_mb3 (mb_reshuffle.py)"),
    ("train_ob_cdliphoto", "train_ob_cdliphoto/photos", "dir", "main", "collect_ebl_cdliphoto.py fetch (main only)"),
    ("train_mb_cdliphoto", "train_mb_cdliphoto/photos", "dir", "main", "collect_ebl_cdliphoto.py fetch (main only)"),
    ("train_nb_cdliphoto", "train_nb_cdliphoto/photos", "dir", "main", "collect_ebl_cdliphoto.py fetch (main only)"),
    ("backlog_ob", "backlog_ob/photos", "dir", "main", "backlog_photos.py GET /dl/photo/<P>.jpg"),
    ("backlog_eob", "backlog_eob/photos", "dir", "main", "backlog_photos.py GET /dl/photo/<P>.jpg"),
    ("backlog_noperiod", "backlog_noperiod/photos", "dir", "main", "backlog_photos.py GET /dl/photo/<P>.jpg"),
    ("target_mb", "target_mb/photos", "dir", "main", "collect_target_mb.py GET /dl/photo/<P>.jpg"),
    ("target_ur3", "target_ur3/photos", "dir", "main", "collect_target_ur3.py GET /dl/photo/<P>.jpg"),
    ("target_mb2", "target_mb2/photos", "manifest", None, "selftrain_census.py fetch-photos (main, else detail; I-077)"),
    ("nb_cdli_val", "ext/nb_cdli_val/photos", "dir", "main", "nb-cdli-val photos, /dl/photo/<P>.jpg (I-242)"),
    ("ur3_detail_sample", "ext/ur3_detail_sample/photos", "manifest", None, "Ur III detail sample (manifest kind)"),
    ("cdli_twins", "ext/cdli_twins_i204/photos", "dir", "main", "cdli_twin_photos.py GET /dl/photo/<P>.jpg"),
    ("cdli_twins_na", "ext/na_val_cdli/photos", "dir", "main", "cdli_twin_photos.py na GET /dl/photo/<P>.jpg (I-328)"),
    ("ebl_photos", "ext/ebl_photos/photos", "dir", "ebl", "ebl_photos.py: eBL's photo of the fragment"),
    ("ebl_photos_nb", "ext/ebl_photos_nb/photos", "dir", "ebl", "ebl_photos.py: eBL's photo of the fragment"),
)
EVIDENCE_COLS = ["id", "kind", "outcome", "local", "source", "note"]


def head_outcome(status: object, typ: object) -> str:
    if status == 200:
        return "ok" if str(typ or "").startswith("image") else "error"
    return "absent" if status == 404 else "error"


def _jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                yield json.loads(ln)


def url_kind(url: str) -> str:
    """The kind of photo a URL serves: main (/dl/photo/<P>.jpg), detail (<P>_d.jpg), lineart (/dl/lineart/), ebl (eBL's
    API); another URL stops the caller (a source this list does not know)."""
    u = str(url or "")
    if "ebl.lmu.de" in u:
        return "ebl"
    if "/dl/lineart/" in u:
        return "lineart"
    if re.search(r"/dl/photo/P\d{6}_d\.jpg$", u):
        return "detail"
    if re.search(r"/dl/photo/P\d{6}\.jpg$", u):
        return "main"
    raise ValueError(f"photo URL of an unknown kind: {u!r}")


def photo_rows(name: str, path: str, reader: str, kind: str | None) -> tuple[dict, list]:
    """photo_evidence rows of one PHOTO_SOURCES entry (PATH absolute) and the files read beyond PATH (a prov reader's
    .prov.json files)."""
    p = Path(path)
    rows, read = [], []
    add = lambda i, k, o, local, note=None: rows.append((i, k, o, local, name, note))  # noqa: E731
    if reader == "assets":
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["asset_type"] in ("photo", "lineart"):
                    add(r["P"], f"asset_{r['asset_type']}", "record", False)
    elif reader == "head":
        for r in _jsonl(p):
            k = "detail" if str(r.get("url", "")).endswith("_d.jpg") else kind
            if "status" in r:
                add(r["pid"], k, head_outcome(r["status"], r.get("type")), False, str(r["status"]))
            if "detail_status" in r:
                add(r["pid"], "detail", head_outcome(r["detail_status"], r.get("detail_type")), False,
                    str(r["detail_status"]))
    elif reader == "outcomes":
        for r in _jsonl(p):
            for k, field, okv in (("main", "main", "ok"), ("detail", "detail", "photo")):
                v = r.get(field)
                if v is not None:
                    add(r["pid"], k, "ok" if v == okv else "absent" if v == "http 404" else "error", False, v)
    elif reader == "review":
        for i, d in json.loads(p.read_text(encoding="utf-8"))["tablets"].items():
            dec = d.get("decision")
            if dec not in ("use", "reject"):
                raise ValueError(f"{p}: {i} has decision {dec!r}, not use / reject")
            add(i, kind, "ok" if dec == "use" else "rejected", False, d.get("why"))
    elif reader == "twins":
        for r in _jsonl(p):
            o = r.get("outcome")
            if not r.get("url"):
                if o != "no CDLI record":
                    raise ValueError(f"{p}: {r.get('id')} has no url and outcome {o!r}")
                continue                                  # no CDLI record: nothing was checked
            add(r["P"], url_kind(r["url"]), "ok" if o == "ok" else "absent" if o == "http 404" else "error", False, o)
    elif reader in ("dir", "manifest", "prov"):
        photos = sorted(f for f in p.glob("*.jpg") if not f.stem.endswith("_thumb"))
        man = {}
        if reader == "manifest":
            for r in _jsonl(p.parent / "manifest.jsonl"):
                man[r.get("P") or r.get("pid")] = r.get("photo_kind") or r.get("kind")
            read.append(p.parent / "manifest.jsonl")
        for f in photos:
            i = f.stem
            if reader == "dir":
                add(i, kind, "ok", True)
            elif reader == "manifest":
                if man.get(i) not in ("main", "detail"):
                    raise ValueError(f"{f}: its manifest names no photo kind ({man.get(i)!r})")
                add(i, man[i], "ok", True)
            elif i.endswith("_lineart"):
                add(i[: -len("_lineart")], "lineart", "ok", True)
            else:
                pv = f.with_name(f.name + ".prov.json")
                read.append(pv)
                if pv.exists():
                    add(i, url_kind(json.loads(pv.read_text(encoding="utf-8")).get("image_url")), "ok", True)
                else:
                    add(i, "photo", "ok", True, "no .prov.json: URL not recorded")
    else:
        raise ValueError(f"PHOTO_SOURCES {name}: unknown reader {reader!r}")
    return {"photo_evidence": pd.DataFrame(rows, columns=EVIDENCE_COLS)}, read
