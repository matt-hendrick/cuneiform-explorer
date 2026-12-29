"""Download eBL photos of in-period transliterated fragments, for weakly supervised training faces (FINDINGS §64).

Selection, from the bulk export (scripts/data/ebl_retrieve_all.py): script period in PERIODS, hasPhoto, and an ATF
with >= MIN_LINES numbered lines. Excluded:
  - fragments whose CDLI number, or whose museum number, belongs to any frozen evaluation set (leakage), or whose
    eBL museum number is itself in one (the NB split, benchmark/nb_splits_v0.json, is keyed by it). Museum numbers
    were compared as whole strings (norm_museum) until 2026-11-26, which never met a zero-padded CDLI number or a join
    piece; since then also by evalsets.MUSEUM_KEY_RULE (v1 | v2: the fragment's id and its CDLI record's numbers
    against every excluded id's, every snapshot; FINDINGS §86 item 73). build_face_dataset applies the same rule
    again through evalsets.ebl_exclusions;
  - fragments whose CDLI number is already in one of our face training sets (no double counting).
Photos (British Museum and other holders; eBL serves them for research) are downscaled to a 2,400 px long side,
which does not change reading (§53), and get a provenance sidecar with the served bytes' SHA-256 and the transform
record (I-705: imaging.reencode); copies written before have neither and are not rewritten. One request at a time with a pause; resumable.
Writes, in the layout scripts/data/build_face_dataset.py reads: data/ext/ebl_photos/photos/<museum number>.jpg
(+ .prov.json), ids.txt (fragments with a photo) and texts.jsonl (their ATF converted to C-ATF by
atf.ebl_to_cdli); selection.jsonl keeps every selected fragment with its eBL ATF; fetch_failures.jsonl every selected
fragment whose photo was not fetched, with the reason (cuneiform.cdli.FetchLog; FINDINGS §86 item 63: before, a failed
download was only printed and an undecodable one dropped with no word; I-412: those past --max too); and
selection.left_out.jsonl (cuneiform.droplog, I-412) every in-period fragment with a photo that select leaves out, with
its first reason (before, the condition named none).
usage: ebl_photos.py [--periods "Old Babylonian,Middle Babylonian,Middle Assyrian"] [--pause 2] [--max N]
                     [--out data/ext/ebl_photos]   (another period set: another --out, e.g. data/ext/ebl_photos_nb)
                     [--first SPLIT.json]   download that split's ids first, then the rest in sha1 order (so a
                                            partial download is a random sample with its eval set complete)"""
from typing import Any
import argparse
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

from cuneiform.errors import MissingInputError
from cuneiform import atf as A, cdli, corpus as C, evalsets as E, imaging as I, provenance as Prov
from cuneiform.paths.data_root import data_dir
from cuneiform.droplog import DropLog, beside
from cuneiform.evalsets import training_exclusions

API = "https://www.ebl.lmu.de/api"
UA = "cuneiform-research-pipeline/0.1 (non-commercial academic research)"
OUT = Path("data/ext/ebl_photos")
MIN_LINES = 3
MAX_SIDE = 2400
QUALITY = 92
Image.MAX_IMAGE_PIXELS = None                    # only the header is read (long_side); BM photos exceed the default


def norm_museum(s: str) -> str:
    return "".join(ch for ch in (s or "").upper() if ch.isalnum())


def long_side(data: bytes) -> int:
    """The long side of the photo DATA from its header (0: not a header PIL reads: decoded in full), which picks the
    reduced decode (imaging.reencode: 1/2, 1/4 or 1/8 while the long side stays >= MAX_SIDE; BM photos are ~16k px,
    and a full decode costs over half a GB before the downscale)."""
    try:
        with Image.open(io.BytesIO(data)) as pim:
            return max(pim.size)
    except Exception:                                   # noqa: BLE001  (not a header PIL reads: decode in full)
        return 0


def reencode(data: bytes) -> tuple[bytes, dict[str, Any]] | None:
    """The copy kept of eBL's photo DATA (the bytes as served) and its sidecar's transform record (imaging.reencode,
    I-705): downscaled to a MAX_SIDE long side, JPEG quality QUALITY. None when it does not decode."""
    return I.reencode(data, long_side(data), MAX_SIDE, QUALITY)


def write_copy(dst: Path, made: tuple[bytes, dict[str, Any]], url: str, eid: str, note: str) -> None:
    """Write the copy MADE (reencode) to DST through a temporary file, with its provenance sidecar: the SHA-256 of the
    bytes served (source_sha256) and the transform record, so a page that loads the photo from eBL can place the
    copy's positions on it (photo_identity.transform_links)."""
    out, transform = made
    tmp = dst.with_suffix(".tmp.jpg")
    tmp.write_bytes(out)
    tmp.replace(dst)
    Prov.record(dst, source="eBL (Electronic Babylonian Library)", image_url=url,
                page_url=f"https://www.ebl.lmu.de/fragmentarium/{urllib.parse.quote(eid)}",
                sha256=transform["output_sha256"], source_sha256=transform["source_sha256"],
                **{Prov.TRANSFORM_KEY: transform}, note=note)


def get_photo(session: Any, eid: str, dst: Path, note: str) -> str | None:
    """GET eBL's photo of fragment EID through its API into DST: downscaled to a MAX_SIDE long side, JPEG quality
    QUALITY (reencode), written through a temporary file, with a provenance sidecar (NOTE after the downscale; the
    served bytes' SHA-256 and the transform record: write_copy). None, or
    why nothing was written ("error <name>", "http <code>", "not a decodable image": cuneiform.cdli.FetchLog reasons).
    The one copy of the step na_sets.py, na_train.py and new_pairs_fetch.py each held (IDEAS I-300)."""
    import requests
    url = f"{API}/fragments/{urllib.parse.quote(eid)}/photo"
    try:
        x = session.get(url, timeout=300, headers={"User-Agent": UA})
    except requests.RequestException as e:
        return f"error {type(e).__name__}"
    if x.status_code != 200:
        return f"http {x.status_code}"
    n = "" if x.headers.get("content-encoding") else x.headers.get("content-length") or ""
    if n.isdigit() and int(n) != len(x.content):  # cut short in transit: a part decodes without error (I-300)
        return f"truncated ({len(x.content)} of {n} bytes)"
    made = reencode(x.content)
    if made is None:
        return "not a decodable image"
    write_copy(dst, made, url, eid, f"downscaled to {MAX_SIDE} px long side; {note}")
    return None


def select(periods: set[str], left: DropLog, keep: frozenset[str] = frozenset()) -> list[dict[str, Any]]:
    """keep: frozen evaluation ids to select anyway (their photos are needed for evaluation); marked "eval". Each
    in-period fragment with a photo that is not selected goes to LEFT with its first reason (left_out_reason)."""
    held = training_exclusions()
    cat = C.catalogue()
    held_museum = {norm_museum(cat.get(p, {}).get("museum_no", "")) for p in held} - {""}
    mus = E.catalogue_museum_numbers()
    export = [x for f in sorted((data_dir() / "ext" / "ebl_api").glob("retrieve_all_*.json"))
              for x in json.loads(Path(f).read_text(encoding="utf-8"))["fragments"]]
    if not export:
        raise MissingInputError(reason="missing data/ext/ebl_api/retrieve_all_*.json (scripts/data/ebl_retrieve_all.py)",
                                path=str(data_dir() / "ext" / "ebl_api"))
    link = {x["_id"]: (x.get("externalNumbers") or {}).get("cdliNumber") or "" for x in export}
    held_keys = set().union(set(), *[E.id_museum_keys(p, link.get(p), mus) for p in held])   # an eBL id: its record too
    trained: set[str] = set()
    for idx in data_dir().glob("faces_*/index.jsonl"):
        with open(idx, encoding="utf-8") as fh:
            trained |= {json.loads(ln)["pid"] for ln in fh}
    rows = []
    for x in export:
        per = (x.get("script") or {}).get("period")
        if per not in periods or not x.get("hasPhoto"):
            continue
        nl = sum(1 for ln in (x.get("atf") or "").splitlines() if ln[:1].isdigit())
        cd = (x.get("externalNumbers") or {}).get("cdliNumber") or ""
        ev = x["_id"] in keep
        why = f"fewer than {MIN_LINES} numbered lines" if nl < MIN_LINES else None if ev else left_out_reason(
            x["_id"], cd, (held, held_museum, held_keys, mus, trained))
        if why not in (None, ""):
            left.add(x["_id"], why, period=per)
            continue
        rows.append({"id": x["_id"], "period": per, "cdli": cd, "lines": nl, "atf": x["atf"],
                     "genres": [g["category"] for g in x.get("genres") or []], "eval": ev})
    return rows


def left_out_reason(eid: str, cd: str, g: tuple[Any, ...]) -> str | None:
    """Why fragment EID (CDLI number CD) is not selected, first reason first, None when it is: G = (held ids, their
    museum numbers whole, their museum keys, the catalogue's museum numbers, trained ids). The tests of select's one
    condition before I-412, in its order."""
    held, held_museum, held_keys, mus, trained = g
    return ("its CDLI number is held out (training_exclusions)" if cd in held
            else "held out (training_exclusions)" if eid in held
            else "its museum number is a held-out tablet's" if norm_museum(eid) in held_museum
            else "same object as a held-out record (museum key)" if E.id_museum_keys(eid, cd, mus) & held_keys
            else "its CDLI number is in a face set" if cd in trained else None)


def write_selection(out: Path, periods: set[str], keep: frozenset[str]) -> list[dict[str, Any]]:
    """OUT/selection.jsonl (select's rows) and OUT/selection.left_out.jsonl (what it leaves out, with the reasons)."""
    left = DropLog()
    rows = select(periods, left, keep=keep)
    left.saved(beside(out / "selection.jsonl"))
    with open(out / "selection.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"selected {len(rows)} fragments", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", default="Old Babylonian,Middle Babylonian,Middle Assyrian")
    ap.add_argument("--pause", type=float, default=2.0); ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--out", default=str(OUT)); ap.add_argument("--first", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "photos").mkdir(parents=True, exist_ok=True)
    first = set()
    if a.first:
        from cuneiform.evalsets import split_pids
        first = split_pids(json.loads(Path(a.first).read_text(encoding="utf-8")))
    rows = write_selection(out, set(a.periods.split(",")), frozenset(first))
    order = sorted(rows, key=lambda r: (not r["eval"], hashlib.sha1(r["id"].encode()).hexdigest())) if first else rows
    done = 0
    log = cdli.FetchLog(out / "fetch_failures.jsonl")   # every selected photo not fetched, with its reason (§86 item 63)
    for r in order[a.max or len(order):]:           # past --max: recorded, not dropped (I-412)
        if not (out / "photos" / f"{r['id']}.jpg").exists():
            log.fail(r["id"], f"not attempted: beyond --max {a.max}")
    for r in order[: a.max or None]:
        dst = out / "photos" / f"{r['id']}.jpg"
        if dst.exists():
            continue
        url = f"{API}/fragments/{urllib.parse.quote(r['id'])}/photo"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=300) as resp:
                made = reencode(resp.read())
        except Exception as e:                          # noqa: BLE001  (one bad fragment must not stop the run)
            print(f"{r['id']}: {e}", flush=True); log.fail(r["id"], f"error {type(e).__name__}")
            time.sleep(a.pause * 5); continue
        if made is None:                                # not an image OpenCV decodes: recorded (rule 4, §86 item 63)
            log.fail(r["id"], "not a decodable image"); continue
        write_copy(dst, made, url, r["id"], f"downscaled to {MAX_SIDE} px long side")
        done += 1
        if done % 50 == 0:
            print(f"downloaded {done}", flush=True)
        time.sleep(a.pause)
    have = write_texts(out, rows)
    print(f"done: {done} new photos, {len(have)} in total", flush=True)
    print(log.save(), flush=True)


def write_texts(out: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OUT/ids.txt, texts.jsonl (the training fragments with a photo) and eval_texts.jsonl (the evaluation ones: never
    in ids.txt), eBL ATF through atf.ebl_to_cdli, each texts file with its converter sidecar (IDEAS I-270, I-298)."""
    have = [r for r in rows if (out / "photos" / f"{r['id']}.jpg").exists() and not r["eval"]]
    ev = [r for r in rows if r["eval"] and (out / "photos" / f"{r['id']}.jpg").exists()]
    src = f"eBL API fragments' ATF ({out.name}/selection.jsonl) through atf.ebl_to_cdli"
    A.write_texts(out / "eval_texts.jsonl", ({"pid": r["id"], "atf": A.ebl_to_cdli(r["atf"])} for r in ev),
                  source=src + " (evaluation fragments)", newline=None)
    (out / "ids.txt").write_text("\n".join(r["id"] for r in have) + "\n", encoding="utf-8")
    A.write_texts(out / "texts.jsonl", ({"pid": r["id"], "atf": A.ebl_to_cdli(r["atf"])} for r in have),
                  source=src, newline=None)
    return have
