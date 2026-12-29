"""Near-duplicate photos by difference hash (IDEAS I-460, the lead's rule-7 reviews 2026-12-05): a sealed tablet's
photos and face crops may not be near-duplicates of any photo or crop a model trains on (a rescan, a recompression, a
resize or a second record of the same photo would let a model see the test).

  dhash        the 64-bit difference hash of an image (grey, 9x8, each pixel against its right neighbour)
  duplicates   every (test, train) pair within DHASH_MAX bits, found through BANDS exact-match bands (pigeonhole: two
               hashes within DHASH_MAX bits agree on at least one of DHASH_MAX + 1 bands), pairs of one tablet aside
  dir_hashes   a data dir's crops hashed once and cached (CACHE_ROOT/<dir>.dhash_v0.json, keyed by the index's
               SHA-1): the build-time guard (cuneiform.sealedguard.check_photos) and the freeze read the cache
  store_hashes the source photos of the photo stores (PHOTO_DIRS: data/img and the backlogs), cached the same way
  allowed      the reviewed allowlist (benchmark/records/sealed_photo_allow_v0.json): a pair a person looked at and judged
               two different objects (a blank face, a ruler-only frame); every other hit stops"""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from cuneiform.errors import MissingInputError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

DHASH_MAX = 3
BANDS = DHASH_MAX + 1
CACHE = "dhash_v0.json"
ALLOW = "sealed_photo_allow_v0.json"
# A crop file name holding one of these was never written on the Windows data drive (faces_ebl_cols has 6, eBL column
# labels like "1'?"): dir_hashes skips such a crop, printed, since no trainer can have read it; any other absent crop stops.
WINDOWS_FORBIDDEN = frozenset('<>:"|?*')
PHOTO_DIRS = ("img", "backlog_selftrain/photos", "backlog_ob/photos", "backlog_mb/photos", "backlog_noperiod/photos")


def dhash(path: Path) -> int:
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise MissingInputError(subject=str(path), reason="not an image", path=str(path))
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def duplicates(test: dict[str, int], train: dict[str, int]) -> list[tuple[str, str, int]]:
    """(test key, train key, distance) of every pair within DHASH_MAX bits; a key is "<tablet>/<where>/<file>", and a
    pair of one tablet is no hit (its own crops leave training by id)."""
    width = 64 // BANDS
    band = lambda h, i: (i, (h >> (i * width)) & ((1 << width) - 1))  # noqa: E731
    idx: dict[tuple[int, int], set[str]] = defaultdict(set)
    for k, h in train.items():
        for i in range(BANDS):
            idx[band(h, i)].add(k)
    out = set()
    for k, h in test.items():
        for q in {q for i in range(BANDS) for q in idx.get(band(h, i), ())}:
            d = (h ^ train[q]).bit_count()
            if d <= DHASH_MAX and q.split("/")[0] != k.split("/")[0]:
                out.add((k, q, d))
    return sorted(out)


def _cached(cache: Path, key: str, build: Callable[[], dict[str, int]]) -> dict[str, int]:
    """The hashes cached in CACHE under KEY, else BUILD's (written back). On Windows a file another process is replacing
    cannot be opened, and one another process holds open cannot be replaced: either is a cache miss or a skipped write,
    never an error, since the hashes are the same either way."""
    try:
        got: dict[str, Any] = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    except PermissionError:
        got = {}
    if got.get("key") != key:
        got = {"key": key, "hashes": build()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.name}.tmp{os.getpid()}")      # atomic: parallel readers never see half a file
        tmp.write_text(json.dumps(got) + "\n", encoding="utf-8", newline="\n")
        try:
            tmp.replace(cache)
        except PermissionError:
            tmp.unlink(missing_ok=True)
    return {str(k): int(v) for k, v in got["hashes"].items()}


def dir_hashes(d: Path, cache_root: Path) -> dict[str, int]:
    """{"<pid>/<dir>/<file>": dhash} of a face dir's crops, cached in CACHE_ROOT/<dir>.CACHE under the index's SHA-1 (a
    changed index is hashed again). A dir whose crops were deleted (SOURCE.txt) cannot be checked: it stops (rule 4)
    unless its cache was written before."""
    idx = d / "index.jsonl"

    def build() -> dict[str, int]:
        rows = [json.loads(ln) for ln in idx.open(encoding="utf-8") if ln.strip()]
        absent = [r for r in rows if not (d / "faces" / r["file"]).is_file()]
        unstorable = [r["file"] for r in absent if set(r["file"]) & WINDOWS_FORBIDDEN]
        if unstorable:      # never written (faces_ebl_cols' "N.3263_o1'?.png"): no trainer here read them
            print(f"{d.name}: {len(unstorable)} crops named with a character Windows cannot store (e.g. "
                  f"{unstorable[:2]}) were never written and are not hashed", flush=True)
            rows = [r for r in rows if r["file"] not in set(unstorable)]
        missing = [r["file"] for r in absent if r["file"] not in set(unstorable)]
        if missing:
            raise MissingInputError(subject=str(d), reason=f"{len(missing)} crops are gone (e.g. {missing[:2]}): its "
                                    "photos cannot be checked", path=str(d), ids=tuple(missing))
        return {f"{r['pid']}/{d.name}/{r['file']}": dhash(d / "faces" / r["file"]) for r in rows}
    return _cached(cache_root / f"{d.name}.{CACHE}", hashlib.sha1(idx.read_bytes()).hexdigest(), build)


def store_hashes(data: Path, cache_root: Path) -> dict[str, int]:
    """{"<id>/<store>/<file>": dhash} of every source photo in PHOTO_DIRS ("<id>.jpg" or "<id>_<k>.jpg"), each store
    cached in CACHE_ROOT under its listing (names and sizes)."""
    out: dict[str, int] = {}
    for store in PHOTO_DIRS:
        root = data / store
        if not root.is_dir():
            continue
        files = sorted((f.name, f.stat().st_size) for f in root.iterdir() if f.suffix.lower() == ".jpg")
        key = hashlib.sha1(json.dumps(files).encode()).hexdigest()
        out |= _cached(cache_root / f"{store.replace('/', '_')}.{CACHE}", key, lambda r=root, fs=files, st=store: {
            f"{n[:-4].split('_')[0]}/{st}/{n}": dhash(r / n) for n, _sz in fs})
    return out


def allowed(pairs: list[tuple[str, str, int]], allow: list[dict[str, Any]]) -> list[tuple[str, str, int]]:
    """PAIRS less those on the reviewed allowlist ({"test", "train", "why", "reviewed_by", "date"})."""
    ok = {(a["test"], a["train"]) for a in allow if a.get("why") and a.get("reviewed_by")}
    return [p for p in pairs if (p[0], p[1]) not in ok]
