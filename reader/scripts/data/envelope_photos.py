"""CDLI envelope photos (/dl/photo/<P>_e.jpg; IDEAS I-329): count them, HEAD-check them, fetch them, and cut them into
the envelope crop set that face_infer.py ENVELOPE=v0 reads (cuneiform.envelope has the rule).

  census [--json FILE]   counts, from the gold and the records only (no photo opened): (a) per frozen val set, its
                         tablets, those with a CDLI 2026 envelope asset record (artifact_aspect 'envelope' in the raw
                         artifact-assets pages of data/bulk_2026: the CSV drops the aspect), those CDLI serves an _e
                         photo for (heads.jsonl, after `head`), those whose gold has @envelope / @case signs and how many;
                         (b) per reader period, the texts with an envelope record, by status (trained, held out, free) and
                         transliteration (the registry's corpus table), and the HEAD sample's outcomes per stratum
  head [--sample N] [--run SRC_RUN]
                         HEAD /dl/photo/<P>_e.jpg (<= 2 request starts a second over 3 threads, the project's generic user agent)
                         for every CDLI tablet of the frozen val sets, then a sample of N free texts per reader period
                         from each of two strata: with an envelope record, and of a catalogue object type naming an
                         envelope without one (sha1 order of the P-number: a prefix is a random sample). A definite answer
                         is 200 with an image type, or 404; one line per text to heads.jsonl ({pid, checked, status, type,
                         why}); anything else is retried on the next run, never written (rule 4). Resumable. --run:
                         only the candidates of runs/SRC_RUN (an envelope asset record), as a job's input step does.
  fetch [--run SRC_RUN]  GET the _e photo of every val tablet (--run: of runs/SRC_RUN) whose HEAD answered 200 into
                         photos/<P>_e.jpg (a new file only), with manifest.jsonl ({pid, file, url, bytes, sha1, width, height, fetched}).
  assets                 rebuild benchmark/records/cdli_envelope_assets_2026.json, the tracked list of the tablets with
                         a CDLI 2026 envelope asset record, from the raw artifact-assets pages of data/bulk_2026
                         (cuneiform.envelope.write_assets; every read takes its candidates from that list)
  crops SRC_RUN OUT_DIR  the envelope crop set of every tablet of runs/SRC_RUN (facecrops.CropSet; builder names
                         ENVELOPE=v0): each tablet's envelope photo cut by envelope.faces (VIEW_FILTER=v0, no object
                         type), obverse and reverse written or absent with the reason (no _e photo: HEAD 404 and its
                         date; no envelope asset record and no HEAD: cuneiform.envelope.status, F-0139's records match
                         the HEADs; not a CDLI number; no such view). A candidate never HEAD-checked stops (run
                         `head --run SRC_RUN` first). The envelope read is unconditional since I-338.
Everything goes under the data root's ext/cdli_envelope/ (envelope.PHOTO_SET): heads.jsonl, photos/, manifest.jsonl and
SOURCE.json (the source, the user agent, the rate, each run's date and counts). Downloads approved by the owner.
SRC_RUN is runs/SRC_RUN below the working directory, as face_infer.py and build_crops.py read it (a portable read runs
these steps from its home, IDEAS I-335).
usage: envelope_photos.py census [--json FILE] | head [--sample N] [--run SRC_RUN] | fetch [--run SRC_RUN] | assets |
       crops SRC_RUN OUT_DIR"""
from __future__ import annotations

from typing import Any
import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cuneiform import envelope as EV, evalsets as E, periods as PER  # noqa: E402
from cuneiform import ondisk_sources as ODS  # noqa: E402
from cuneiform.paths import repo_files as AR  # noqa: E402
from cuneiform.paths.data_root import data_dir  # noqa: E402

RATE = 2.0                       # request starts per second, at most (the owner's limit for CDLI)
WORKERS = 3                      # threads: a HEAD takes 1-3 s, so one thread stays far under RATE
PERIODS = PER.PRESENT   # the reader periods (cuneiform.periods), in their order
PNUM = re.compile(r"^P\d{6}$")


def envelope_records() -> dict[str, list[str]]:
    """{pid: [asset type and aspect]} of every CDLI 2026 asset record whose artifact_aspect names an envelope
    (cuneiform.envelope.records: the tracked list built from the raw pages of data/bulk_2026; missing, it stops)."""
    try:
        return {p: list(v) for p, v in EV.records().items()}
    except EV.EnvelopeError as e:
        raise SystemExit(str(e)) from None


def run_pids(src_run: str) -> list[str]:
    """The tablets of run SRC_RUN, wherever it is filed (a missing run stops)."""
    d = AR.run_dir(src_run, ".") / "tablets"
    if not d.is_dir():
        raise SystemExit(f"{d} missing: no such source run")
    return sorted(x.name for x in d.iterdir())


def val_sets() -> list[tuple[str, list[str]]]:
    return [(c, list(ids)) for c, r, ids, _s in E.frozen_sets() if r == "val"]


def envelope_gold() -> dict[str, tuple[int, int]]:
    """{pid: (envelope signs, visible signs)} of every val tablet with gold, by forward_versions.off_object_signs (the
    I-327 gold side: signs on surfaces the parse names 'envelope ...')."""
    from cuneiform import forward_versions as FS
    gold = data_dir() / "gold"
    out = {}
    for _c, ids in val_sets():
        for p in ids:
            f = gold / f"{p}.atf"
            if p in out or not f.exists():
                continue
            off, tot, _by = FS.off_object_signs(f.read_text(encoding="utf-8", errors="replace"), p)
            out[p] = (off, tot)
    return out


def _sha_order(ids) -> list[str]:
    return sorted(ids, key=lambda p: hashlib.sha1(p.encode()).hexdigest())


def _corpus():
    from cuneiform.registry.database import Registry
    return Registry().df("SELECT id, reader_period, status, translit, object_type FROM corpus WHERE id_kind = 'cdli'")


def _source(out: Path) -> dict[str, Any]:
    f = out / "SOURCE.json"
    return ODS.EnvelopeSource.read(f).as_dict() if f.exists() else {
        "what": "CDLI envelope photos (IDEAS I-329; scripts/data/envelope_photos.py)", "source": EV.URL,
        "user_agent": None, "rate_per_s": RATE, "runs": []}


def _save_source(out: Path, src: dict[str, Any]) -> None:
    ODS.EnvelopeSource.write(out / "SOURCE.json", src)        # through SOURCE.json.tmp, as before


def _session():
    import requests
    from cuneiform import http
    s = requests.Session()
    s.headers["User-Agent"] = http.USER_AGENT        # the project's generic agent: no personal detail
    return s, http.USER_AGENT


def head(sample: int, src_run: str | None = None) -> None:
    out = EV.photo_set()
    out.mkdir(parents=True, exist_ok=True)
    done = EV.heads()
    todo: list[tuple[str, str]] = []
    seen = set(done)
    if src_run not in (None, ""):                                      # a job's set: only its candidates (an envelope asset record)
        for p in EV.candidates(run_pids(src_run)):
            if PNUM.match(p) and p not in seen:
                todo.append((p, f"run {src_run}")); seen.add(p)
    else:
        from cuneiform import records as RC
        recs = RC.records()
        for _c, ids in sorted(val_sets(), key=lambda cs: cs[0] not in recs):   # the sets with a read of record first
            for p in ids:
                if PNUM.match(p) and p not in seen:
                    todo.append((p, "val")); seen.add(p)
    if sample:
        rec = envelope_records()
        df = _corpus()
        free = df[df.status == "free"]
        for per in PERIODS:
            sub = free[free.reader_period == per]
            withr = _sha_order([p for p in sub.id if p in rec])[:sample]
            typ = sub[sub.object_type.fillna("").str.contains("envelope")]
            without = _sha_order([p for p in typ.id if p not in rec])[:sample]
            for p in withr:
                if p not in seen:
                    todo.append((p, f"sample {per}: envelope record")); seen.add(p)
            for p in without:
                if p not in seen:
                    todo.append((p, f"sample {per}: envelope object type, no record")); seen.add(p)
    s, ua = _session()
    src = _source(out)
    src["user_agent"] = ua
    run = {"cmd": "head", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "asked": len(todo), "sample": sample,
           "workers": WORKERS}
    print(f"HEAD {len(todo)} texts ({len(done)} answered before)", flush=True)
    lock = threading.Lock()
    state = {"next": 0.0, "n": 0, "err": 0}

    def one(item, fh) -> None:
        p, why = item
        with lock:                                   # request starts at most RATE a second across the workers
            now = time.time()
            t = max(now, state["next"])
            state["next"] = t + 1 / RATE
        time.sleep(max(0.0, t - time.time()))
        try:
            r = s.head(EV.URL.format(p=p), timeout=60, allow_redirects=True)
        except Exception as e:                       # noqa: BLE001  a network error is retried next run, never "no photo"
            with lock:
                state["err"] += 1
            print(f"{p}: error {type(e).__name__}", flush=True)
            return
        typ = r.headers.get("Content-Type", "")
        if not (r.status_code == 404 or (r.status_code == 200 and typ.startswith("image/"))):
            with lock:
                state["err"] += 1
            print(f"{p}: {r.status_code} {typ}: not an answer, retried next run", flush=True)
            return
        with lock:
            fh.write(json.dumps({"pid": p, "checked": time.strftime("%Y-%m-%d"), "status": r.status_code,
                                 "type": typ, "why": why}) + "\n")
            fh.flush()
            state["n"] += 1
            if state["n"] % 100 == 0:
                print(f"{state['n']} / {len(todo)}", flush=True)

    with open(out / "heads.jsonl", "a", encoding="utf-8") as fh, ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(lambda it: one(it, fh), todo))
    run.update({"ended": time.strftime("%Y-%m-%d %H:%M:%S"), "answered": state["n"], "errors": state["err"]})
    src["runs"].append(run)
    _save_source(out, src)
    print(f"answered {state['n']}, errors {state['err']}")


def fetch(src_run: str | None = None) -> None:
    import cv2
    import numpy as np
    out = EV.photo_set()
    (out / "photos").mkdir(parents=True, exist_ok=True)
    val = set(run_pids(src_run)) if src_run not in (None, "") else {p for _c, ids in val_sets() for p in ids}
    held = EV.photos()
    todo = [p for p, h in sorted(EV.heads().items()) if p in val and EV.outcome(h) == "photo" and p not in held]
    s, ua = _session()
    src = _source(out)
    src["user_agent"] = ua
    run = {"cmd": "fetch", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "asked": len(todo)}
    n = 0
    last = 0.0
    with open(out / "manifest.jsonl", "a", encoding="utf-8") as fh:
        for p in todo:
            f = out / "photos" / f"{p}_e.jpg"
            if f.exists():
                sys.exit(f"{f} exists but is not in manifest.jsonl: never overwritten; look at it first")
            wait = 1 / RATE - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            r = s.get(EV.URL.format(p=p), timeout=180)
            if r.status_code != 200 or r.content[:2] != b"\xff\xd8":
                print(f"{p}: {r.status_code}, not a JPEG: not written (rerun to retry)", flush=True)
                continue
            im = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                print(f"{p}: the JPEG does not decode: not written", flush=True)
                continue
            f.write_bytes(r.content)
            fh.write(json.dumps({"pid": p, "file": f"photos/{f.name}", "url": EV.URL.format(p=p),
                                 "bytes": len(r.content), "sha1": hashlib.sha1(r.content).hexdigest(),
                                 "width": im.shape[1], "height": im.shape[0],
                                 "fetched": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            fh.flush()
            n += 1
            print(f"{p}: {im.shape[1]}x{im.shape[0]}", flush=True)
    run.update({"ended": time.strftime("%Y-%m-%d %H:%M:%S"), "fetched": n})
    src["runs"].append(run)
    _save_source(out, src)


def envelope_sources(pids: list[str], local: Path | None) -> tuple[dict[str, str], dict[str, Path], str]:
    if local is not None:
        if len(pids) != 1 or not local.is_file():
            sys.exit("--local requires one tablet and an existing envelope photo")
        status = {pids[0]: "photo"}
        paths = {pids[0]: local}
        source = "local envelope photo"
    else:
        try:
            status = EV.status(pids)
        except EV.EnvelopeError as e:
            sys.exit(str(e))
        base = EV.photo_set()
        paths = {p: base / str(rec["file"]) for p, rec in EV.photos().items() if p in status and status[p] == "photo"}
        source = "CDLI _e photos"
    return status, paths, source


def crops(src_run: str, out_dir: str, local: Path | None = None) -> None:
    from cuneiform import facecrops as FC, imaging as I, viewfilter as VF
    pids = run_pids(src_run)
    status, paths, source = envelope_sources(pids, local)
    cs = FC.CropSet(out_dir, f"scripts/data/envelope_photos.py crops {src_run} ({EV.ENV}=v0: {source}, "
                             f"{VF.ENV}=v0 faces with no object type)")
    log = {}
    for p in pids:
        if local is None and not PNUM.match(p):
            for nm in FC.SURFACES:
                cs.absent(p, nm, "not a CDLI number: no CDLI envelope photo URL")
            log[p] = "not a CDLI number"
            continue
        if status[p] != "photo":
            for nm in FC.SURFACES:
                cs.absent(p, nm, status[p])
            log[p] = status[p]
            continue
        if p not in paths:
            sys.exit(f"{p}: CDLI serves an envelope photo but it was not fetched: run `fetch` first")
        im = I.load(paths[p])
        ch = EV.faces(im)
        named = {f.name: f for f in ch.faces}
        for nm in FC.SURFACES:
            if nm in named:
                cs.write(p, nm, I.crop(im, named[nm].box))
            elif "whole" in named:
                cs.absent(p, nm, "the envelope photo holds no separate view (one undivided view)")
            else:
                cs.absent(p, nm, f"the envelope photo holds no {nm} view")
        log[p] = {"faces": {k: list(f.box) for k, f in named.items() if k in FC.SURFACES}, **ch.record()}
    cs.save()
    (Path(out_dir) / "envelope_crops.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    n = sum(1 for v in log.values() if isinstance(v, dict))
    print(f"{out_dir}: {len(pids)} tablets, {n} with an envelope photo; {sum(len(v['faces']) for v in log.values() if isinstance(v, dict))} crops")


def census(out_json: str | None) -> dict[str, Any]:
    rec = envelope_records()
    hd = EV.heads()
    eg = envelope_gold()
    res: dict[str, Any] = {"records": len(rec), "val": {}, "periods": {}, "sample": {}}
    for c, ids in val_sets():
        cdli = [p for p in ids if PNUM.match(p)]
        r = [p for p in ids if p in rec]
        served = [p for p in cdli if p in hd and EV.outcome(hd[p]) == "photo"]
        unchecked = [p for p in cdli if p not in hd]
        g = [p for p in ids if eg.get(p, (0, 0))[0] > 0]
        res["val"][c] = {"tablets": len(ids), "cdli": len(cdli), "envelope_record": len(r), "e_photo": len(served),
                         "unchecked": len(unchecked), "envelope_gold": len(g),
                         "envelope_gold_signs": sum(eg[p][0] for p in g),
                         "visible_signs": sum(eg.get(p, (0, 0))[1] for p in ids),
                         "e_photo_and_gold": sorted(set(served) & set(g)),
                         "e_photo_no_gold": sorted(set(served) - set(g)),
                         "gold_no_e_photo": sorted(set(g) - set(served)) if not unchecked else None,
                         "record_not_served": sorted(set(r) - set(served)) if not unchecked else None,
                         "served_no_record": sorted(set(served) - set(r))}
    df = _corpus()
    df["rec"] = df.id.isin(rec)
    df["tr"] = df.translit.fillna("") != ""
    for per in PERIODS + ("",):
        sub = df[(df.reader_period.fillna("") == per) & df.rec]
        res["periods"][per or "none"] = {
            "envelope_record": len(sub),
            "by_status": {k: int(v) for k, v in sub.status.value_counts().items()},
            "free_transliterated": int(((sub.status == "free") & sub.tr).sum()),
            "free_untransliterated": int(((sub.status == "free") & ~sub.tr).sum())}
    for h in hd.values():
        if h["why"] == "val":
            continue
        k = h["why"]
        o = res["sample"].setdefault(k, {"photo": 0, "none": 0})
        o[EV.outcome(h)] += 1
    for c, v in res["val"].items():
        print(f"{c:18s} tablets {v['tablets']:4d} record {v['envelope_record']:3d} _e served {v['e_photo']:3d} "
              f"(unchecked {v['unchecked']}) envelope gold {v['envelope_gold']:3d} ({v['envelope_gold_signs']} of "
              f"{v['visible_signs']} signs) both {len(v['e_photo_and_gold'])} _e w/o gold {v['e_photo_no_gold']} "
              f"gold w/o _e {v['gold_no_e_photo']}")
    for per, v in res["periods"].items():
        print(f"period {per}: {v}")
    for k, v in sorted(res["sample"].items()):
        print(f"HEAD sample {k}: {v}")
    if out_json not in (None, ""):
        Path(out_json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("census"); p.add_argument("--json")
    p = sub.add_parser("head"); p.add_argument("--sample", type=int, default=0)
    p.add_argument("--run", help="HEAD the candidates of runs/RUN instead (a job's set)")
    p = sub.add_parser("fetch"); p.add_argument("--run", help="fetch for the tablets of runs/RUN instead of the val sets")
    sub.add_parser("assets")
    p = sub.add_parser("crops"); p.add_argument("src_run"); p.add_argument("out_dir")
    p.add_argument("--local", type=Path)
    a = ap.parse_args()
    if a.cmd == "census":
        census(a.json)
    elif a.cmd == "head":
        head(a.sample, a.run)
    elif a.cmd == "fetch":
        fetch(a.run)
    elif a.cmd == "assets":
        from cuneiform.paths import repo_files as BF
        out = BF.benchmark_out(EV.ASSETS)
        try:
            d = EV.write_assets(out)
        except EV.EnvelopeError as e:
            sys.exit(str(e))
        print(f"{out}: {d['tablets']} tablets with an envelope asset record")
    else:
        crops(a.src_run, a.out_dir, a.local)


if __name__ == "__main__":
    main()
