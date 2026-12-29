"""The registry's row builders: the line-level and photo rows the worker processes compute (IDEAS I-224;
module-level functions of plain arguments), the runner's jobs (I-225) and the per-tablet and per-run
rows of the sets, tablets, labels, issues and runs tables."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform import facetarget as FT

import pandas as pd

from cuneiform.paths import repo_files as AR
from cuneiform.paths import script_modules as SM
from cuneiform import evalsets as E
from cuneiform import predstore as PRED
from cuneiform import ondisk as OD, ondisk_files as ODF, ondisk_reads as ORD

from cuneiform.registry.schema import TABLES, _cols, under

if TYPE_CHECKING:
    import numpy as np
    from collections.abc import Callable


# ---- line-level and photo builders (IDEAS I-224; run in worker processes: module-level, plain arguments) -----------------
PHOTO_SNAPSHOT = "2022"     # the CDLI catalogue snapshot museum numbers are read from (photo_campaigns.py's)
PHOTO_BUCKETS = 64        # photos cache parts (by a hash of the pid)
ATF_BUCKETS = 8           # corpus_atf cache parts per CDLI snapshot (by corpusview.bucket_of), computed in parallel
EBL_EXPORT = "ext/ebl_api"              # the eBL export pages (eBL /fragments/retrieve-all, 2026-11-23), under the data root
EBL_DELTA = "ext/ebl_api_mb_delta"      # fragments fetched since (mb_gold_census.py fetch-ebl; SOURCE.json lists them)


def gold_tables(golds: list[Path]) -> tuple[dict, list]:
    """gold_lines and gold_faces of every gold file, through the scorer's own parse (runs.parsed_gold) and its line
    order (score.ordered): n_signs are the signs score() aligns (not omitted, not x), n_visible those of them that
    count for recall; face is the reader face (lineloss.face_of); gold_faces as lineloss.gold_faces."""
    from cuneiform import atf as A, lineloss as LL, runs as RU, score as S
    lines, faces = [], []
    for g in golds:
        pid = g.stem
        t = RU.parsed_gold(g, pid)
        single = LL.single_surface(t.lines)
        for i, ln in enumerate(S.ordered(t)):
            sg = [x for x in ln.signs if x.status != "omitted" and x.reading != "x"]
            lines.append((pid, i, ln.surface, ln.column, ln.label, ln.span, len(sg), sum(1 for x in sg if x.visible),
                          A.unknown_position(ln.label), LL.face_of(ln.surface, single)))
        for nm, f in LL.gold_faces(t).items():
            faces.append((pid, nm, f["gold_lines"], f["rows"], f["cols"], f["space"]))
    return {"gold_lines": pd.DataFrame(lines, columns=_cols("gold_lines")),
            "gold_faces": pd.DataFrame(faces, columns=_cols("gold_faces"))}, []


def line_tables(runs_dir: str, run: str, data: str, pids: list[str]) -> tuple[dict, list]:
    """pred_lines and line_align of one run's scored tablets: each scored exactly as runs.score_run scores it (the
    gold file under <data>/gold through runs.parsed_gold, score.load_prediction, score.score at the sign level), the
    line pairing score() used (Score.line_pairs), per gold line its visible and matched visible signs (score()'s
    gold_flags, so they sum to score_sign.json's gold_visible and matched_visible) and lineloss.line_facts (lost,
    merged, edge, shown: runs.shown_surfaces). pred_lines: the predicted lines in score order; n_signs the signs
    score() counts (not x), mean / min of their confidences (as scored), conf the line's, y_min / y_max the extent of
    the line's sign_xy (the run's frame: the crop's for FACES_DIR runs, the photo's for photo reads)."""
    from cuneiform import lineloss as LL, runs as RU, score as S
    rd = Path(runs_dir)
    pl_rows, la_rows, read = [], [], []
    G = RU.RunGold(run, rd, Path(data) / "gold")     # the gold parse and revision it was scored under (IDEAS I-314)
    for pid in pids:
        gp = Path(data) / "gold" / f"{pid}.atf"
        if not gp.exists():
            raise FileNotFoundError(f"{run} {pid}: scored, but {gp} is missing (the scorer's gold)")
        gold = G(pid, gp)
        pj = PRED.pred(RU.run_dir(run, rd), pid)
        n0 = len(S.CONF_MISMATCH)
        pred = G.prediction(pj)
        del S.CONF_MISMATCH[n0:]
        al = LL.aligned(gold, pred)
        # the raw prediction line of each parsed line (load_prediction keeps their order; _order sorts stably)
        raw_of = {id(ln): pj["lines"][k] for k, ln in enumerate(pred.lines)}
        for j, ln in enumerate(al["pl"]):
            cs = [x.conf if x.conf is not None else 0.7 for x in ln.signs if x.reading != "x"]
            ys = [xy[1] for xy in (raw_of[id(ln)].get("sign_xy") or [])]
            pl_rows.append((run, pid, j, ln.surface, ln.column, ln.label, len(cs), ln.conf,
                            sum(cs) / len(cs) if cs else None, min(cs) if cs else None,
                            min(ys) if ys else None, max(ys) if ys else None, len(ys)))
        shown = RU.shown_surfaces(run, pid, rd, pj)
        # without faces_read, shown_surfaces looked for the run's FACES_DIR crops: they are sources too (a missing one
        # is recorded as missing, so one that appears later rebuilds the part)
        if pj.get("faces_read") is None and (fd := RU.faces_dir(run, rd)):
            read += [fd / f"{pid}_{c}{e}" for c in "or" for e in (".png", ".jpg")]
        for f in LL.line_facts(al, shown):
            la_rows.append((run, pid, f["idx"], f["key"], f["pred"], f["sim"], f["gv"], f["mv"], f["pred_signs"],
                            f["face"], f["shown"], f["lost"], f["merged"], f["edge"]))
    return {"pred_lines": pd.DataFrame(pl_rows, columns=_cols("pred_lines")),
            "line_align": pd.DataFrame(la_rows, columns=_cols("line_align"))}, read


def face_scale_rows(faces_dir: str | None, detr_dir: str, k: float, data: str, pids: list[str]) -> tuple[dict, list]:
    """face_scale rows of one (FACES_DIR, DETR_DIR, DETR_K) the detr-scaled reads used: every face crop the reader was
    given (the FACES_DIR manifest's crops; for a photo read, imaging.segment_faces' obverse / reverse of
    <data>/img/<pid>.jpg, as face_infer.load_faces) of every tablet with a DETR file, its size and offset in the frame
    sign_xy uses, the DETR boxes >= .3, facectc.detr_n and, where that is None, the heuristic (lineseg on the crop: the
    DETR_FALLBACK=est rule). note: why a face has no n (no DETR file; DETR saw another size)."""
    from cuneiform import facecrops as FC, imaging as I, lineloss as LL
    ddir = under(Path(data), detr_dir)
    have = {j.stem[:-2] for j in ddir.glob("*.json") if j.stem[-2:] in ("_o", "_r")}
    pids = [p for p in pids if p in have]          # a scored tablet without DETR files: no scale rows (no read used it)
    rows, read = [], []
    man = fdir = None
    if faces_dir:
        fdir = under(Path(data), faces_dir)
        man = FC.load_manifest(fdir)
    for pid in pids:
        crops = {}
        if man is not None:
            if pid not in man["tablets"]:
                continue                          # boxes of a tablet this crop set does not hold
            present, _ = FC.faces_of(man, fdir, pid)
            for nm, f in present.items():
                crops[nm] = (lambda f=f: I.load(f), None, (0, 0), f)
        else:
            ph = Path(data) / "img" / f"{pid}.jpg"
            if not ph.exists():
                continue                          # boxes of a photo no longer held: no read can use them
            im = I.load(ph)
            for fc in I.segment_faces(im):
                if fc.name in LL.FACES:
                    c = I.crop(im, fc.box)
                    crops[fc.name] = (lambda c=c: c, c.shape, (max(0, fc.box[0] - 10), max(0, fc.box[1] - 10)), None)
        for nm, (load, shape, (ox, oy), path) in sorted(crops.items()):
            jf = ddir / f"{pid}_{nm[0]}.json"
            if not jf.exists():
                rows.append((faces_dir, detr_dir, k, pid, nm, None, None, ox, oy, None, None, None, "no DETR file"))
                continue
            dj = json.loads(jf.read_text(encoding="utf-8"))
            w, h = dj["width"], dj["height"]
            if shape is not None and (shape[1], shape[0]) != (w, h):
                rows.append((faces_dir, detr_dir, k, pid, nm, shape[1], shape[0], ox, oy, None, None, None,
                             f"DETR saw {w}x{h}, the crop is {shape[1]}x{shape[0]}"))
                continue
            loaded: list = []

            def crop(load: Callable[[], np.ndarray] = load, loaded: list = loaded, path: Path | None = path,
                     w: int = w, h: int = h, jf: Path = jf) -> np.ndarray:
                im = load()
                if (im.shape[1], im.shape[0]) != (w, h):
                    raise ValueError(f"DETR saw {w}x{h}, the crop is {im.shape[1]}x{im.shape[0]}")
                if path is not None:
                    loaded.append(path)
                return im
            try:
                n, src, nb = LL.scale_n(dj["boxes"], h, k, crop)
            except ValueError as e:
                rows.append((faces_dir, detr_dir, k, pid, nm, None, None, ox, oy, None, None, None, str(e)))
                continue
            read += loaded
            rows.append((faces_dir, detr_dir, k, pid, nm, w, h, ox, oy, nb, n if src == "detr" else None,
                         n if src == "est" else None, None))
    return {"face_scale": pd.DataFrame(rows, columns=_cols("face_scale"))}, read


def photo_rows_many(args: list[tuple]) -> tuple[dict, list]:
    """photo_rows of a bucket of photos, one table."""
    dfs = [photo_rows(*a)[0]["photos"] for a in args]
    return {"photos": pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=_cols("photos"))}, []


def photo_rows(path: str, prov: str, gold: str, rel: str) -> tuple[dict, list]:
    """The photos row of one photo (photostats.photo_row): kind detail (a CDLI detail photo, `_d`, by its .prov.json),
    fatcross (several photographed views) or main (one view); source from the .prov.json; obverse_lines the gold's
    physical obverse lines (photostats.gold_lines), which sets the reader's scale."""
    from cuneiform import atf as A
    from cuneiform.registry import photo_measures as PS
    ph, pv, gp = Path(path), Path(prov), Path(gold)
    meta = json.loads(pv.read_text(encoding="utf-8")) if pv.exists() else {}
    ol = None
    if gp.exists():
        ol = PS.gold_lines(A.parse(gp.read_text(encoding="utf-8", errors="replace"), ph.stem).lines, "obverse") or None
    r = PS.photo_row(ph, ol)
    detail = meta.get("kind") == "photo_d" or str(meta.get("image_url", "")).endswith("_d.jpg")
    kind = "detail" if detail else "fatcross" if r["n_views"] >= 2 else "main"
    row = {"pid": ph.stem, "path": rel, "kind": kind, "px_w": r["photo_w"], "px_h": r["photo_h"], "kb": r["photo_kb"],
           "dpi": r["dpi"], "q0": r["q0"], "software": r["software"].replace("\x00", "").strip() or None,
           "camera": r["camera"].replace("\x00", "").strip() or None,
           "exif_year": r["exif_year"], "source": meta.get("source"), "obverse_lines": ol,
           **{c: r.get(c) for c in ("n_views", "bg_grey", "view", "view_w", "view_h", "px_per_line", "scale",
                                    "mask_frac", "exp_mean", "exp_std", "p2", "p98", "clip_hi", "clip_lo", "saturation",
                                    "relief", "fine_ratio", "coherence", "macro")}}
    return {"photos": pd.DataFrame([row], columns=_cols("photos"))}, []


# ---- the runner's jobs (IDEAS I-225) -------------------------------------------------------------------------------------
_JOB_CARD =re.compile(r"(?:^|_)i(\d{3})(?!\d)")      # 2026-11-28_i207b-ur3-seed2 -> I-207


def job_card(name: str, job: str, queued: dict[str, str]) -> tuple[str | None, str | None]:
    """(card, how) of a job: the IDEAS id of its QUEUE.md line (queued: job path -> id), else the i<NNN> its name
    carries, else (None, None): never guessed further."""
    if job in queued:
        return queued[job], "QUEUE.md"
    m = _JOB_CARD.search(name)
    return (f"I-{m.group(1)}", "job name") if m else (None, None)


def job_rows(root: Path) -> pd.DataFrame:
    """One row per run the runner started (logs/runner_state.jsonl, in start order). Ended: its end record (exit,
    JOB_DONE, how), duration and GPU-hours from the start and end times (the runner holds the GPU for one job at a
    time, so wall time is GPU time). No end record: its exit file if the wrapper wrote one (status exited: the runner
    closes it on its next cycle), else running (duration NULL). An exit file that disagrees with the end record, or
    that does not hold an exit code, stops (rule 4: never read past)."""
    from cuneiform.runner import run_logs as RL
    from cuneiform.notebook import work_queue as WQ
    recs = WQ.read_state(root)
    queued = {ln.job: ln.idea for ln in WQ.load(root).lines() if ln.job} if (root / WQ.QUEUE_FILE).is_file() else {}
    ends, logs = {r["run"]: r for r in recs if r.get("event") == "end"}, RL.run_logs(root, recs)   # I-444: own logs
    rows = []
    for r in recs:
        if r.get("event") != "start":
            continue
        run, name = r["run"], r["name"]
        ef = root / WQ.RUNS_DIR / f"{run}.exit"
        xf = None
        if ef.is_file():
            t = ef.read_text(encoding="utf-8").strip()
            if not t.lstrip("-").isdigit():
                raise ValueError(f"{WQ.RUNS_DIR}/{run}.exit holds {t!r}, not an exit code")
            xf = int(t)
        card, how_card = job_card(name, r["job"], queued)
        e = ends.get(run)
        if e is not None:
            if xf is not None and e.get("exit") is not None and e["exit"] != xf:
                raise ValueError(f"run {run}: its end record says exit {e['exit']}, {WQ.RUNS_DIR}/{run}.exit {xf}")
            dur = e["ts"] - r["ts"]
            rows.append((run, name, r["job"], card, how_card, logs[run], WQ.time_s(r["ts"]), WQ.time_s(e["ts"]),
                         r["ts"], e["ts"], round(dur, 1), round(dur / 3600, 3), e.get("exit"), bool(e.get("job_done")),
                         e.get("how"), "done" if WQ.end_ok(e) else "failed"))
        else:
            rows.append((run, name, r["job"], card, how_card, logs[run], WQ.time_s(r["ts"]), None, r["ts"], None,
                         None, None, xf, None, "exit file, not closed by the runner yet" if xf is not None else
                         "no end record and no exit file", "exited" if xf is not None else "running"))
    return pd.DataFrame(rows, columns=_cols("jobs"))


# ---- builders (moved from 42388bb3a1:scripts/data/build_registry.py, the SQLite registry, 2026-11-27) ------------------------------
def labels(root: Path) -> list[tuple[str, str, str, str]]:
    def B(name: str) -> Path:
        return AR.benchmark_path(name, root, must_exist=False)
    rows: list[tuple[str, str, str, str]] = []
    g = json.loads(B("ob_genres_labels_v0.json").read_text(encoding="utf-8"))
    for part in g.values():
        for pid, d in part.items():
            rows += [(pid, k, str(v), "benchmark/ob_genres_labels_v0.json") for k, v in d.items()]
    for pid, d in json.loads(B("mb_splits_v1.json").read_text(encoding="utf-8"))["labels"].items():
        rows += [(pid, k, str(v), "benchmark/mb_splits_v1.json") for k, v in d.items()]
    for name in ("ur3_test2_v0.json", "ob_letters_test_v0.json", "mb_kassite_val_v0.json"):
        for pid, d in json.loads(B(name).read_text(encoding="utf-8"))["labels"].items():
            rows += [(pid, k, str(v), f"benchmark/{name}") for k, v in d.items()]
    sl = B(E.SET_LABELS)
    if not sl.exists():
        raise FileNotFoundError(f"{sl} missing: build it with python -m cuneiform.set_labels_build (every set's labels)")
    for pid, d in json.loads(sl.read_text(encoding="utf-8"))["labels"].items():
        rows += [(pid, k, str(v), E.SET_LABELS) for k, v in d.items()]
    nb = json.loads(B("nb_cdli_test_v1.json").read_text(encoding="utf-8"))
    for key in ("object", "genre"):
        rows += [(pid, key, str(v), "benchmark/nb_cdli_test_v1.json") for pid, v in (nb.get(key) or {}).items()]
    return rows


def issues(root: Path, data: Path) -> list[tuple[str, str, str, str]]:
    def B(name: str) -> Path:
        return AR.benchmark_path(name, root, must_exist=False)
    rows: list[tuple[str, str, str, str]] = []
    for ln in B("tablet_issues.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows.append((r["pid"], r["kind"], r.get("note", ""), r["source"]))
    lists = [(B("mb_val2_seals_v0.txt"), "cylinder seal (unwrapped sheet photo)", "FINDINGS §86 item 17"),
             (data / "derived" / "ob_swaps.txt", "training photo shows the reverse on top (swap list)", "FINDINGS §86 item 15"),
             (data / "derived" / "nb1_swaps.txt", "training photo shows the reverse on top (swap list)", "FINDINGS §86 item 15"),
             (B("near_twins_v0.txt"), "near-copy of an evaluation text (training exclusion)", "FINDINGS §69"),
             (B("ur3_test2_twins_v0.txt"), "near-copy of an Ur III test2 text (training exclusion)", "IDEAS I-094 (b)"),
             (B("ob_letters_test_twins_v0.txt"), "near-copy of an OB letters test text (training exclusion)",
              "IDEAS I-094 (b)"),
             (B("mb_kassite_val_twins_v0.txt"), ("other record or near-copy of an MB Kassite val object (training "
              "exclusion)"), "IDEAS I-094 (a)"),
             (B("ob_val_twins_v0.txt"), "OB val tablet with a near-copy in the training texts", "FINDINGS §86 item 3")]
    for path, kind, src in lists:
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: the registry would silently lose these issues")
        rel = ("data/" + path.relative_to(data).as_posix()) if path.is_relative_to(data) else \
            f"benchmark/{path.name}"          # a benchmark list by its stable name (IDEAS I-287)
        rows += [(pid, kind, "", f"{rel} ({src})") for pid in path.read_text(encoding="utf-8").split()]
    return rows


def gold_text(pid: str, gold_dir: Path, ebl_texts: list[Path], _ebl: dict = {}) -> str | None:  # noqa: B006 (cache)
    """The gold C-ATF of an evaluation tablet: <gold_dir>/<pid>.atf, or for an eBL fragment the C-ATF of the eBL
    downloads' texts.jsonl (first file wins, sorted). None without gold: the registry reads gold only, it never
    downloads it (runs.fetch_gold does only on request, GOLD_FETCH=1, recorded; IDEAS I-269)."""
    gp = gold_dir / f"{pid}.atf"
    if re.fullmatch(r"P\d{6}", pid) or gp.exists():
        return gp.read_text(encoding="utf-8", errors="replace") if gp.exists() else None
    key = tuple(map(str, ebl_texts))
    if key not in _ebl:
        d: dict[str, str] = {}
        for f in ebl_texts:
            for ln in open(f, encoding="utf-8"):
                r = json.loads(ln)
                d.setdefault(r["pid"], r["atf"])
        _ebl[key] = d
    return _ebl[key].get(pid)


NO_TEXT_KIND = "gold has no text line (only $ lines)"


def no_text_issues(tablets: pd.DataFrame, gold_dir: Path, ebl_texts: list[Path]) -> list[tuple[str, str, str, str]]:
    """An issue row for every evaluation tablet whose gold parses to no text line (n_lines 0; e.g. P216542, whose only
    line is `$ (misplaced)`): it stays in its frozen set, and the scorer names it (runs.score_run
    "gold_without_text_lines"), since every predicted sign on it is a false positive (IDEAS I-226)."""
    out: list[tuple[str, str, str, str]] = []
    for pid in tablets.loc[tablets["n_lines"] == 0, "pid"]:
        said = [ln.strip() for ln in (gold_text(pid, gold_dir, ebl_texts) or "").splitlines()
                if ln.strip().startswith(("$", "#")) and not ln.strip().startswith("#atf")]
        out.append((pid, NO_TEXT_KIND, "scored as F1 0 whatever is read; the gold says: " + " | ".join(said),
                    "cuneiform.atf.parse (IDEAS I-226)"))
    return out


def tablet_row(pid: str, gold_dir: Path, ebl_texts: list[Path]) -> tuple | None:
    """Gold counts of one tablet (the SQLite registry's tablets row), from its gold (gold_text); None without gold."""
    from cuneiform import atf as A
    from cuneiform.textkinds import kinds
    text = gold_text(pid, gold_dir, ebl_texts)
    if text is None:
        return None
    t = A.parse(text, pid)
    c, tot = kinds(text, pid)
    per_face: dict = {}
    for ln in t.lines:
        per_face[(ln.surface, ln.column)] = per_face.get((ln.surface, ln.column), 0) + ln.span
    obj = re.search(r"^@object\s+(\S.*)$", text, re.M)
    return (pid, tot, sum(ln.span for ln in t.lines), max(per_face.values(), default=0),
            max(A.face_columns(t).values(), default=0), c["face over 24 lines"], c["multi-column face"],
            c["edge, seal or envelope"], obj.group(1).strip() if obj else "tablet")


def face_rows(idx: Path, name: str) -> pd.DataFrame:
    rows = []
    with open(idx, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            rows.append((name, r["pid"], r["face"], r.get("column", "0"),
                         json.dumps(r.get("band")) if "band" in r else None, r["n_lines"],
                         sum(1 for s in FT.signs_only(r["signs"]) if s != "<nl>"), r["h"], r["w"]))
    return pd.DataFrame(rows, columns=[c for c, _ in TABLES["faces"]])


def run_kind(name: str) -> str:
    """'diag' for a diagnostic read (runs/_diag_*), 'input' for the other runs/_* (prepared inputs), else 'run'."""
    return "diag" if name.startswith("_diag") else "input" if name.startswith("_") else "run"


def run_row(d: Path, sets: list | None = None) -> tuple:
    from cuneiform import records as RC
    cfg = OD.RunConfig.read(d / "config.json").as_dict() if (d / "config.json").exists() else {}
    sm = ODF.RunSummary.read(d / "summary.json").as_dict() if (d / "summary.json").exists() else {}
    s, cov, lm = sm.get("sign", {}), sm.get("coverage", {}), cfg.get("lm") or {}
    if "set_code" in cfg:             # face_infer / recog_infer record it since IDEAS I-223
        code, how = cfg["set_code"], f"recorded ({cfg.get('set_code_how')})"
    else:
        code, how = RC.infer_set_code(RC.tablet_ids(d), sets)
    script = SM.script_of(cfg["script"]) if isinstance(cfg.get("script"), str) else cfg.get("script")   # I-665
    return (d.name, script, cfg.get("model"), cfg.get("source_run"), lm.get("path"), lm.get("alpha"),
            lm.get("beta"), cfg.get("commit"), cfg.get("written"), sm.get("scored_at"), s.get("n_tablets"),
            s.get("precision"), s.get("recall"), s.get("f1"), s.get("recall_readable"), cov.get("frozen_set"),
            cov.get("n_missing"), cov.get("n_extra"), json.dumps(cfg, ensure_ascii=False) if cfg else None,
            run_kind(d.name), code, how, sm.get("gold_parse", "v0") if sm else None, *_rates(d))


def _rates(d: Path) -> tuple:
    """(ser, its interval, its control, cer, its interval, its control) of a run's ser.json (cuneiform.ser), Nones
    where it has none."""
    f = d / "ser.json"
    rec = ORD.RunSer.read(f).as_dict() if f.exists() else {}
    out = []
    for k in ("ser", "cer"):
        b = rec.get(k) or {}
        lo, hi = b.get("ci") or (None, None)
        out += [b.get("rate"), lo, hi, b.get("control")]
    return tuple(out)
