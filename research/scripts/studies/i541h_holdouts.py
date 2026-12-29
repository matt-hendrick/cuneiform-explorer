# strict-ok: unreached run by hand (CPU study): I-541 original-period holdouts relabelled under v7 (review only)
"""I-541 / I-472: the parent mp-face-46e3's 2,250 internal holdouts across Ur III, OB, MB, NB and NA, rebuilt from
the parent job's recorded inputs and relabelled under converter v2 + gold parse v7, same holdout IDs and crops.

Independent of the OpenAI agent's staged outputs: the inventory is computed here from data/derived/i454/progress.json
(the 23 face dirs, PERIODS, EXCLUDE_PIDS, VAL_SPLIT_FROM, size filter) with train_face's split semantics written out
below, then checked against three records the trainer itself left (mp-face-46e3/meta.json val_pids, mp-face-46's
val_counts.json pids_sha1 and its val_decodes/gold.parquet rows). Text routing is written out here and cross-checked
row by row against i541_stage.labels (the training-row stage's router).

Per holdout row: the old target re-derived from the old text under the dir's recorded gold parse (routing check), the
ordered source line labels of the face/column/band section under the old and the v7 parse, the v7 token sequence and
the exceptions (line count change, under 3 visible signs, over 400 tokens, I-583 mixed views, selection-file guard,
alias hits). Writes OUT/holdout_rows.jsonl, OUT/exceptions.jsonl and OUT/manifest.json: review only, no trainer index.

usage: CUNEIFORM_DATA=<main data> CUDA_VISIBLE_DEVICES=-1 uv run python scripts/studies/i541h_holdouts.py OUT
OUT must be new and outside the data tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "data"), str(ROOT / "scripts" / "recog"),
                str(Path(__file__).resolve().parent)]

from cuneiform import atf, evalsets, facetarget, idaliases, leakguard, relativescandidate  # noqa: E402
from cuneiform.facefilter import MAX_TOKENS, run_filter  # noqa: E402
from cuneiform.paths import data_root, repo_files  # noqa: E402

Row = dict[str, Any]
PARENT = "mp-face-46"
EXPORT = "mp-face-46e3"
R2 = "v6-candidate-v7parse-r2"
R2_FILE = "derived/i541_v7_candidates/frozen_relatives_v6_candidate_v7parse_r2.json"
R2_SHA1 = "c03de33d1d379f73ba471b28f705d7cd832d59fc"
FROZEN_VAL = ("ob_val_v0.txt", "ur3_val_v0.txt")   # train_face.FROZEN_VAL
CDLI_ONLY = "CDLI 2022"
# I-583_views.md (three NA mixed headers and HS.157) and I-583_surface.md (the six old MB objects)
MIXED_VIEWS = {"K.19999", "K.20333", "K.19501", "HS.157",
               "BM.13279", "YBC.4363", "BM.120960", "HS.245", "HS.1888", "BM.13266"}
STAGE_ROWS = "logs/openai-stage541/try2/review_rows.jsonl"   # F-0393's 95,392 training rows (read for IDs only)
STAGE_SHA256 = "1417d55bf8191185a10f6a6e5dc11f72137592b959a7990350ad04daabec6006"
D6_SETS = ("oakk", "ed3", "oa", "lb", "ach")
SHARED_VOCAB = "logs/openai-prepare472/recipe.json"          # I-472_init.md's mapping record
SHARED_DIGEST = "b9a715052559cbee116fa225cff764765fc1f29c34769453613da69ec29de202"


def read(p: Path) -> Any:
    return json.loads(p.read_bytes())


def jsonl(p: Path) -> list[Row]:
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


def sha256(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256s(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- inventory (train_face semantics, written out)

def settings(data: Path) -> Row:
    return read(data / "derived/i454/progress.json")["settings"][PARENT]


def face_rows(data: Path, st: Row) -> tuple[list[Path], list[str], list[Row]]:
    """Every index row of the 23 dirs, after train_face's size rule (facefilter.run_filter by period, FACE_BANDS unset)
    and EXCLUDE_PIDS: the rows split_for sees."""
    env = st["env"]
    if env.get("FACE_BANDS") or env.get("TRAIN_FRAC") or env.get("VAL_FROM") or env.get("PRODUCTION"):
        raise SystemExit("parent settings use an option this replay does not write out")
    dirs = [data.parent / s for s in st["argv"][1].split(",")]
    periods = env["PERIODS"].split(",")
    if len(periods) != len(dirs):
        raise SystemExit("PERIODS and dirs differ in length")
    rows: list[Row] = []
    for di, d in enumerate(dirs):
        rows.extend({**r, "path": str(d / "faces" / r["file"]), "dir": di} for r in jsonl(d / "index.jsonl"))
    rows, _ = run_filter(rows, [d.name for d in dirs], periods, None)
    excl = set((data.parent / env["EXCLUDE_PIDS"]).read_text(encoding="utf-8").split())
    rows = [{**r, "period": periods[r["dir"]]} for r in rows if r["pid"] not in excl]
    return dirs, periods, rows


def frozen(name: str) -> set[str]:
    return set(repo_files.benchmark_path(name).read_text(encoding="utf-8").split())


def holdout_split(data: Path, rows: list[Row], periods: list[str], split_from: str) -> tuple[set[str], Row]:
    """train_face.period_val_split: per period, VAL_SPLIT_FROM's model's val_pids within the period's rows; else the
    frozen val list if the rows hold any of its tablets (restricted to the period's first dir); else a Random(0) 5%
    (at least 20) of the first dir's sorted tablets."""
    sf = dict(x.split(":", 1) for x in split_from.split(",")) if split_from else {}
    seen: dict[str, str] = {}
    for r in rows:
        if seen.setdefault(r["pid"], r["period"]) != r["period"]:
            raise SystemExit(f"{r['pid']} in two periods")
    vp: set[str] = set()
    how: Row = {}
    for p in dict.fromkeys(periods):
        first = periods.index(p)
        sub = [r for r in rows if r["period"] == p]
        have = {r["pid"] for r in sub}
        dir0 = sorted({r["pid"] for r in sub if r["dir"] == first})
        hits = [f for f in FROZEN_VAL if frozen(f) & have]
        if p in sf:
            if hits:
                raise SystemExit(f"{p}: VAL_SPLIT_FROM with a frozen val set in the data")
            ref = set(read(data.parent / sf[p] / "meta.json")["val_pids"])
            got = ref & have
            how[p] = {"rule": f"VAL_SPLIT_FROM {sf[p]}", "ref": len(ref), "held": len(got)}
        elif hits:
            if len(hits) > 1:
                raise SystemExit(f"{p}: several frozen val sets")
            fz = frozen(hits[0])
            got = fz & set(dir0)
            how[p] = {"rule": f"frozen {hits[0]}", "list": len(fz), "held": len(got),
                      "list_in_later_dirs_only": len((fz & have) - set(dir0)), "list_absent": len(fz - have)}
        else:
            shuffled = list(dir0)
            random.Random(0).shuffle(shuffled)
            got = set(shuffled[: max(20, len(shuffled) // 20)])
            how[p] = {"rule": "seeded 5% of first dir", "first_dir_tablets": len(dir0), "held": len(got)}
        vp |= got
    return vp, how


def trainer_records(data: Path, hold: set[str], held_rows: list[Row]) -> Row:
    """The trainer's own records of its split: meta.json val_pids, val_counts pids_sha1, gold.parquet rows."""
    import pandas as pd
    meta = set(read(data / "models" / EXPORT / "meta.json")["val_pids"])
    vc = read(data / "models" / PARENT / "val_counts.json")["split"]
    sha1 = hashlib.sha1("\n".join(sorted(hold)).encode()).hexdigest()
    from cuneiform.reader.vocab import Vocab
    g = pd.read_parquet(data / "models" / PARENT / "val_decodes" / "gold.parquet")
    # gold.parquet "band" is the trainer's runtime band (FACE_BANDS unset: always 0), not the build's band field
    trainer = Counter(zip(g["pid"], g["file"], g["dir"].astype(int), strict=True))
    mine = {(r["pid"], r["file"], r["dir"]): r for r in held_rows}
    voc = Vocab.load(data / "models" / PARENT / "vocab.json")
    unequal = []
    for rec in g.to_dict("records"):
        r = mine.get((rec["pid"], rec["file"], int(rec["dir"])))
        lines: list[list[int]] = [[]]
        for t in (r["signs"] if r is not None else []):
            if t == "<nl>":
                lines.append([])
            else:
                lines[-1].append(voc.stoi.get(t, voc.stoi["<unk>"]))
        if r is None or [list(map(int, x)) for x in rec["lines"]] != lines:
            unequal.append(rec["file"])
    return {"meta_val_pids_equal": meta == hold, "meta_only": sorted(meta - hold)[:20], "mine_only": sorted(hold - meta)[:20],
            "pids_sha1": sha1, "val_counts_pids_sha1": vc["pids_sha1"], "pids_sha1_equal": sha1 == vc["pids_sha1"],
            "gold_parquet_rows": len(g), "my_rows": len(held_rows),
            "rows_equal": trainer == Counter(mine.keys()) and len(mine) == len(held_rows),
            "scored_targets_equal_index_targets": not unequal, "scored_targets_unequal": unequal[:20]}


# ---------------------------------------------------------------- text routing (written out)

def route(folder: Path, data: Path) -> Row:
    """Where a face dir's label text comes from: subset.json -> its source dir; relabel.json -> train_dir (its
    texts_file, else train_dir/texts.jsonl, else CDLI 2022: the relabel ran on CDLI gold when no eBL file existed);
    drops.json gold_source -> texts_file or CDLI 2022. The old gold parse: drops.json's, else v0 (pre-version
    relabels and builds)."""
    label_dir = folder
    if (folder / "subset.json").exists():
        label_dir = data.parent / read(folder / "subset.json")["source"]
    if (label_dir / "relabel.json").exists():
        r = read(label_dir / "relabel.json")
        train = data.parent / r["train_dir"].replace("\\", "/")
        texts = (data.parent / r["texts_file"]) if r["texts_file"] else train / "texts.jsonl"
        return {"label_dir": str(label_dir), "train": train, "texts": texts if texts.exists() else None,
                "old_parse": "v0"}
    d = read(label_dir / "drops.json")
    train = Path(read(label_dir / "tablet_drops.meta.json")["input_dir"])
    g = d["gold_source"]
    if "texts_file" in g:
        texts = Path(g["texts_file"])
    elif g.get("cdli_snapshot") == "2022":
        texts = None
    else:
        raise SystemExit(f"{label_dir}: unknown gold source {g}")
    return {"label_dir": str(label_dir), "train": train, "texts": texts, "old_parse": d.get("gold_parse") or "v0"}


def texts_for(rt: Row, ids: set[str], period: str, export: tuple[dict[str, str], dict[str, list[str]]],
              cdli: dict[str, dict[str, str]]) -> dict[str, tuple[str, str, str]]:
    """{pid: (old text, v7 text, route)}. CDLI and no-eBL texts are unchanged; new300 texts go through their manifest
    (i541_v7_candidates.label: verified against the export under the recorded converter or the snapshot's ATF);
    other eBL texts are matched to the export fragment(s) whose text under the file's converter is the stored text
    and rewritten under converter v2; an unmatched P-number must equal a CDLI snapshot's ATF."""
    texts = rt["texts"]
    if texts is None:
        return {p: (str(cdli["2022"][p]), str(cdli["2022"][p]), CDLI_ONLY) for p in ids}
    rows = {str(r["pid"]): str(r["atf"]) for r in jsonl(texts) if r["pid"] in ids}
    if rows.keys() != ids:
        raise SystemExit(f"{texts}: missing {sorted(ids - rows.keys())[:5]}")
    frm = atf.texts_converter(texts)
    if frm == atf.NO_EBL:
        return {p: (t, t, "no eBL") for p, t in rows.items()}
    if texts.parent.name.endswith("new300"):
        return new300_texts(texts, rows, period, export, cdli)
    return ebl_texts(rows, frm, export, cdli)


def new300_texts(texts: Path, rows: dict[str, str], period: str, export: tuple[dict[str, str], dict[str, list[str]]],
                 cdli: dict[str, dict[str, str]]) -> dict[str, tuple[str, str, str]]:
    """A new300 dir's texts through its manifest (i541_v7_candidates.label verifies the source and writes v2)."""
    import i541_v7_candidates as C
    man = {r["id"]: r for r in jsonl(texts.parent / "manifest.jsonl") if r.get("fetched") and r["id"] in rows}
    out: dict[str, tuple[str, str, str]] = {}
    for p, t in rows.items():
        m = man[p]
        if m["period"] != period:
            raise SystemExit(f"{p}: manifest period {m['period']}")
        _, v2 = C.label({**m, "gold": t}, export[0], cdli, "v7")
        out[p] = (t, str(v2), str(m["gold_source"]))
    return out


def ebl_texts(rows: dict[str, str], frm: str, export: tuple[dict[str, str], dict[str, list[str]]],
              cdli: dict[str, dict[str, str]]) -> dict[str, tuple[str, str, str]]:
    """eBL texts matched to the export fragment(s) writing the stored text under FRM, rewritten under v2."""
    by_id, by_cdli = export
    out: dict[str, tuple[str, str, str]] = {}
    for p, t in rows.items():
        is_p = re.fullmatch(r"P\d+", p) is not None
        cands = ([by_id[p]] if p in by_id and not is_p else []) + by_cdli.get(p, [])
        exact = {atf.ebl_to_cdli(c, "v2") for c in cands if atf.ebl_to_cdli(c, frm) == t}
        if not exact:
            if not is_p or not any(s.get(p) == t for s in cdli.values()):
                raise SystemExit(f"{p}: no export fragment writes this text under {frm} and no CDLI snapshot holds it")
            out[p] = (t, t, "CDLI number, no eBL match")
        elif len(exact) > 1:
            raise SystemExit(f"{p}: export fragments disagree under v2")
        else:
            out[p] = (t, str(exact.pop()), f"eBL {frm} -> v2")
    return out


# ---------------------------------------------------------------- per-row relabel

def section(tablet: atf.Text, row: Row) -> list[atf.Line]:
    import build_face_dataset as B
    sec = [ln for ln in tablet.lines if ln.surface == row["face"] and ("column" not in row or ln.column == row["column"])]
    if "band" in row:
        a, b = B.band_range(len(sec), *row["band"])
        sec = sec[a:b]
    return sec


def labels_of(sec: list[atf.Line]) -> list[str]:
    return [f"{ln.column}|{ln.label}" for ln in sec]


def relabel_row(r: Row, old_t: atf.Text, new_t: atf.Text) -> Row:
    so, sn = section(old_t, r), section(new_t, r)
    out: Row = {"old_section_lines": len(so), "v7_section_lines": len(sn),
                "labels_equal": labels_of(so) == labels_of(sn)}
    if len(so) == r["n_lines"]:
        out["old_target_reproduced"] = facetarget.face_target(so)[0] == r["signs"]
    else:
        out["old_target_reproduced"] = False
    if not out["labels_equal"]:
        out["old_labels"], out["v7_labels"] = labels_of(so), labels_of(sn)
    if len(sn) == r["n_lines"]:
        seq, vis, clean = facetarget.face_target(sn)
        out.update(signs=seq, visible=vis, clean_frac=clean)
    return out


def alias_status(pid: str, table: dict[str, set[str]], excluded: set[str], face_guard: set[str],
                 frozen_val: set[str]) -> tuple[str | None, list[str]]:
    """(kind, the holdout's other ids in EXCLUDE_PIDS). "guarded val alias": the holdout is a frozen val tablet and
    every such id is out under the r2 face guard (the guard keeping another photo of a val object out of training,
    as intended); "excluded alias": anything else (e.g. a quality exclusion of the same object, K.18655's case)."""
    hits = sorted(idaliases.close({pid}, table) & excluded - {pid})
    if not hits:
        return None, []
    if pid in frozen_val and set(hits) <= face_guard:
        return "guarded val alias", hits
    return "excluded alias", hits


def museum_pairs(data: Path, st: Row, hold: set[str], trained: set[str]) -> dict[str, list[str]]:
    """{holdout: the training ids sharing a museum key with it} (evalsets.id_museum_keys, an eBL id by itself and by
    the museum numbers of the CDLI record its selection row carries): the same object under ids the alias table does
    not link (review: BM.45939 and BM.45868, one join in CDLI P558412)."""
    mus = evalsets.catalogue_museum_numbers()
    cdli: dict[str, str] = {}
    for d in st["argv"][1].split(","):
        sel = Path(route(data.parent / d, data)["train"]) / "selection.jsonl"
        if sel.exists():
            cdli.update({r["id"]: r["cdli"] for r in jsonl(sel) if r.get("cdli")})
    by_key: dict[str, set[str]] = defaultdict(set)
    for i in trained:
        for k in evalsets.id_museum_keys(i, cdli.get(i), mus):
            by_key[k].add(i)
    out: dict[str, list[str]] = {}
    for h in sorted(hold):
        hits = {str(x) for k in evalsets.id_museum_keys(h, cdli.get(h), mus) for x in by_key.get(k, ())} - {h}
        if hits:
            out[h] = sorted(hits)
    return out


def issues_of(r: Row, rel: Row, sel_hits: set[str], alias_kind: str | None) -> list[str]:
    out = []
    if not rel["old_target_reproduced"]:
        out.append("old target not reproduced")
    if rel.get("same_object_by_museum_key"):
        out.append("same object as a training id by museum key")
    if rel["v7_section_lines"] != r["n_lines"]:
        out.append("line count")
    elif rel["visible"] < 3:
        out.append("short")
    elif len(rel["signs"]) > MAX_TOKENS:
        out.append("long")
    if not rel["labels_equal"] and "line count" not in out:
        out.append("labels differ")
    if r["pid"] in MIXED_VIEWS:
        out.append("I-583 mixed views")
    if r["pid"] in sel_hits:
        out.append("selection")
    if alias_kind == "excluded alias":
        out.append(alias_kind)
    return out


def shared_vocab(data: Path) -> set[str]:
    """I-472's shared vocabulary, rebuilt from its mapping record (parent classes kept in the parent's order, <nl>,
    then fresh and alias rows sorted) and checked against the recorded ordered-rows digest."""
    from cuneiform.reader import shared_vocab as S
    from cuneiform.reader.vocab import Vocab
    rec = read(data.parent / SHARED_VOCAB)
    par = Vocab.load(data / "models" / EXPORT / "vocab.json")
    drop = set(rec["parent_without_row"])
    v = Vocab([*[t for t in par.itos[2:] if t != S.NL and t not in drop], S.NL, *sorted(set(rec["fresh"]) | set(rec["alias"]))])
    if S.digest(v.itos) != rec["ordered_rows_sha256"] or rec["ordered_rows_sha256"] != SHARED_DIGEST:
        raise SystemExit("shared vocabulary does not reproduce I-472_init.md's digest")
    return set(v.itos)


def inventory(data: Path) -> tuple[Row, list[Path], list[str], set[str], list[Row], list[Row], Row]:
    """The holdout inventory and its checks against the trainer's records (a difference stops: stopping rule)."""
    st = settings(data)
    dirs, periods, rows = face_rows(data, st)
    hold, how = holdout_split(data, rows, periods, st["env"].get("VAL_SPLIT_FROM", ""))
    held = [r for r in rows if r["pid"] in hold]
    trained = [r for r in rows if r["pid"] not in hold]
    xf_file = repo_files.resolve_argument(st["env"]["EXCLUDE_FACES"])
    xf = {tuple(s.split()[:2]) for s in xf_file.read_text(encoding="utf-8").splitlines() if s.strip()}
    kept = [r for r in trained if (r["pid"], r.get("face", "")) not in xf]
    inv = {"periods": how, "holdout_tablets": len(hold), "holdout_rows": len(held),
           "training_rows_after_face_drops": len(kept), "training_tablets_after_face_drops": len({r["pid"] for r in kept}),
           "trainer": trainer_records(data, hold, held)}
    print(json.dumps(inv, indent=1)[:3000], flush=True)
    t = inv["trainer"]
    if not (t["meta_val_pids_equal"] and t["pids_sha1_equal"] and t["rows_equal"] and t["scored_targets_equal_index_targets"]):
        raise SystemExit("the rebuilt holdout inventory differs from the trainer's records (stopping rule)")
    return st, dirs, periods, hold, held, trained, inv


def guard_sets(data: Path, st: Row, hold: set[str], trained: list[Row]) -> tuple[Row, Row]:
    """(the sets the per-row checks read, the holdouts' intersections after alias closure)."""
    cand = data / R2_FILE
    if hashlib.sha1(cand.read_bytes()).hexdigest() != R2_SHA1 or relativescandidate.register(cand) != R2:
        raise SystemExit("expected the pinned r2 table")
    table = idaliases.load()
    hold_c = idaliases.close(hold, table)
    sp = data.parent / STAGE_ROWS
    if sha256(sp) != STAGE_SHA256:
        raise SystemExit(f"{sp}: not F-0393's file")
    with sp.open(encoding="utf-8") as f:
        stage_ids = {json.loads(s)["pid"] for s in f}
    d6 = {str(x) for p in D6_SETS for x in evalsets.split_pids(read(repo_files.benchmark_path(f"sets/{p}_sets_v1.json")))}
    ctx = {"table": table, "r2_face": leakguard.exclusions(False, R2), "r2_text": leakguard.exclusions(True, R2),
           "excluded": set((data.parent / st["env"]["EXCLUDE_PIDS"]).read_text(encoding="utf-8").split()),
           "frozen_val": set().union(*(frozen(f) for f in FROZEN_VAL))}
    guards = {"holdout_x_parent_training_closed": sorted(hold_c & idaliases.close({r["pid"] for r in trained}, table)),
              "holdout_x_stage_training_closed": sorted(hold_c & idaliases.close(stage_ids, table)),
              "holdout_x_d6_closed": sorted(hold_c & idaliases.close(d6, table)),
              "holdout_closed_x_r2_face_exclusions": sorted(hold_c & ctx["r2_face"]),
              "holdout_closed_x_r2_text_exclusions": sorted(hold_c & ctx["r2_text"]),
              "holdout_closed_x_exclude_pids_closed": sorted(hold_c & idaliases.close(ctx["excluded"], table)),
              "stage_training_ids": len(stage_ids),
              "holdout_x_training_by_museum_key": museum_pairs(data, st, hold, {r["pid"] for r in trained} | stage_ids)}
    ctx["museum"] = guards["holdout_x_training_by_museum_key"]
    print(json.dumps({k: (v if isinstance(v, int) else len(v)) for k, v in guards.items()}), flush=True)
    if guards["holdout_x_parent_training_closed"] or guards["holdout_x_stage_training_closed"] or guards["holdout_x_d6_closed"]:
        raise SystemExit("a holdout shares an object with training or a D6 split (stopping rule)")
    return ctx, guards


def count_row(src: Row, period: str, r: Row, rel: Row, iss: list[str]) -> None:
    """Add one row's results to its period's counts; records its tokens outside the shared vocabulary in REL."""
    c, oov, vocab = src["counts"][period], src["oov"][period], src["vocab"]
    c["rows"] += 1
    c["old_target_reproduced"] += rel["old_target_reproduced"]
    c["labels_equal"] += rel["labels_equal"]
    c["old_tokens_outside_shared_vocab"] += sum(t != "<nl>" and t not in vocab for t in r["signs"])
    if "signs" in rel:
        c["signs_changed"] += rel["signs"] != r["signs"]
        c["v7_visible"] += rel["visible"]
        c["v7_signs"] += sum(t != "<nl>" for t in rel["signs"])
        miss = [t for t in rel["signs"] if t != "<nl>" and t not in vocab]
        oov.update(miss)
        c["v7_tokens_outside_shared_vocab"] += len(miss)
        if miss:
            rel["outside_shared_vocab"] = miss
            rel["outside_also_in_old_target"] = [t for t in miss if t in r["signs"]]
            c["outside_shared_vocab_also_in_old_target"] += len(rel["outside_also_in_old_target"])
    if rel.get("alias_kind"):
        c[rel["alias_kind"] + " rows"] += 1
    for i in iss:
        c[i] += 1
    c["exception" if iss else "review"] += 1


def dir_texts(folder: Path, rt: Row, ids: set[str], period: str, src: Row) -> dict[str, tuple[str, str, str]]:
    """The dir's (old, v7, route) texts, cross-checked against i541_stage.labels (a disagreement stops)."""
    import i541_stage as STG
    txt = texts_for(rt, ids, period, src["export"], src["cdli"])
    _, stg_path = STG.source(folder, src["data"])
    theirs = STG.labels(stg_path, ids, period, src["export"], src["cdli"])
    xcheck = src["xcheck"]
    for p in ids:
        xcheck["agree" if theirs[p][0] == txt[p][1] else "disagree"] += 1
    if xcheck["disagree"]:
        raise SystemExit(f"{folder.name}: router disagrees with i541_stage.labels (stopping rule)")
    return txt


def relabel_dir(folder: Path, period: str, items: list[Row], ctx: Row, src: Row) -> Row:
    """Relabel one dir's holdout rows, writing each to src["files"] (review rows, exceptions); its sources record."""
    files = src["files"]
    rt = route(folder, src["data"])
    ids = {r["pid"] for r in items}
    txt = dir_texts(folder, rt, ids, period, src)
    sel = Path(rt["train"]) / "selection.jsonl"
    sel_hits = evalsets.ebl_exclusions(jsonl(sel), ctx["r2_text"]) if sel.exists() else set()
    texts = rt["texts"]
    optso, opts7 = atf.gold_parse_options(rt["old_parse"]), atf.gold_parse_options("v7")
    cache: dict[str, tuple[Any, Any]] = {}
    for r in items:
        p = r["pid"]
        old_text, v7_text, how_routed = txt[p]
        if p not in cache:
            cache.clear()
            cache[p] = (atf.parse(old_text, p, **optso), atf.parse(v7_text, p, **opts7))
        rel = relabel_row(r, *cache[p])
        kind, alias_hits = alias_status(p, ctx["table"], ctx["excluded"], ctx["r2_face"], ctx["frozen_val"])
        if kind is not None:
            rel.update(alias_kind=kind, aliases_excluded=alias_hits)
        if p in ctx["museum"]:
            rel["same_object_by_museum_key"] = ctx["museum"][p]
        iss = issues_of(r, rel, sel_hits, kind)
        count_row(src, period, r, rel, iss)
        rec = {"pid": p, "period": period, "dir": folder.name, "file": r["file"], "face": r["face"],
               **{k: r[k] for k in ("column", "band") if k in r}, "n_lines": r["n_lines"],
               "path": r["path"], "crop_sha256": sha256(Path(r["path"])),
               "old_signs_sha256": sha256s(json.dumps(r["signs"], ensure_ascii=False)),
               "route": how_routed, "old_text_sha256": sha256s(old_text), "v7_text_sha256": sha256s(v7_text),
               **rel, "issues": iss}
        print(json.dumps(rec, ensure_ascii=False), file=files[1] if iss else files[0])
    print(folder.name, len(items), dict(src["counts"][period]), flush=True)
    return {"label_dir": rt["label_dir"], "texts": str(texts) if texts is not None else CDLI_ONLY,
            "texts_sha256": sha256(texts) if texts is not None else None, "old_parse": rt["old_parse"],
            "selection_sha256": sha256(sel) if sel.exists() else None, "holdout_rows": len(items), "holdout_tablets": len(ids)}


def run(data: Path, out: Path) -> None:
    import texts_reconvert as TR
    from cuneiform import corpus
    st, dirs, periods, hold, held, trained, inv = inventory(data)
    ctx, guards = guard_sets(data, st, hold, trained)
    src: Row = {"data": data, "vocab": shared_vocab(data), "export": TR.GR.export(),
                "cdli": {s: corpus.texts(s) for s in ("2022", "2026")}, "xcheck": Counter(),
                "counts": defaultdict(Counter), "oov": defaultdict(Counter)}
    by_dir: dict[int, list[Row]] = defaultdict(list)
    for r in held:
        by_dir[r["dir"]].append(r)
    with (out / "holdout_rows.jsonl").open("x", encoding="utf-8", newline="\n") as fk, \
            (out / "exceptions.jsonl").open("x", encoding="utf-8", newline="\n") as fx:
        src["files"] = (fk, fx)
        sources = {dirs[di].name: relabel_dir(dirs[di], periods[di], by_dir[di], ctx, src) for di in sorted(by_dir)}
    manifest = {"status": "REVIEW ONLY: no trainer index; holdout targets relabelled under v7 for internal validation",
                "parent": EXPORT, "guard": R2, "guard_sha1": R2_SHA1, "parse": {"gold_parse": "v7", "ebl_converter": "v2"},
                "inventory": inv, "guards": guards, "sources": sources,
                "router_crosscheck_vs_i541_stage": dict(src["xcheck"]), "counts": src["counts"],
                "shared_vocab_digest": SHARED_DIGEST,
                "outside_shared_vocab": {p: {"tokens": sum(c.values()), "types": len(c), "top": c.most_common(15)}
                                         for p, c in src["oov"].items()},
                "holdouts": sorted(hold),
                "files": {f.name: sha256(f) for f in sorted(out.glob("*.jsonl"))}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps({k: manifest[k] for k in ("counts", "router_crosscheck_vs_i541_stage", "outside_shared_vocab", "files")},
                     indent=1, ensure_ascii=False)[:6000])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    data = data_root.data_dir().resolve()
    out = a.out.resolve()
    if out.is_relative_to(data):
        raise SystemExit("choose a new directory outside the data tree")
    out.mkdir(parents=True)
    run(data, out)


if __name__ == "__main__":
    main()
