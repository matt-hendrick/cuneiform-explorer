# strict-ok: unreached run by hand (manifests, counts): I-541's v7 photo manifests and candidate relatives measurement
"""I-541 after D6 (the card's note of 2026-12-14): isolated photo manifests with source provenance for the guarded
v7 training pools of lb, oakk, ed3, oa and ach, and the counts a candidate frozen_relatives v6 would give I-472 and
I-631. Nothing here is in force: no guard, label, recipe or frozen file changes; frozen_relatives stays v5.

manifests OUT  per period, from new_pairs' pool (data/derived/i300/pool_<p>.json), OUT/manifests/<p>.jsonl: every
               candidate's photo options in fetch order (new_pairs_fetch.fetch_one: the first one had wins; CDLI main
               photo GET as served, or eBL's API photo downscaled to 2,400 px, each with a provenance sidecar), the
               isolated path it would be fetched to (OUT/photos/<p>/<id>.jpg; nothing is fetched here), and its labels:
               the gold's source and the versions it was written under (CDLI snapshot, or the eBL export id and the
               converter), each verified by rewriting it from the source (a mismatch stops: rule 4), with its visible
               signs under the production labels (gold parse v5, converter v1) and under the joint v7 labels (gold parse
               v7 over converter v2's text). Also OUT/texts/pool_<p>_v1.jsonl (the golds as the pool holds them) and
               pool_<p>_v2.jsonl (converter v2's text where it differs) with sidecars, for the candidate's pool.
relatives      (by hand) CDLI_SNAPSHOT=2026 scripts/data/build_guard_tables.py relatives --gold-parse v4
               OUT/frozen_relatives_v6_candidate.json --version v6-candidate-i541 --face-dirs <frozen_relatives_v5's
               pool.face_dirs> --lm-texts <v5's pool.lm_texts> data/derived/i541_d6/lm/<p>_lm_texts.jsonl
               OUT/texts/pool_<p>_v1.jsonl OUT/texts/pool_<p>_v2.jsonl (OUT first: --lm-texts takes every later word;
               ~1 h, < 1 GB)
counts OUT     OUT/counts.json: per period, what the candidate (beside v5 in force) would leave out of the pools and
               the LM texts, what it flags, what neither measured; and per split (pool, val, test) the eligible tablets
               and signs for I-472 and I-631 without and with the candidate.

fetch OUT [P ...]  the manifests' photos (all five periods, or those named) into their isolated paths, each option in
               order through new_pairs_fetch.get_option (I-300's access rules: <= RATE request starts a second over 2
               threads, CDLI as served, eBL downscaled, a provenance sidecar each); per period
               OUT/photos/<p>/fetch_log.jsonl: per candidate the photo had (source, URL, path, SHA-1, bytes) or none,
               and every failed option's reason. Resumable. Photos only: crops need the GPU detector.

usage: i541_v7_candidates.py manifests OUT | counts OUT | fetch OUT [P ...]"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable

    import requests

    from cuneiform.ebl_cdli_photo_pool import Rate

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "data"))
from cuneiform import atf as A  # noqa: E402
from cuneiform.paths import data_root as DR  # noqa: E402

PERIODS = ("lb", "oakk", "ed3", "oa", "ach")
CANDIDATE = "frozen_relatives_v6_candidate.json"
CANDIDATE_VERSION = "v6-candidate-i541"
V7 = {"gold_parse": "v7", "ebl_converter": "v2"}             # the joint v7 labels (I-549 converter v2 + gold parse v7)
PRODUCTION = {"gold_parse": A.GOLD_PARSE, "ebl_converter": A.EBL_CONVERTER}
# D6's seven seeds reported apart (F-0329): 5 the same object as eBL DETR images, 2 in faces_nb_new300_vf1
SEEDS_APART = {"P304968": "eBL DETR object", "P304981": "eBL DETR object", "P291467": "eBL DETR object",
               "P291463": "eBL DETR object", "P304980": "eBL DETR object",
               "P293095": "faces_nb_new300_vf1 (W's lineage)", "P304918": "faces_nb_new300_vf1 (W's lineage)"}
# what with_candidate.clean_tablets assumes a fresh v7 arm trains on; clean_tablets_any drops that assumption
ARM_INPUTS = ("the kept new pool tablets, the kept D6 LM texts and every face dir in the candidate's pool (v5's 40, "
              "not only W's lineage); a flagged relative in the CDLI corpus, na_lm_texts or ebl_photos_nb/lm_texts "
              "counts only in clean_tablets_any, so use that if an arm's sign LM reads those corpora")


def data() -> Path:
    return DR.data_dir()


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def jdump(obj: object, f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def pool(p: str) -> dict[str, Any]:
    f = data() / "derived" / "i300" / f"pool_{p}.json"
    if not f.is_file():
        sys.exit(f"{f} missing (new_pairs.py pool --period {p}; rule 4)")
    return json.loads(f.read_text(encoding="utf-8"))


def signs(atf: str, parse: str) -> list[str]:
    """Visible gold signs, an unread x left out, under gold parse PARSE (sealedguard.gold_signs' rule)."""
    return [x.sign for x in A.parse(atf, **A.gold_parse_options(parse)).signs() if x.visible and x.reading != "x"]


def faces(atf: str) -> int:
    """Surfaces with at least one visible sign (period_sets_freeze.faces_of): an upper bound on face rows."""
    return len({ln.surface for ln in A.parse(atf).lines if any(x.visible and x.reading != "x" for x in ln.signs)})


# ---- manifests ---------------------------------------------------------------------------------------------------------
def ebl_atf(ids: set[str]) -> dict[str, str]:
    import new_pairs as NP
    return NP.ebl_export(ids)[1]


def cdli_atf(ids: set[str]) -> dict[str, Any]:
    import new_pairs as NP
    return NP.corpus_slice(ids)[0]


def label(c: dict[str, Any], ebl: dict[str, str], cdli: dict[str, Any], parse: str) -> tuple[dict[str, Any], str]:
    """The label record of candidate C, its source re-read and rewritten: the gold must be the source's text under the
    recorded converter (eBL) or the recorded snapshot's ATF (CDLI); PARSE: the gold parse the pool was written under.
    Also the gold converter v2 writes."""
    rec: dict[str, Any]
    g, src = c["gold"], c["gold_source"]
    if src.startswith("eBL ATF of "):
        eid, conv = src.split()[3], src.rsplit("converter ", 1)[1].rstrip(")")
        raw = ebl.get(eid)
        if raw is None or A.ebl_to_cdli(raw, conv) != g:
            raise SystemExit(f"{c['registry_id']}: gold is not {eid}'s export text under converter {conv} (rule 4)")
        v2 = A.ebl_to_cdli(raw, V7["ebl_converter"])
        rec = {"source": "eBL export", "of": eid, "ebl_converter": conv, "export_atf_sha1": sha1(raw)}
    elif src.startswith("CDLI ATF ("):
        snap = src[len("CDLI ATF ("):-1]
        pid = c["P"]
        if cdli.get(snap, {}).get(pid) != g:
            raise SystemExit(f"{c['registry_id']}: gold is not CDLI {snap}'s ATF of {pid} (rule 4)")
        v2 = g
        rec = {"source": "CDLI ATF", "of": pid, "cdli_snapshot": snap, "ebl_converter": A.NO_EBL}
    else:
        raise SystemExit(f"{c['registry_id']}: unknown gold source {src!r} (rule 4)")
    s5, s7 = signs(g, PRODUCTION["gold_parse"]), signs(v2, V7["gold_parse"])
    return {**rec, "verified": True, "gold_sha1": sha1(g), "gold_parse_pool": parse,
            "production": {**PRODUCTION, "visible_signs": len(s5), "faces_with_signs": faces(g)},
            "v7": {**V7, "text_differs": v2 != g, "gold_v2_sha1": sha1(v2), "visible_signs": len(s7),
                   "signs_differ": s5 != s7}}, v2


def photo_rows(c: dict[str, Any], p: str) -> list[dict[str, Any]]:
    """C's photo options in fetch order, with source, URL and the isolated path each would be fetched to."""
    import ebl_photos as EP
    out = []
    for k, o in enumerate(c["photos"]):
        if o["kind"] == "cdli main":
            row = {"source": "CDLI", "route": "cdli main photo GET, as served", "url": o["url"],
                   "confirmed_by_registry": bool(o.get("confirmed"))}
        elif o["kind"] == "ebl api":
            row = {"source": "eBL (Electronic Babylonian Library)", "route": "eBL API photo, downscaled to "
                   f"{EP.MAX_SIDE} px (ebl_photos.get_photo)", "url": "/".join((EP.API, "fragments",
                                                                         urllib.parse.quote(o["of"]), "photo"))}
        elif o["kind"] == "local":
            f = data() / o["path"]
            row = {"source": "local copy", "route": "hard link", "local_path": f"data/{o['path']}", "exists":
                   f.is_file()}
        else:
            raise SystemExit(f"{c['registry_id']}: unknown photo kind {o['kind']!r} (rule 4)")
        out.append({"order": k + 1, "kind": o["kind"], "of": o["of"], **row,
                    "isolated_path": f"photos/{p}/{o['of']}.jpg"})
    return out


def export_files() -> list[dict[str, Any]]:
    """The eBL export files the eBL golds were checked against: name, size and modification time."""
    import time
    return [{"file": f"data/ext/ebl_api/{f.name}", "bytes": f.stat().st_size,
             "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))}
            for f in sorted((data() / "ext" / "ebl_api").glob("retrieve_all_*.json"))]


def manifests(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"note": "I-541 isolated photo manifests (nothing fetched; nothing in force)",
                               "production_labels": PRODUCTION, "v7_labels": V7,
                               "fetch_route": "new_pairs_fetch.fetch_one: options in order, the first one had wins "
                               "(a held photo first); CDLI GET as served, eBL API downscaled; a .prov.json each",
                               "build_labels": "new_pairs.py build clears GOLD_PARSE: its sets carry the production "
                               "labels (gold parse v5, converter v1); since I-541 a set GOLD_PARSE stops it. A v7 set: "
                               "texts_reconvert.py --to v2, then build_face_dataset.py GOLD_PARSE=v7",
                               "ebl_export_files": export_files(),
                               "ebl_export_note": "new_pairs.ebl_export reads these in order, a later file's text "
                               "winning; each eBL row keeps the sha1 of the text it was checked against",
                               "cdli_note": "CDLI rows name the snapshot whose ATF the gold matched (cdli_snapshot); "
                               "the snapshot keeps no per-text revision", "periods": {}}
    for p in PERIODS:
        d = pool(p)
        if (d["gold_parse"], d["ebl_converter"]) != (PRODUCTION["gold_parse"], PRODUCTION["ebl_converter"]):
            raise SystemExit(f"pool_{p}: written under {d['gold_parse']} / {d['ebl_converter']}, not production")
        cs = d["candidates"]
        eids = {c["gold_source"].split()[3] for c in cs if c["gold_source"].startswith("eBL ATF of ")}
        ebl = ebl_atf(eids)
        cdli = cdli_atf({c["P"] for c in cs if c["P"]})
        rows, v1_texts, v2_texts = [], [], []
        n: Counter[str] = Counter()
        for c in cs:
            lab, v2 = label(c, ebl, cdli, d["gold_parse"])
            ph = photo_rows(c, p)
            rows.append({"period": p, "registry_id": c["registry_id"], "P": c["P"], "ebl_ids": c["ebl_ids"],
                         "links": c["links"], "museum_no": c["museum_no"], "designation": c["designation"],
                         "provenience": c["provenience"], "genre": c["genre"], "cdli_period": c["cdli_period"],
                         "photos": ph, "photo_first": ph[0]["of"], "label": lab})
            v1_texts.append({"pid": lab["of"], "atf": c["gold"]})
            if lab["v7"]["text_differs"]:
                v2_texts.append({"pid": lab["of"], "atf": v2})
            n[f"route {ph[0]['kind']}"] += 1
            n[f"gold {lab['source']}" + (f" {lab['cdli_snapshot']}" if "cdli_snapshot" in lab else "")] += 1
            n["fallback photo"] += len(ph) > 1
            n["v2 text differs"] += lab["v7"]["text_differs"]
            n["v7 signs differ"] += lab["v7"]["signs_differ"]
            n["signs_production"] += lab["production"]["visible_signs"]
            n["signs_v7"] += lab["v7"]["visible_signs"]
            n["faces_with_signs"] += lab["production"]["faces_with_signs"]
        f = out / "manifests" / f"{p}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
        (out / "texts").mkdir(parents=True, exist_ok=True)
        src = f"I-541 candidate pool texts of {p} (data/derived/i300/pool_{p}.json; scripts/studies/i541_v7_candidates.py)"
        has_ebl = n["gold eBL export"] > 0                      # an all-CDLI period's texts went through no converter
        A.write_texts(out / "texts" / f"pool_{p}_v1.jsonl", v1_texts, source=src + ", as pooled",
                      converter=PRODUCTION["ebl_converter"] if has_ebl else A.NO_EBL)
        A.write_texts(out / "texts" / f"pool_{p}_v2.jsonl", v2_texts, source=src + ", converter v2 where it differs",
                      converter=V7["ebl_converter"] if has_ebl else A.NO_EBL)
        summary["periods"][p] = {"candidates": len(cs), "pool_file_sha1": hashlib.sha1(
            (data() / "derived" / "i300" / f"pool_{p}.json").read_bytes()).hexdigest(), "pool_date": d["date"],
            **dict(n)}
        print(p, len(cs), dict(n), flush=True)
    jdump(summary, out / "manifests" / "summary.json")


# ---- counts ------------------------------------------------------------------------------------------------------------
def table_maps(doc: dict[str, Any], confirmed: dict[str, dict[str, str]]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """({record: the evaluation tablets it is out of training for}, {record: the tablets it is a flagged relative of})
    of a relatives DOC (v5's classes: same_object, near_verbatim; with the confirmed same-object records)."""
    out: dict[str, set[str]] = defaultdict(set)
    for key in ("same_object", "near_verbatim"):
        for t, v in doc[key].items():
            for q in v:
                out[q].add(t)
    for t, v in confirmed.items():
        for q in v:
            out[q].add(t)
    fl: dict[str, set[str]] = defaultdict(set)
    for t, v in doc["flagged"].items():
        for q in v:
            fl[q].add(t)
    return dict(out), dict(fl)


def effect(inputs: dict[str, set[str]], out: dict[str, set[str]], fl: dict[str, set[str]], pool_ids: set[str],
           close: Callable[[set[str]], set[str]]) -> dict[str, Any]:
    """Over INPUTS ({input: its ids}): those a table leaves out (an id among OUT's records), those it flags (stay), and
    those its pool never measured (no id, alias-closed, in POOL_IDS)."""
    removed, flagged, unmeasured = {}, {}, []
    for k, ids in inputs.items():
        hit = sorted({t for q in ids for t in out.get(q, ())})
        if hit:
            removed[k] = hit
        f = sorted({t for q in ids for t in fl.get(q, ())})
        if f:
            flagged[k] = f
        if not ids & pool_ids and not close(ids) & pool_ids:
            unmeasured.append(k)
    return {"removed": removed, "flagged": flagged, "unmeasured": sorted(unmeasured)}


class Tables(NamedTuple):
    """What counts() compares: the two tables' (out-of-training, flagged) maps and pools, the guard in force, the alias
    closure and each evaluation tablet's set codes."""
    maps: dict[str, tuple[dict[str, set[str]], dict[str, set[str]]]]
    pools: dict[str, set[str]]
    guard: set[str]
    close: Callable[[set[str]], set[str]]
    set_of: dict[str, set[str]]
    cand: dict[str, Any]                 # the candidate table
    v5: dict[str, Any]                   # the table in force
    pool_dirs: set[str]                  # the ids of every face dir in the candidate's pool (v5's 40), alias-closed


def input_row(ins: dict[str, set[str]], tb: Tables) -> dict[str, Any]:
    """INS ({input: its ids}): what the guard in force and each table remove, flag and never measured."""
    row: dict[str, Any] = {"inputs": len(ins), "guard_in_force_removes": sum(bool(v & tb.guard) for v in ins.values())}
    for tab in ("v5", "candidate"):
        e = effect(ins, *tb.maps[tab], tb.pools[tab], tb.close)
        row[tab] = {"removed": len(e["removed"]), "flagged": len(e["flagged"]), "unmeasured": len(e["unmeasured"]),
                    "removed_by_set": dict(Counter(c for ts in e["removed"].values() for t in ts
                                                   for c in tb.set_of.get(t, ("(not in a frozen set)",)))),
                    "removed_ids": e["removed"] if tab == "candidate" else None,
                    "unmeasured_examples": e["unmeasured"][:5]}
    return row


def sizes(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {"tablets": len(rows), "faces_with_signs": sum(r["label"]["production"]["faces_with_signs"] for r in rows),
            "signs_production": sum(r["label"]["production"]["visible_signs"] for r in rows),
            "signs_v7": sum(r["label"]["v7"]["visible_signs"] for r in rows)}


def split_row(doc: dict[str, Any], split: str, tb: Tables, new_inputs: set[str]) -> dict[str, Any]:
    """A frozen split's tablets and signs (production and v7), the seeds reported apart, and its clean subset in a
    fresh arm (ARM_INPUTS): a tablet with a flagged relative among the new inputs or any pool face dir is out of it.
    clean_tablets_any: the stricter count, a tablet with a flagged relative anywhere (the CDLI corpus and every LM
    text included) out of it."""
    unclean = {t: set(v) for t, v in tb.cand["flagged"].items()}
    pool_dirs, v5 = tb.pool_dirs, tb.v5
    ids = list(doc[split])
    v7c = {q: len(signs(doc.get("gold_ebl_v2", {}).get(q) or doc["gold"][q], "v7")) for q in ids}
    s5 = {q: len(doc["gold_signs"][q]) for q in ids}
    apart = sorted(q for q in ids if q in SEEDS_APART)
    dirty = sorted(q for q in ids if unclean.get(q, set()) & new_inputs)
    dirty_w = sorted(q for q in ids if unclean.get(q, set()) & pool_dirs)
    in_v5 = [q for q in ids if q in set(v5["same_object"]) | set(v5["flagged"]) | set(v5["near_verbatim"])]
    rest = [q for q in ids if q not in apart]
    clean = [q for q in rest if q not in dirty and q not in dirty_w]
    clean_any = [q for q in rest if q not in unclean]
    return {"tablets": len(ids), "signs_production": sum(s5.values()), "signs_v7": sum(v7c.values()),
            "seeds_apart": apart,
            "without_candidate": {"eligible_tablets": len(rest), "eligible_signs_production": sum(s5[q] for q in rest),
                                  "eligible_signs_v7": sum(v7c[q] for q in rest),
                                  "clean_subset": "unknown: frozen_relatives v5 predates these sets "
                                  f"({len(in_v5)} of {len(ids)} tablets carry a v5 entry)"},
            "with_candidate": {"eligible_tablets": len(rest), "clean_tablets": len(clean),
                               "clean_signs_production": sum(s5[q] for q in clean),
                               "clean_signs_v7": sum(v7c[q] for q in clean), "unclean_by_new_inputs": dirty,
                               "unclean_by_pool_face_dirs": dirty_w,
                               "with_flagged_relatives": sum(q in unclean for q in ids),
                               "clean_tablets_any": len(clean_any),
                               "clean_signs_production_any": sum(s5[q] for q in clean_any),
                               "clean_signs_v7_any": sum(v7c[q] for q in clean_any)}}


def manifest(out: Path, p: str) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in (out / "manifests" / f"{p}.jsonl").read_text(encoding="utf-8").splitlines()]


def period_row(out: Path, p: str, tb: Tables) -> dict[str, Any]:
    from cuneiform import evalsets as E, latesets as LS
    man = manifest(out, p)
    inputs = {r["registry_id"]: tb.close({r["registry_id"], *r["links"], *r["ebl_ids"], *(o["of"] for o in r["photos"])}
                                         - {None, ""}) for r in man}
    sel = [json.loads(ln) for ln in (data() / "derived" / "i541_d6" / "lm" / f"{p}_lm_selection.jsonl")
           .read_text(encoding="utf-8").splitlines() if ln.strip()]
    lm = {s["id"]: tb.close({s["id"], *([s["cdli"]] if s.get("cdli") else [])}) for s in sel}
    lm_kept = {k: v for k, v in lm.items() if not v & tb.guard}     # what an LM build keeps under the guard in force
    row = {name: input_row(ins, tb) for name, ins in (("pool", inputs), ("lm_texts", lm),
                                                       ("lm_texts_after_guard", lm_kept))}
    gone = set(effect(inputs, *tb.maps["candidate"], tb.pools["candidate"], tb.close)["removed"])
    gone_lm = set(effect(lm_kept, *tb.maps["candidate"], tb.pools["candidate"], tb.close)["removed"])
    guard_hit = {k for k, v in inputs.items() if v & tb.guard}
    kept = [r for r in man if r["registry_id"] not in guard_hit | gone]
    row["pool_eligible"] = {"without_candidate": sizes([r for r in man if r["registry_id"] not in guard_hit]),
                            "with_candidate": sizes(kept)}
    # a fresh build leaves out every out-of-training record and another evaluation tablet never trains: what makes a
    # tablet unclean in a fresh arm is a flagged relative among its inputs (ARM_INPUTS: the pool face dirs, the new pools and
    # LM texts kept above)
    new_inputs = set().union(*(inputs[r["registry_id"]] for r in kept),
                             *(v for k, v in lm_kept.items() if k not in gone_lm))
    doc = LS.period_set_doc(E.bench, p)
    for split in ("val", "test"):
        row[split] = split_row(doc, split, tb, new_inputs)
    return row


def original_five(out: Path, tb: Tables) -> dict[str, Any]:
    """Evaluation tablets of every set whose records the new pools hold, under each table (I-472 scores the original
    five apart)."""
    new_ids: set[str] = set()
    for p in PERIODS:
        for r in manifest(out, p):
            new_ids |= {r["registry_id"], *r["links"], *r["ebl_ids"]}
    new_ids = tb.close(new_ids)
    old: dict[str, Any] = {}
    for tab in ("v5", "candidate"):
        out_m, fl_m = tb.maps[tab]
        o = {t for q in new_ids for t in out_m.get(q, ())}
        f = {t for q in new_ids for t in fl_m.get(q, ())}
        old[tab] = {"eval_tablets_with_out_of_training_records_in_new_pools": len(o),
                    "eval_tablets_with_flagged_relatives_in_new_pools": len(f),
                    "by_set_flagged": dict(Counter(c for t in f for c in tb.set_of.get(t, ("(none)",))))}
    return old


def candidate_record(cand_f: Path, cand: dict[str, Any]) -> dict[str, Any]:
    refs = cand.get("references", {})
    return {"file": cand_f.name, "version": cand["version"], "sha1": hashlib.sha1(cand_f.read_bytes()).hexdigest(),
            "pool": {k: v for k, v in cand["pool"].items() if k != "variant_texts"},
            "gold_parse_read": cand.get("gold_parse"), "references": refs.get("version"),
            "missing_references": len(refs.get("missing", [])), "short_references": refs.get("short"),
            "eval_ids_sha1": cand["eval_ids_sha1"]}


def counts(out: Path) -> None:
    from cuneiform import evalsets as E, idaliases as I, leakguard as LG, sealedsets as SS
    cand_f = out / CANDIDATE
    if not cand_f.is_file():
        sys.exit(f"{cand_f} missing (build it: the docstring's 'relatives')")
    cand = json.loads(cand_f.read_text(encoding="utf-8"))
    if cand.get("version") != CANDIDATE_VERSION:
        sys.exit(f"{cand_f}: version {cand.get('version')!r}, not {CANDIDATE_VERSION!r}")
    v5 = SS.relatives_file(E.bench, "v5")
    confirmed = SS.confirmed_same_object(E.bench)
    table = I.load()
    set_of: dict[str, set[str]] = {}                             # evaluation tablet -> its set codes
    for code, _role, ids, _src in E.frozen_sets():
        for q in ids:
            set_of.setdefault(q, set()).add(code)
    tb = Tables({"v5": table_maps(v5, confirmed), "candidate": table_maps(cand, confirmed)},
                {"v5": set(SS.pool_ids(E.bench, "v5")),
                 "candidate": set((out / cand["pool"]["ids_file"]).read_text(encoding="utf-8").split())},
                LG.exclusions(text=False), lambda ids: I.close(ids, table), set_of, cand, v5,
                I.close(set().union(*(E.dir_pids(data() / d)[0] for d in cand["pool"]["face_dirs"])), table))
    rep: dict[str, Any] = {"candidate": candidate_record(cand_f, cand), "in_force": SS.stamp(E.bench),
                           "clean_subset_assumes": ARM_INPUTS,
                           "periods": {p: period_row(out, p, tb) for p in PERIODS},
                           "original_five_vs_new_pools": original_five(out, tb)}
    jdump(rep, out / "counts.json")
    (out / "SOURCE.txt").write_text(
        "I-541 (2026-12-14), after D6: candidate inputs for I-472's v7 arms. NOTHING HERE IS IN FORCE: frozen_relatives "
        f"stays {SS.relatives_version()} ({rep['in_force']}); adopting a v6 is the owner's decision. Written by "
        "scripts/studies/i541_v7_candidates.py, whose docstring gives each file and the replay (manifests, the "
        f"build_guard_tables relatives command, counts). {CANDIDATE}: version {cand['version']}, gold parse read "
        f"{cand.get('gold_parse')}, references {rep['candidate']['references']}, distinct texts per id, pool = "
        "frozen_relatives v5's face dirs and LM texts + the D6 LM texts (data/derived/i541_d6/lm) + texts/*. "
        f"Labels: production {PRODUCTION}, joint v7 {V7}.\n", encoding="utf-8", newline="\n")
    for p, r in rep["periods"].items():
        print(p, json.dumps({k: r[k] for k in ("pool_eligible",)}), flush=True)
    print(f"-> {out / 'counts.json'}")


FETCH_KINDS = ("cdli main", "ebl api")      # what the manifests hold; another kind stops (rule 4)


def fetch_row(S: requests.Session, rate: Rate, out: Path, r: dict[str, Any]) -> dict[str, Any]:
    """One manifest row R's photo at its isolated path under OUT: its options in order (new_pairs_fetch.get_option,
    the access rules of I-300's fetch), a photo already held winning (a resumed run). The log row: the photo had (its
    id, kind, source, URL, path, SHA-1, bytes) or none, and every failed option's reason."""
    import time
    import new_pairs_fetch as NPF
    opts = r["photos"]
    bad = [o["kind"] for o in opts if o["kind"] not in FETCH_KINDS]
    if bad:
        raise SystemExit(f"{r['registry_id']}: photo kinds {bad} are not fetched here (rule 4)")
    c = {"gold_source": r["label"]["source"], "card": "I-541"}
    whys: list[str] = []
    had = next((o for o in opts if (out / o["isolated_path"]).exists()), None)
    held = had is not None
    if had is None:
        for o in opts:
            fp = out / o["isolated_path"]
            w = NPF.get_option(S, rate, o, fp, c)
            if w is None:
                had = o
                break
            whys.append(f"{o['kind']} {o['of']}: {w}")
    row: dict[str, Any] = {"registry_id": r["registry_id"], "period": r["period"], "failures": whys,
                           "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if had is not None:
        fp = out / had["isolated_path"]
        b = fp.read_bytes()
        row.update(had=had["of"], kind=had["kind"], source=had["source"], url=had["url"], path=had["isolated_path"],
                   sha1=hashlib.sha1(b).hexdigest(), bytes=len(b), held_before=held)
    else:
        row["had"] = None
    return row


def fetch(out: Path, periods: list[str]) -> None:
    """The manifests' photos into their isolated paths (OUT/photos/<p>/<id>.jpg, each with a provenance sidecar), at
    most new_pairs_fetch.RATE request starts a second over 2 threads; OUT/photos/<p>/fetch_log.jsonl gets one row per
    candidate as it finishes (the last row of an id is its answer; a rerun resumes, keeping the photos held)."""
    import requests
    import new_pairs_fetch as NPF
    from collect_ebl_cdliphoto import Rate
    net = (Rate(NPF.RATE), requests.Session())
    for p in periods:
        fetch_period(net, out, p)


def fetch_period(net: tuple[Any, Any], out: Path, p: str) -> None:
    """fetch()'s work for period P; NET: (the shared rate limit, the HTTP session)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import new_pairs_fetch as NPF
    rate, S = net
    rows = manifest(out, p)
    d = out / "photos" / p
    d.mkdir(parents=True, exist_ok=True)
    lock, tally = threading.Lock(), Counter()
    with open(d / "fetch_log.jsonl", "a", encoding="utf-8", newline="\n") as log:

        def one(r: dict[str, Any]) -> None:
            row = fetch_row(S, rate, out, r)
            with lock:
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                tally["had" if row["had"] else "failed"] += 1
                if row["had"]:
                    tally[f"via {row['kind']}"] += 1
                if sum(tally[k] for k in ("had", "failed")) % 100 == 0:
                    print(f"{p}: {dict(tally)} of {len(rows)}", flush=True)
        print(f"{p}: {len(rows)} candidates, photos at <= {NPF.RATE}/s over 2 threads", flush=True)
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(one, rows))
    print(f"{p}: done {dict(tally)} of {len(rows)} -> {d / 'fetch_log.jsonl'}", flush=True)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("manifests", "counts") and len(sys.argv) == 3:
        {"manifests": manifests, "counts": counts}[cmd](Path(sys.argv[2]))
    elif cmd == "fetch" and len(sys.argv) >= 3:
        bad = [p for p in sys.argv[3:] if p not in PERIODS]
        if bad:
            sys.exit(f"fetch: unknown periods {bad}; one of {PERIODS}")
        fetch(Path(sys.argv[2]), sys.argv[3:] or list(PERIODS))
    else:
        sys.exit(__doc__.rsplit("usage:", 1)[1].strip())


if __name__ == "__main__":
    main()
