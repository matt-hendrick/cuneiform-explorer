# strict-ok: unreached run by hand (CPU study): I-472's shared vocabulary, row mapping and pre-pilot input comparison
"""I-472 (F-0339; owner 2026-12-14): one output vocabulary and parent row mapping for the pilot pair, the v7 labels'
loss against the parent, and the owner's pre-pilot comparison (training crops by period, identical output rows,
realized padding). Nothing is trained, launched, guarded or written outside OUT; the library is
cuneiform.reader.shared_vocab.

Parent: I-454's ordinary control mp-face-46 at epoch 3 (face_ep3.pt, the weights hash data/derived/i454/progress.json
recorded; its vocabulary is fixed when training starts). Arm A: mp-face-46's exact training rows (batch_memory.
training_rows under the job's recorded settings; the rows' hash checked against i454_replay's pin). Arm B: A plus the
I-541 v7 candidate pools (data/derived/i541_v7_candidates: converter v2's text where it differs, read under gold parse
v7, each label checked against its manifest), one row per surface with visible signs (no photo is fetched, so no
crop exists; the builder may cut columns or bands, so neither the row count nor the long faces' signs, dropped here
and counted, are final). A's rows were built under v5 or older; the v7 scenario rewrites each of their
tokens as a reader's class read under v7 (shared_vocab.read_as), which v7 rules entry and emend cannot be applied to
from a sign name: the real v7 rebuild of the five periods' sets (I-541, F-0345) replaces this before any pilot.

OUT/init (the parent's weights with the mapped head) is a dry run, marked NOT_FOR_LAUNCH: it copies live epoch
weights of a run with no meta.json (no export, unknown lineage to evalsets.model_lineage) and the v7 scenario's
token-rewritten A rows. A pilot rebuilds it from the verified export on the arms' actual rows.

usage: CUNEIFORM_DATA=<data> CUDA_VISIBLE_DEVICES=-1 uv run python scripts/studies/i472_vocab.py OUT [--epochs N]"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "recog")]
import torch  # noqa: E402

from cuneiform import atf as A  # noqa: E402
from cuneiform import facetarget as FT  # noqa: E402
from cuneiform import ondisk_files as ODF  # noqa: E402
from cuneiform.facefilter import MAX_TOKENS  # noqa: E402
from cuneiform.paths import data_root  # noqa: E402
from cuneiform.reader import face_ctc as F  # noqa: E402
from cuneiform.reader import shared_vocab as S  # noqa: E402
from cuneiform.reader.vocab import Vocab  # noqa: E402

PARENT = "mp-face-46"
PARENT_EPOCH = 3
PARENT_PARSE = "v5"            # the scorer's parse the parent's targets were held under (I-524; sets built v0-v5)
V7 = "v7"
NEW = ("oakk", "ed3", "oa", "lb", "ach")
NEIGHBOUR = {"oakk": "ur3", "ed3": "ur3", "oa": "ob", "lb": "nb", "ach": "nb"}   # I-472_pilot.md step 3
FRESH_SEED = 472
BM: Any = None                 # batch_memory and i454_replay, loaded by job_env once the job's environment is set
R: Any = None


def job_env(data: Path) -> None:
    """The parent job's recorded environment (data/derived/i454/progress.json) set in os.environ, its paths made
    absolute (the job ran from the main checkout's root), then batch_memory and i454_replay loaded: train_face reads
    MAX_CELLS, TRAIN_WORKERS and BATCH_SHAPE when it is imported."""
    global BM, R
    import os
    st = json.loads((data / "derived" / "i454" / "progress.json").read_bytes())["settings"][PARENT]
    p, m = st["env"]["VAL_SPLIT_FROM"].split(":", 1)
    os.environ.update({**st["env"], "EXCLUDE_PIDS": str(data / "derived" / "i454" / "exclude.txt"),
                       "VAL_SPLIT_FROM": f"{p}:{data.parent / m}"})
    import batch_memory
    import i454_replay
    BM, R = batch_memory, i454_replay


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parent(data: Path) -> tuple[Vocab, dict[str, torch.Tensor], dict[str, Any]]:
    """The parent's vocabulary and epoch weights, checked against the job's record (rule 4)."""
    d = data / "models" / PARENT
    prog = json.loads((data / "derived" / "i454" / "progress.json").read_bytes())
    ck = prog["checkpoints"][PARENT]
    f = d / f"face_ep{PARENT_EPOCH}.pt"
    got = sha256(f)
    if ck["epoch"] != PARENT_EPOCH or got != ck["weights"]:
        sys.exit(f"{f}: SHA-256 {got} / epoch {ck['epoch']}, not the job's recorded epoch {PARENT_EPOCH} weights")
    v = Vocab.load(d / "vocab.json")
    sd = torch.load(f, map_location="cpu")
    if sd["fc.weight"].shape[0] != len(v):
        sys.exit(f"{f}: {sd['fc.weight'].shape[0]} output rows, vocab.json {len(v)}")
    return v, sd, {"model": PARENT, "epoch": PARENT_EPOCH, "weights_sha256": got, "settings": prog["settings"][PARENT],
                   "vocab_sha256": S.digest(v.itos[2:]), "meta_json": (d / "meta.json").exists(),
                   "arch": ODF.ModelArch.of(d)}


def arm_a(data: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """mp-face-46's training rows, as batch_memory replays them, with i454_replay's row pin checked."""
    dirs = [data.parent / s for s in settings["argv"][1].split(",")]
    import os
    env = dict(os.environ)                                         # job_env's
    R.check("exclusions", (data / "derived" / "i454" / "exclude.txt").read_bytes())
    d = BM.training_rows(dirs, env)
    base = data_root.data_dir().resolve().parent
    tr = [{**r, "path": str(base / r["path"])} for r in d["tr"]]
    R.check("tr", json.dumps(tr, sort_keys=True).encode())
    return {**d, "tr": tr}


def d6_overlap(tr: list[S.Row]) -> dict[str, int]:
    """Per D6 period: the parent's training tablets among its frozen val and test ids, both closed under the id
    aliases (idaliases.close): the parent's own lineage, as it starts from ImageNet with no ancestor."""
    from cuneiform import evalsets, idaliases
    from cuneiform.paths import repo_files
    table = idaliases.load()
    trained = idaliases.close({r["pid"] for r in tr}, table)
    out = {}
    for p in NEW:
        d = json.loads(repo_files.benchmark_path(f"sets/{p}_sets_v1.json").read_text(encoding="utf-8"))
        out[p] = len(idaliases.close(evalsets.split_pids(d), table) & trained)
    return out


def new_rows(data: Path) -> tuple[list[S.Row], dict[str, dict[str, int]]]:
    """B's added rows: per candidate tablet, converter v2's text (where it differs) read under v7, one row per surface
    with visible signs (facetarget.face_target), each label checked against its manifest; rows over MAX_TOKENS are
    left out as train_face's row filter leaves them (counted)."""
    base = data / "derived" / "i541_v7_candidates"
    rows: list[S.Row] = []
    n: dict[str, dict[str, int]] = {}
    for p in NEW:
        v1 = {r["pid"]: r["atf"] for r in jsonl(base / "texts" / f"pool_{p}_v1.jsonl")}
        v2 = {r["pid"]: r["atf"] for r in jsonl(base / "texts" / f"pool_{p}_v2.jsonl")}
        c = n.setdefault(p, {"tablets": 0, "faces": 0, "long_faces": 0, "signs_v7": 0, "long_face_signs": 0})
        for m in jsonl(base / "manifests" / f"{p}.jsonl"):
            rows += tablet_rows(p, m, v2.get(m["label"]["of"], v1[m["label"]["of"]]), c)
    return rows, n


def jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f]


def tablet_rows(p: str, m: dict[str, Any], atf: str, c: dict[str, int]) -> list[S.Row]:
    """Manifest row M's face rows from its v7 text ATF (checked against the manifest's hash and visible-sign count),
    counted into C."""
    lab = m["label"]
    if hashlib.sha1(atf.encode()).hexdigest() != lab["v7"]["gold_v2_sha1"]:
        sys.exit(f"{p} {lab['of']}: text is not the manifest's v7 gold (rule 4)")
    by: dict[str, list[Any]] = {}
    for line in A.parse(atf, **A.gold_parse_options(V7)).lines:
        by.setdefault(line.surface, []).append(line)
    out, nvis = [], 0
    c["tablets"] += 1
    for surf, gl in by.items():
        seq, k, _ = FT.face_target(gl)
        nvis += k
        if k and len(seq) > MAX_TOKENS:
            c["long_faces"] += 1; c["long_face_signs"] += k
        elif k:
            c["faces"] += 1; c["signs_v7"] += k
            out.append({"path": f"{p}:{m['registry_id']}:{surf}", "pid": m["registry_id"], "period": p, "signs": seq})
    if nvis != lab["v7"]["visible_signs"]:
        sys.exit(f"{p} {lab['of']}: {nvis} visible v7 signs, the manifest {lab['v7']['visible_signs']}")
    return out


def rewrite_v7(rows: list[S.Row]) -> tuple[list[S.Row], dict[str, dict[str, int]]]:
    """ROWS with each token rewritten as a reader's class read under v7 (shared_vocab.read_as; the module doc's
    caveat: rules entry and emend need the reading, not the sign name), and per period the tokens renamed or split and
    the rows the rewrite takes past MAX_TOKENS (kept here; a v7 rebuild's row filter drops them)."""
    memo: dict[str, tuple[str, ...]] = {}
    out, n = [], {}
    for r in rows:
        seq = [s for t in r["signs"] for s in memo.setdefault(t, S.read_as(t, V7))]
        c = n.setdefault(r["period"], {"tokens_renamed": 0, "rows_over_max_tokens": 0})
        c["tokens_renamed"] += sum(memo[t] != (t,) for t in r["signs"])
        c["rows_over_max_tokens"] += len(seq) > MAX_TOKENS >= len(r["signs"])
        out.append({**r, "signs": seq})
    return out, n


def loss(rows: list[S.Row], par: Vocab, shared: Vocab, src: list[tuple[str, list[int]]]) -> dict[str, Any]:
    """Per period: signs (no <nl>), those whose literal name the parent lacks, of them the ones whose row starts from
    an alias, from a fresh row, or that are <unk>; the distinct signs the parent lacks; faces with a fresh or unknown
    token."""
    kind = {shared.itos[i]: k for i, (k, _) in enumerate(src)}
    out: dict[str, Any] = {}
    for r in rows:
        s = out.setdefault(r["period"], {"signs": 0, "missing_literal": 0, "alias": 0, "fresh": 0, "unknown": 0,
                                         "parent_class_now_unknown": 0, "faces": 0, "faces_fresh_or_unknown": 0,
                                         "absent": Counter()})
        s["faces"] += 1
        hit = False
        for t in r["signs"]:
            if t == S.NL:
                continue
            s["signs"] += 1
            k = kind.get(t, "unknown")
            if k == "unknown" and t in par.stoi:
                s["parent_class_now_unknown"] += 1
            if t in par.stoi:
                continue
            s["missing_literal"] += 1; s["absent"][t] += 1
            s[k] += 1
            hit |= k in ("fresh", "unknown")
        s["faces_fresh_or_unknown"] += hit
    for s in out.values():
        a = s.pop("absent")
        s["absent_signs"] = len(a)
        s["absent_signs_3plus"] = sum(c >= 3 for c in a.values())
        s["top_absent"] = a.most_common(8)
    return out


def scenario(name: str, a: list[S.Row], b_new: list[S.Row], par: Vocab, alias: dict[str, list[str]]) -> dict[str, Any]:
    arms = {"A": a, "B": a + b_new}
    pool = S.pooled_rows(arms)
    shared = Vocab(S.shared_tokens(par.itos[2:], (r["signs"] for r in pool)))
    src = S.row_sources(shared, par, alias)
    why = S.arm_problem(shared, arms)
    if why is not None:
        sys.exit(f"{name}: {why}")
    stock = {k: len(F.train_vocab(list(v), par)) for k, v in arms.items()}
    return {"shared": shared, "src": src,
            "out": {"rows": len(shared), "stock_train_vocab_rows": stock, "identical_rows_both_arms": True,
                    "mapping": S.record(shared, par, src, FRESH_SEED),
                    "unknown_by_period": S.unknown_tokens(pool, shared),
                    "loss_by_period": loss(pool, par, shared, src)}}


def derived_init(out: Path, sd: dict[str, torch.Tensor], shared: Vocab,
                 src: list[tuple[str, list[int]]], arch: dict[str, Any]) -> dict[str, Any]:
    """OUT/init: the parent's weights with the mapped head and the shared vocab.json, loaded strictly into FaceCTC;
    every exact row checked equal to its parent row."""
    w, b = sd["fc.weight"], sd["fc.bias"]
    hw, hb = S.mapped_head(src, w, b, S.fresh_head(w.shape[1], len(shared), FRESH_SEED))
    for i, (k, rows) in enumerate(src):
        if k == "exact" and not (torch.equal(hw[i], w[rows[0]]) and hb[i] == b[rows[0]]):
            sys.exit(f"row {i} {shared.itos[i]}: not the parent's row {rows[0]}")
    new = {**sd, "fc.weight": hw, "fc.bias": hb}
    net = F.FaceCTC(len(shared), encoder=arch["encoder"], **{k: v for k, v in arch.items() if k != "encoder"})
    net.load_state_dict(new, strict=True)
    d = out / "init"; d.mkdir(parents=True, exist_ok=True)
    torch.save(new, d / "face.pt"); shared.save(d / "vocab.json")
    ODF.ModelArch.write(d / "arch.json", arch)
    (d / "NOT_FOR_LAUNCH").write_text("I-472 dry run (scripts/studies/i472_vocab.py docstring): live epoch weights, no "
                                      "export or lineage, token-rewritten arm A rows\n", encoding="utf-8")
    head = hashlib.sha256(hw.numpy().tobytes() + hb.numpy().tobytes()).hexdigest()
    return {"dir": str(d), "head_sha256": head, "vocab_sha256": S.digest(shared.itos[2:]),
            "loads_strict": True, "exact_rows_equal_parent": True}


def crops_and_padding(d: dict[str, Any], new_n: dict[str, dict[str, int]], n_vocab: int, epochs: int,
                      settings: dict[str, Any]) -> dict[str, Any]:
    """A's training faces, tablets and draws per period, its realized padding over EPOCHS replayed epochs (the
    epoch hashes checked against i454_replay's pins); B's candidate faces and a projected plan (each new period at
    its neighbour's draws per face, all ten scaled to A's image total: I-472_pilot.md step 3)."""
    tr = d["tr"]
    plan, _ = BM.period_plan(tr, d)
    nb, eps = BM.replay(tr, epochs, int(settings["env"]["TRAIN_SEED"]), n_vocab, "cnxt",
                        {"encoder_size": settings["env"]["ENCODER_SIZE"]}, plan, workers=int(settings["env"]["TRAIN_WORKERS"]))
    for i, ep in enumerate(eps, 1):
        R.check(f"epoch{i}", json.dumps(ep).encode())
    faces = Counter(r["period"] for r in tr)
    tablets = {p: len({r["pid"] for r in tr if r["period"] == p}) for p in faces}
    per_face = {p: plan[p] / faces[p] for p in plan}
    raw = {**{p: float(k) for p, k in plan.items()}, **{p: new_n[p]["faces"] * per_face[NEIGHBOUR[p]] for p in NEW}}
    scale = sum(plan.values()) / sum(raw.values())
    return {"steps_per_epoch": nb, "epochs_replayed": epochs,
            "A": {p: {"faces": faces[p], "tablets": tablets[p], "draws_per_epoch": plan[p]} for p in plan},
            # the parent's own epochs (its 1,224-row init draws): an arm at another vocabulary size draws other batches
            "parent_epoch_padding": BM.padding_by_period(eps, [r["period"] for r in tr]),
            "B_new_candidates": new_n, "B_crops_existing": 0,
            "B_projected_draws": {p: round(k * scale) for p, k in raw.items()},
            "B_original_share_kept": scale}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--epochs", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(1)
    data = data_root.data_dir()
    a.out.mkdir(parents=True, exist_ok=True)
    job_env(data)
    par, sd, prec = parent(data)
    d = arm_a(data, prec["settings"])
    b_new, new_n = new_rows(data)
    alias = S.aliases(par.itos[2:], PARENT_PARSE, V7)
    a_v7, renamed = rewrite_v7(d["tr"])
    v7 = scenario("v7", a_v7, b_new, par, alias)
    built = scenario("as built", d["tr"], b_new, par, alias)
    entry_old = {o for olds in S.entry_renames(PARENT_PARSE, V7).values() for o in olds}
    entry_reach = Counter(r["period"] for r in d["tr"] for t in r["signs"] if t in entry_old)
    prec["d6_val_test_tablets_trained"] = d6_overlap(d["tr"])
    res = {"parent": prec, "aliases": alias, "v7": v7["out"], "as_built": built["out"],
           "A_v7_rewrite": renamed,
           # every token of a sign some v7 entry rename takes one reading from: an upper bound on A's entry renames
           "entry_rule_upper_bound_A_tokens": dict(entry_reach),
           "init": derived_init(a.out, sd, v7["shared"], v7["src"], prec["arch"]),
           "crops_padding": crops_and_padding(d, new_n, len(par), a.epochs, prec["settings"])}
    (a.out / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("v7", "crops_padding")}, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
