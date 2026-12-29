"""I-717. Verify the frozen training-only indices and reattach their original crop paths.

No pilot weights or validation examples. The seed-79 B export supplies class order.
The two ordered training indices lack paths. Bind them to the same reviewed ledgers
as I-472 before opening a crop. The loader checks each crop's digest at consumption.
"""

import hashlib
import json
from pathlib import Path

import i717_init as fresh
from cuneiform import idaliases, ondisk
from cuneiform.reader import joint_draw as joint, paired_checkpoint as pc, paired_seeds
from cuneiform.reader.vocab import Vocab
from i472_profile import PINS, checked, require

PREFLIGHT = "04b574203d0a430feca1ef6f464ea04b6681dea0d914b88ba5ab3cff17cb97cf"
SEED = 79
SPLIT = "fd133c669e723245c718b826673c46efaeca15759140e47716ca6ba157f4b87b"
REVIEW = "1417d55bf8191185a10f6a6e5dc11f72137592b959a7990350ad04daabec6006"
SUMMARY = "a6b2bf970ec66754aea462afabbfda7e82ba5a5250190b507a2412971896cd18"


def manifest(logs):
    report = json.loads(checked(logs / "openai-plan717/preflight.json", PREFLIGHT))
    epochs, init = report["epochs"], report["init"]
    require(len(epochs) == joint.EPOCHS and init["seed"] == SEED, "joint run identity")
    for e, record in enumerate(epochs, 1):
        require(record["epoch"] == e and record["draws"] == joint.ORIGINAL_DRAWS + joint.ADDED_DRAWS
                and record["min_spare_steps"] > 0, "epoch order, draws or alignment")
    sched = pc.Schedule("b", init["state_sha256"], fresh.TRAIN, tuple(r["digest"] for r in epochs),
                        tuple(r["steps"] for r in epochs))
    require(init["steps"] == sched.steps, "cycle duration")
    return report, sched


def records(path, pin):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == pin, f"changed input {path}")
        f.seek(0)
        yield from map(json.loads, f)


def reserved(data, aliases):
    split = json.loads(checked(Path("notebook/findings/records/i541_candidate_split.json"), SPLIT))
    metadata = data / "models/mp-face-46e3/meta.json"
    checked(metadata, PINS["meta.json"])
    hold = set(ondisk.ModelMeta.read(metadata).as_dict()["val_pids"])
    require(len(hold) == 2250, "original split")
    hold.update(pid for group in split.values() for pid in group)
    require(len(hold) == 2696, "joint split")
    return idaliases.close(hold | {paired_seeds.LB_HELD_OUT}, aliases)


def paths(logs, hold):
    for row in records(logs / "openai-stage541/try2/review_rows.jsonl", REVIEW):
        require(not row["issues"] and row["pid"] not in hold, "original crop")
        yield row, row["path"]
    folder = logs / "openai-crops541/full1"
    summary = json.loads(checked(folder / "summary.json", SUMMARY))
    for period, info in summary["periods"].items():
        for route, digest in info["sha256"].items():
            root = folder / period / route
            for obj in records(root / "objects.jsonl", digest):
                if obj["registry_id"] in hold:
                    continue
                require(not hold.intersection(obj["aliases"]), "reserved alias")
                for row in obj["rows"]:
                    if not row["size_drop"]:
                        yield dict(row, period=period), str((root / "faces" / row["file"]).resolve())


def bind(rows, ledger):
    for row, (source, path) in zip(rows, ledger, strict=True):
        require(all(row[key] == source[key] for key in ("pid", "period", "h", "w", "signs", "crop_sha256")),
                "training crop identity")
        row["path"] = path


def material(logs, data):
    report, sched = manifest(logs)
    vocab = Vocab.load(data / "models/mp-face-472b79/vocab.json")
    aliases = idaliases.load()
    hold = reserved(data, aliases)
    rows = []
    for part, n in (("original", joint.ORIGINAL_DRAWS), ("added", sum(joint.ADDED.values()))):
        path = data / "derived/i472_pair_s79/indices" / part / "index.jsonl"
        before = len(rows)
        for row in records(path, report["inputs"][part]):
            require(row["pid"] not in hold and 0 < len(row["signs"]) <= 400, "reserved row or cap")
            rows.append(row)
        require(len(rows) - before == n, "training partition")
    require(not hold.intersection(idaliases.close({r["pid"] for r in rows}, aliases)), "split overlap")
    require(pc.input_digest(rows, vocab) == fresh.TRAIN, "training or class order")
    bind(rows, paths(logs, hold))
    return rows, vocab, report, sched


def checked_plan(rows, report, epoch):
    require(1 <= epoch <= joint.EPOCHS, "unknown epoch")
    item = report["epochs"][epoch - 1]
    n = joint.ORIGINAL_DRAWS
    plan = joint.plan_epoch(rows[:n], rows[n:], seed=SEED, epoch=epoch)
    require(len(plan) == item["steps"] and joint.plan_digest(plan) == item["digest"], "joint plan drift")
    return plan


def setup(rows, vocab, report, device):
    expected = report["init"]
    state, actual = fresh.setup(rows, vocab, seed=SEED, steps=expected["steps"], device=device)
    require(actual == expected, "fresh initialization drift")
    return state
