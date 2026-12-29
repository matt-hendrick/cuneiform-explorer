"""Export only the final I-713 B checkpoint, after a verified four-epoch run.

Supply SHA-256 of the completed runner verdict and of the concatenated e1..e4
hashes.json bytes. The latter must be recorded at completion, before export.
Default B79. Use --seed 80 only after pinning the repeat training revision.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import i472_export as pilot
import i713_train as train
from cuneiform import ondisk, valcounts
from cuneiform.reader import paired_checkpoint as pc

TRAIN_COMMIT = "6ba0645c0c2751cf810aa4307f08263dffd1c12b"
REPEAT_COMMIT = ""  # Pin the actual clean i713_train_s80 revision after profile review.
EPOCHS = range(1, 5)
MODEL = "mp-face-713b79e4"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def manifests(root, epochs=EPOCHS):
    h = hashlib.sha256()
    for n in epochs:
        h.update((root / f"e{n}/hashes.json").read_bytes())
    return h.hexdigest()


def verdict(path, expected, *, card="I-713", commit=TRAIN_COMMIT, epochs=4):
    job = card.lower().replace("-", "") + "_train"
    return checked_verdict(path, expected, (card, job), commit, epochs)


def checked_verdict(path, expected, identity, commit, epochs):
    card, job = identity
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "training verdict changed")
    result = ondisk.LibraryVerdict.loads(raw).as_dict()
    require(
        result["card"] == card and result["job"] == job
        and result["spec"] == f"jobs/specs/{job}.py"
        and result["verdict"] == "TRAINED - NEEDS VALIDATION"
        and len(result["epochs"]) == epochs, "unexpected training result",
    )
    code = result["code_state"]
    require(
        result["commit"] == code["commit"] == commit
        and code["changed"] == [] and code["dirty"] is False and code["diff_sha1"] is None, "wrong training revision",
    )
    return result


def training_result(logs, expected, seed):
    if seed == 79:
        return verdict(logs / "i713_train.verdict.json", expected)
    require(seed == 80 and re.fullmatch("[0-9a-f]{40}", REPEAT_COMMIT), "unapproved B80 training revision")
    train.repeat.check_profile(logs)
    result = checked_verdict(logs / "i713_train_s80.verdict.json", expected, ("I-713", "i713_train_s80"),
                             REPEAT_COMMIT, 4)
    require(result["seed"] == seed and result["control"] == train.repeat.design.CONTROL_SHA256
            and result["profile_sha256"] == train.repeat.PROBE_SHA, "wrong B80 training inputs")
    return result


def history(root, schedule, vocab, pids, result):
    seed = 80 if result["job"] == "i713_train_s80" else 79
    inputs = train.identity(schedule, vocab, seed, result["code_state"])
    reports = train.checked_epochs(root, inputs, train.epoch_store(seed))
    require(len(reports) == 4 and reports == result["epochs"], "epoch reports disagree with verdict")
    extra = [] if seed == 79 else ["--seed", str(seed)]
    return dict(
        code_state=result["code_state"], **diagnostics(root, vocab, pids, reports), seed=seed, original_n=95392,
        recipe=dict(script="i713_train.py", argv=["logs", "data", *extra, "--live"],
                    env={"GOLD_PARSE": "v7", "OMP_NUM_THREADS": "1"}, arm="b"),
    )


def diagnostics(root, vocab, pids, reports):
    ser, seconds, previous = {}, {}, {}
    for n, report in enumerate(reports, 1):
        counts = valcounts.read(root / f"e{n}")
        epochs = counts["epochs"]
        tabs = epochs[str(n)]
        require(counts["vocab_sha1"] == valcounts.vocab_sha1(vocab.itos)
                and counts["split"] == valcounts.split_record(pids, "val", "", None, "lenient")
                and set(tabs) == pids and all(epochs[k] == v for k, v in previous.items()), "diagnostic drift")
        previous = epochs
        denom = sum(t[1] for t in tabs.values())
        require(denom > 0, "empty diagnostic")
        ser[str(n)] = sum(t[0] for t in tabs.values()) / denom
        seconds[str(n)] = report["training"]["seconds"]
        require(ser[str(n)] == report["diagnostic"]["ser"] and math.isfinite(seconds[str(n)])
                and seconds[str(n)] > 0, "wrong diagnostic or time")
    return dict(epoch_ser=ser, epoch_train_s=seconds, kept_ser=ser[str(len(reports))], val_pids=sorted(pids))


def checkpoint(path, schedule, parent, init, rows):
    require(schedule.arm == "b" and any(schedule.plans == d.HASHES and schedule.counts == d.COUNTS
                                        for d in (train.design, train.repeat.design)), "wrong B schedule")
    return pilot.final_state(path, parent, init, rows, schedule)


def check_destination(dest):
    require(not dest.is_symlink() and not dest.is_junction(), "linked export")
    if dest.exists():
        files = {"meta.json", "vocab.json", "arch.json", "face.pt"}
        require({f.name for f in dest.iterdir()} == files, "incomplete or unexpected export")
        require(all(f.is_file() and not f.is_symlink() for f in dest.iterdir()), "linked artifact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--seed", type=int, choices=(79, 80), default=79)
    parser.add_argument("--verdict-sha", required=True)
    parser.add_argument("--manifests-sha", required=True)
    export(parser.parse_args())


def export(args):
    result = training_result(args.logs, args.verdict_sha, args.seed)
    store = train.epoch_store(args.seed)
    root = store.output
    train.safe_path(root, store)
    require(manifests(root) == args.manifests_sha, "checkpoint manifests changed")
    data = args.data.absolute()
    parent = data / "models/mp-face-46e3"
    if args.seed == 80:
        train.design.check_repeat_files(parent)
    init, tables = train.probe.material(args.logs, parent)
    rows = tables[400]
    require(pc.input_digest(rows, init.vocab) == train.pair.TRAIN, "wrong training inputs")
    checks, _ = train.validation.prepare(data, args.logs, rows, init.vocab)
    schedule = train.schedule_for(init.recipe["state_sha256"], args.seed)
    metadata = history(root, schedule, init.vocab, {r["pid"] for r in checks}, result)
    metadata.update(training_verdict_sha256=args.verdict_sha, epoch_manifests_sha256=args.manifests_sha)
    if args.seed == 80:
        metadata.update(control_sha256=result["control"], profile_sha256=result["profile_sha256"])
    state_path = root / "e4/state.pt"
    metadata["training_state_sha256"] = json.loads((root / "e4/hashes.json").read_bytes())["state.pt"]
    state = checkpoint(state_path, schedule, parent, init, rows)
    require(manifests(root) == args.manifests_sha, "checkpoint manifests changed")
    model = MODEL if args.seed == 79 else "mp-face-713b80e4"
    paths = (state_path, data / "models" / model, parent, data / f"derived/i713_b{args.seed}_e4/indices")
    check_destination(paths[1])
    for p in (paths[3].parent, paths[3], *paths[3].rglob("*")):
        require(not p.is_symlink() and not p.is_junction(), "linked export index")
    pilot.save_model(paths, init, rows, (schedule, state), metadata)


if __name__ == "__main__":
    main()
