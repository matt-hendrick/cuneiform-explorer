"""I-713. Four-epoch B from the I-472 parent. No exports or model selection."""

import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import torch

import i472_pair as pair
import i472_profile as probe
import i472_restart as restart
import i472_validation as validation
import i713_profile as design
from cuneiform import valcounts
from cuneiform.paths import code_state
from cuneiform.reader import paired_checkpoint as pc, paired_loader as pl
from jobs.specs import i713_train_s80 as repeat

OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "i713" / "b79-e4"
EPOCHS = len(design.COUNTS)
GIB = 1024 ** 3


@dataclass(frozen=True)
class EpochStore:
    """Bind checkpoint checks to the approved job root and exact step counts."""

    output: Path
    counts: tuple[int, ...]


def epoch_store(seed):
    if seed == design.SEED:
        return EpochStore(OUTPUT, design.COUNTS)
    probe.require(seed == repeat.design.SEED, "unknown training seed")
    return EpochStore(OUTPUT.with_name("b80-e4"), repeat.design.COUNTS)


def schedule_for(head, seed):
    store = epoch_store(seed)
    plans = design.HASHES if seed == design.SEED else repeat.design.HASHES
    return pc.Schedule("b", head, pair.TRAIN + validation.INPUTS + validation.BATCHES, plans, store.counts)


def identity(schedule, vocab, seed, code):
    probe.require(schedule == schedule_for(schedule.head, seed), "seed and schedule disagree")
    run = hashlib.sha256(json.dumps(asdict(schedule), sort_keys=True).encode()).hexdigest()
    inputs = dict(parent="mp-face-46e3", seed=seed, schedule=asdict(schedule), itos=vocab.itos,
                  validation_run=run, code_state=code)
    if seed == repeat.design.SEED:
        inputs.update(control=repeat.design.CONTROL_SHA256, profile_sha256=repeat.PROBE_SHA)
    return json.loads(json.dumps(inputs))


def safe_path(out, store=None):
    target = store.output if store else OUTPUT
    probe.require(out.is_absolute() and out == target and out.resolve() == out, "invalid training output")
    for p in (out, *out.parents):
        probe.require(not p.is_symlink() and not p.is_junction(), "linked training output")
    if out.exists():
        for p in out.rglob("*"):
            probe.require(not p.is_symlink() and not p.is_junction(), "linked checkpoint")
            probe.require(p.is_dir() or p.stat().st_nlink == 1, "shared file")


def checkpoint_space(out, done, store=None):
    safe_path(out, store)
    budget = 0.5 * ((len(store.counts) if store else EPOCHS) - done) + 0.4
    free = shutil.disk_usage(out.anchor).free / GIB
    probe.require(free >= 50 + budget, f"D: staging reserve: {free:.2f} GiB free, need {50 + budget:.1f}")


def space(out, done, store=None):
    # Checkout pressure may delay the next epoch but must never discard a completed one.
    checkpoint_space(out, done, store)
    free = shutil.disk_usage(Path.cwd().anchor).free / GIB
    probe.require(free >= 15, f"checkout reserve: {free:.2f} GiB free, need 15")


def digests(folder):
    result = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p != folder / "hashes.json":
            with p.open("rb") as f:
                result[p.relative_to(folder).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def checked_epochs(out, inputs, store=None):
    steps = store.counts if store else design.COUNTS
    safe_path(out, store)
    if not out.exists():
        return []
    names = {p.name for p in out.iterdir()}
    probe.require(len(names) <= len(steps) and names == {f"e{i+1}" for i in range(len(names))}, "unexpected checkpoint")
    results = []
    prior = {}
    for epoch in range(1, len(names) + 1):
        folder = out / f"e{epoch}"
        hashes = json.loads((folder / "hashes.json").read_bytes())
        probe.require("state.pt" in hashes and digests(folder) == hashes, "checkpoint files changed")
        probe.require(json.loads((folder / "inputs.json").read_bytes()) == inputs, "training identity changed")
        expected = {"gold.parquet", *(f"ep{i}.parquet" for i in range(1, epoch + 1))}
        probe.require(all(f"{valcounts.DECODES}/{name}" in hashes for name in expected), "missing diagnostic decode")
        probe.require(all(hashes.get(key) == value for key, value in prior.items()), "changed epoch history")
        prior = {k: v for k, v in hashes.items() if k.startswith(("epoch", f"{valcounts.DECODES}/"))}
        counts = json.loads((folder / valcounts.FILE).read_bytes())
        probe.require(counts["run"] == inputs["validation_run"] and counts["finished"] == (epoch == len(steps)),
                      "validation identity")
        probe.require(set(counts["epochs"]) == {str(i+1) for i in range(epoch)}, "missing diagnostics")
        report = json.loads((folder / f"epoch{epoch}.json").read_bytes())
        probe.require(report["training"]["updates"] == steps[epoch - 1], "truncated epoch")
        results.append(report)
    return results


def rehearsal(parent, init, rows, plan, binding):
    inputs, schedule = binding
    seed = inputs["seed"]
    # Compress only the save boundary. Keep the seed's full OneCycle length.
    trial = replace(schedule, counts=(12, sum(schedule.counts[:2]) - 12, *schedule.counts[2:]))
    requests = [pl.Requests(part, rows, init.vocab, "b") for part in (plan[:12], plan[12:16])]
    with tempfile.TemporaryDirectory(dir=epoch_store(seed).output.parent) as tmp:
        replay = restart.trial(parent, init, requests, (trial, seed), Path(tmp) / "state.pt")
    probe.require(trial.steps == schedule.steps and replay["exact"], "restart drift")
    # The first loss precedes any optimizer update and should match the corresponding I-472 pilot.
    first = replay["timing"]["history"][0][0]
    expected = {79: 1.0465692281723022, 80: 2.2232136726379395}
    probe.require(math.isclose(first, expected[seed], rel_tol=1e-5), f"initial B{seed} loss drift")
    steps = [entry[1] for entry in replay["observed"]["history"]]
    probe.require(steps == [13, 14, 15, 16], "restart step drift")
    print("restart matched", replay["reserved"], flush=True)


def save_epoch(epoch, binding, state, training, diagnostic):
    store = epoch_store(binding[0]["seed"])
    write_epoch(epoch, (*binding, store, None), state, training, diagnostic)


def write_epoch(epoch, binding, state, training, diagnostic):
    inputs, schedule, store, watch = binding
    out = store.output if store else OUTPUT
    epochs = len(store.counts) if store else EPOCHS
    checkpoint_space(out, epoch - 1, store)
    # An interrupted write leaves only a private sibling, never a committed epoch.
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}-pending{epoch}-", dir=out.parent))
    pair.write(stage / "inputs.json", inputs)
    if epoch > 1:
        prev = out / f"e{epoch - 1}"
        shutil.copytree(prev / valcounts.DECODES, stage / valcounts.DECODES)
        shutil.copyfile(prev / valcounts.FILE, stage / valcounts.FILE)
        for i in range(1, epoch):
            shutil.copyfile(prev / f"epoch{i}.json", stage / f"epoch{i}.json")
    prepared, split, vocab = diagnostic
    rec = valcounts.Recorder(stage, split, vocab.itos, (epoch - 1, inputs["validation_run"]), epochs)
    if watch is not None:
        watch.before_val(epoch)
    metrics = validation.evaluate(state[0], prepared, vocab, rec, epoch)
    if watch is not None:
        watch.end_epoch(epoch)
        metrics["gpu_memory"] = watch.epochs[epoch]
    tabs = rec.rec["epochs"][str(epoch)]
    probe.require(len(tabs) == 2250 and "BM.45939" in tabs, "unexpected diagnostic population")
    clean = [v for k, v in tabs.items() if k != "BM.45939"]
    metrics["ser_without_BM45939"] = sum(v[0] for v in clean) / sum(v[1] for v in clean)
    pair.write(stage / f"epoch{epoch}.json", dict(training, diagnostic=metrics))
    checkpoint_space(out, epoch - 1, store)
    pc.save(stage / "state.pt", schedule, *state)
    pair.write(stage / "hashes.json", digests(stage))
    stage.rename(out / f"e{epoch}")
    print(epoch, training, metrics, flush=True)


def train(parent, init, data, binding, start):
    inputs, schedule = binding
    seed = inputs["seed"]
    store = epoch_store(seed)
    rows, plans, prepared = data
    out = store.output
    out.mkdir(parents=True, exist_ok=True)
    if not start:
        rehearsal(parent, init, rows, plans[0], binding)
    random.seed(seed)
    state = probe.setup(parent, init, total=schedule.steps, seed=seed)
    if start:
        probe.require(pc.restore(out / f"e{start}/state.pt", schedule, *state) == start, "wrong epoch")
    split = valcounts.split_record({r["pid"] for r in prepared[0]}, "val", "", None, "lenient")
    for epoch in range(start + 1, len(store.counts) + 1):
        space(out, epoch - 1, store)
        plan = plans[epoch - 1]
        periods = Counter(rows[s.b]["period"] for batch in plan for s in batch.slots)
        requests = pl.Requests(plan, rows, init.vocab, "b")
        stats = pair.train_epoch(state, requests, "b", epoch)
        probe.require(stats["updates"] == store.counts[epoch - 1], "incomplete epoch")
        save_epoch(epoch, binding, state, dict(training=stats, periods=periods), (prepared, split, init.vocab))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--seed", type=int, choices=(design.SEED, repeat.design.SEED), default=design.SEED)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parent = args.data.absolute() / "models/mp-face-46e3"
    store = epoch_store(args.seed)
    if args.seed == repeat.design.SEED:
        repeat.check_profile(args.logs)
        design.check_repeat_files(parent)
    init, tables = probe.material(args.logs, parent)
    rows = tables[400]
    probe.require(pc.input_digest(rows, init.vocab) == pair.TRAIN, "training data drift")
    prepared = validation.prepare(args.data.absolute(), args.logs, rows, init.vocab)
    pids = {r["pid"] for r in prepared[0]}
    probe.require(len(pids) == 2250 and "BM.45939" in pids, "unexpected diagnostic population")
    plans = [design.checked_plan(rows, epoch, args.seed) for epoch in range(1, len(store.counts) + 1)]
    schedule = schedule_for(init.recipe["state_sha256"], args.seed)
    inputs = identity(schedule, init.vocab, args.seed, code_state.state())
    start = len(checked_epochs(store.output, inputs, store))
    space(store.output, start, store)
    print("checked", schedule, "completed epochs", start, flush=True)
    if args.live:
        probe.require(inputs["code_state"]["dirty"] is False, "uncommitted training code")
        if start < len(store.counts):
            torch.cuda.set_per_process_memory_fraction(0.88)
            train(parent, init, (rows, plans, prepared), (inputs, schedule), start)
        results = checked_epochs(store.output, inputs, store)
        probe.require(len(results) == len(store.counts), "missing epoch")
        tag = "" if args.seed == design.SEED else f"_s{args.seed}"
        pair.write(args.logs / f"i713_train{tag}_results.json", results)


if __name__ == "__main__":
    main()
