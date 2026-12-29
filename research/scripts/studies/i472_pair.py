"""I-472 matched two-epoch screen from mp-face-46e3. No selection or test reads."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import torch

import i472_profile as profile
import i472_validation as validation
from cuneiform.reader import paired_seeds as seeds
from cuneiform import valcounts
from cuneiform.paths import code_state
from cuneiform.reader import paired_checkpoint as pc
from cuneiform.reader import paired_draw as draw
from cuneiform.reader import paired_loader as pl

TRAIN = "9c3a2e064d88e367d5319214bbb49ca04ee53423429de2f1ea23bf41ed3bc84a"


def plans_for(rows, seed=79):
    plans = []
    for epoch in (1, 2):
        plan = draw.plan_epoch(rows[:95392], rows[95392:], seed=seed, epoch=epoch)
        digest = hashlib.sha256()
        for b in plan:
            item = [b.height, b.width, [[s.a, s.b, str(s.seed), s.size_a, s.size_b] for s in b.slots]]
            digest.update((json.dumps(item, separators=(",", ":")) + "\n").encode())
        seeds.check_epoch(seed, epoch, len(plan), digest.hexdigest())
        plans.append(plan)
    return plans


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf8")
    tmp.replace(path)


def recorder(out, split, vocab, start, identity):
    """Reject incomplete diagnostics before Recorder can clear or truncate earlier files."""
    if start:
        old = json.loads((out / valcounts.FILE).read_bytes())
        profile.require(old["run"] == identity, "validation belongs to another pilot")
        dec = out / valcounts.DECODES
        profile.require((dec / "gold.parquet").is_file(), "missing gold")
        for epoch in range(1, start + 1):
            profile.require(str(epoch) in old["epochs"] and (dec / f"ep{epoch}.parquet").is_file(), "missing epoch")
    return valcounts.Recorder(out, split, vocab.itos, (start, identity), 2)


def train_epoch(state, requests, arm, epoch, watch=None):
    start = time.monotonic()
    total = 0.0
    first = None
    i = 0
    for i, (x, sizes, targets) in enumerate(pl.loader(requests, workers=4, pin_memory=True), 1):
        loss = profile.step(*state, (x, sizes, [t.tolist() for t in targets]))
        if watch is not None:
            watch.step(x.shape, i)
        if i == 1:
            first = loss
        total += loss
        if i == 1 or i % 250 == 0:
            note = [watch.note()] if watch is not None else []
            print(arm, epoch, i, len(requests), round(total / i, 6), round(time.monotonic() - start, 2), *note, flush=True)
    profile.require(first is not None and i == len(requests), "incomplete epoch")
    return dict(loss=total / i, first=first, updates=i, seconds=time.monotonic() - start)


def run(out, initialization, datasets, arm, seed=79):
    parent, init = initialization
    plans, rows, prepared = datasets
    out.mkdir(parents=True, exist_ok=True)
    path = out / "state.pt"
    binding = TRAIN + validation.INPUTS + validation.BATCHES
    schedule = pc.Schedule(
        arm, init.recipe["state_sha256"], binding, seeds.HASHES[seed], tuple(map(len, plans))
    )
    random.seed(seed)
    state = profile.setup(parent, init, total=schedule.steps, seed=seed)
    start = pc.restore(path, schedule, *state) if path.exists() else 0
    split = valcounts.split_record({r["pid"] for r in prepared[0]}, "val", "", None, "lenient")
    identity = hashlib.sha256(json.dumps(asdict(schedule), sort_keys=True).encode()).hexdigest()
    rec = recorder(out, split, init.vocab, start, identity)
    inputs = dict(
        parent=parent.name,
        seed=seed,
        schedule=asdict(schedule),
        itos=init.vocab.itos,
        validation_run=identity,
        code_state=code_state.state(),
    )
    manifest = out / "inputs.json"
    if start:
        profile.require(json.loads(manifest.read_bytes()) == json.loads(json.dumps(inputs)), "pilot provenance changed")
    else:
        write(manifest, inputs)
    for epoch, plan in enumerate(plans, 1):
        report = out / f"epoch{epoch}.json"
        if epoch <= start:
            profile.require(report.exists(), "missing pilot report")
            continue
        requests = pl.Requests(plan, rows, init.vocab, arm)
        periods = Counter(rows[getattr(s, arm)]["period"] for b in plan for s in b.slots)
        stats = train_epoch(state, requests, arm, epoch)
        metrics = validation.evaluate(state[0], prepared, init.vocab, rec, epoch)
        tabs = rec.rec["epochs"][str(epoch)]
        profile.require(len(tabs) == 2250 and "BM.45939" in tabs, "unexpected diagnostic population")
        clean = [v for k, v in tabs.items() if k != "BM.45939"]
        metrics["ser_without_BM45939"] = sum(v[0] for v in clean) / sum(v[1] for v in clean)
        write(report, dict(training=stats, periods=periods, diagnostic=metrics))
        pc.save(path, schedule, *state)
        print(arm, epoch, stats, periods, metrics, flush=True)
    return [json.loads((out / f"epoch{i}.json").read_bytes()) for i in (1, 2)]


def shared_first(batch):
    return all(s.a == s.b and s.size_a == s.size_b for s in batch.slots)


def check_start(parent, init, plans, rows, seed):
    """Probe identical inputs on disposable models before mixed-first training."""
    common = next(b for b in plans[0] if shared_first(b))
    losses = []
    for arm in ("a", "b"):
        random.seed(seed)
        state = profile.setup(parent, init, total=sum(map(len, plans)) + 50, seed=seed)
        request = next(iter(pl.Requests([common], rows, init.vocab, arm)))
        x, sizes, targets = pl.Scheduled()[request]
        losses.append(profile.step(*state, (x, sizes, [t.tolist() for t in targets])))
        del state
    profile.require(losses[0] == losses[1], "common probe initial loss")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--seed", type=int, choices=tuple(seeds.HASHES), default=79)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.live:
        torch.cuda.set_per_process_memory_fraction(0.88)
    data = args.data.absolute()
    parent = data / "models/mp-face-46e3"
    init, tables = profile.material(args.logs, parent)
    rows = tables[400]
    profile.require(pc.input_digest(rows, init.vocab) == TRAIN, "training order or labels changed")
    prepared = validation.prepare(data, args.logs, rows, init.vocab)
    profile.require("BM.45939" in {r["pid"] for r in prepared[0]}, "missing diagnostic exception")
    plans = plans_for(rows, args.seed)
    print("validated", len(rows), len(prepared[0]), list(map(len, plans)), flush=True)
    if args.live:
        root = data / f"derived/i472_pair_s{args.seed}"
        if args.seed != 79:
            check_start(parent, init, plans, rows, args.seed)
        results = {a: run(root / a, (parent, init), (plans, rows, prepared), a, args.seed) for a in ("a", "b")}
        if shared_first(plans[0][0]):
            profile.require(results["a"][0]["training"]["first"] == results["b"][0]["training"]["first"], "initial loss")
        write(root / "result.json", results)


if __name__ == "__main__":
    main()
