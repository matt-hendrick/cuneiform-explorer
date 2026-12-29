"""I-717. Fresh joint reader. Resume only complete epochs. Select on external validation later."""

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import torch

import i472_pair as pair
import i472_validation as validation
import i713_train as checkpoints
import i717_inputs as design
from cuneiform import gpumem, valcounts
from cuneiform.paths import code_state
from cuneiform.reader import joint_draw as joint, paired_checkpoint as pc, paired_loader as pl
from i472_profile import require

OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "i717" / "joint-s79"


def identity(schedule, vocab):
    record = dict(schedule=asdict(schedule), seed=design.SEED, itos=vocab.itos, preflight=design.PREFLIGHT,
                  diagnostics=[validation.INPUTS, validation.BATCHES])
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return json.loads(json.dumps(dict(record, validation_run=digest, code_state=code_state.state())))


def train(binding, material, diagnostic, start):
    _, schedule, store = binding
    rows, vocab, report = material
    out = store.output
    out.mkdir(parents=True, exist_ok=True)
    random.seed(design.SEED)
    state = design.setup(rows, vocab, report, "cuda")
    if start:
        require(pc.restore(out / f"e{start}/state.pt", schedule, *state) == start, "wrong epoch")
    watch = gpumem.Watch(True)
    for epoch in range(start + 1, joint.EPOCHS + 1):
        checkpoints.space(out, epoch - 1, store)
        plan = design.checked_plan(rows, report, epoch)
        periods = Counter(rows[s.b]["period"] for batch in plan for s in batch.slots)
        require(periods == joint.quotas(joint.ORIGINAL, joint.ADDED, epoch), "exposure changed")
        stats = pair.train_epoch(state, pl.Requests(plan, rows, vocab, "b"), "b", epoch, watch)
        del plan
        require(stats["updates"] == schedule.counts[epoch - 1], "incomplete epoch")
        checkpoints.write_epoch(epoch, (*binding, watch), state, dict(training=stats, periods=periods), diagnostic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows, vocab, report, schedule = design.material(args.logs, args.data)
    prepared = validation.prepare(args.data.absolute(), args.logs, rows, vocab)
    pids = {r["pid"] for r in prepared[0]}
    require(len(pids) == 2250 and "BM.45939" in pids, "unexpected diagnostic population")
    split = valcounts.split_record(pids, "val", "", None, "lenient")
    store = checkpoints.EpochStore(OUTPUT, schedule.counts)
    inputs = identity(schedule, vocab)
    start = len(checkpoints.checked_epochs(OUTPUT, inputs, store))
    checkpoints.space(OUTPUT, start, store)
    print("I-717 verified", schedule.steps, "completed epochs", start, flush=True)
    if args.live:
        require(inputs["code_state"]["dirty"] is False, "uncommitted training code")
        if start < joint.EPOCHS:
            torch.cuda.set_per_process_memory_fraction(0.88)
            train((inputs, schedule, store), (rows, vocab, report), (prepared, split, vocab), start)
        results = checkpoints.checked_epochs(OUTPUT, inputs, store)
        require(len(results) == joint.EPOCHS, "missing epoch")
        pair.write(args.logs / "i717_train_results.json", results)


if __name__ == "__main__":
    main()
