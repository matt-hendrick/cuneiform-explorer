"""I-713. Probe the two new B epochs with real training crops, retaining no weights."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import torch

import i472_bands
import i472_pair as pair
import i472_profile as probe
from cuneiform.reader import joint_draw, paired_checkpoint as pc, paired_draw as draw, paired_seeds as seeds
from cuneiform.reader.vocab import Vocab

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jobs.specs import i713_profile_s80 as repeat  # noqa: E402

SEED = 79
COUNTS = seeds.COUNTS[SEED] + (40194, 40114)
HASHES = seeds.HASHES[SEED] + (
    "1519e1bacbede9b7bb6e88ce806efcd4174199c38029e4efbb8fe124195109a4",
    "b9becd6b82bb19b067d2bee06566f766366a5b9e808046fb97bbb17a6a312c86",
)


def checked_plan(rows, epoch, seed=SEED):
    """Preserve the pilot's virtual A padding, including on the B-only continuation experiment."""
    probe.require(seed in (SEED, repeat.SEED), "unknown seed")
    counts, hashes = (COUNTS, HASHES) if seed == SEED else (repeat.COUNTS, repeat.HASHES)
    probe.require(1 <= epoch <= len(counts), "unknown epoch")
    plan = draw.plan_epoch(rows[:95392], rows[95392:], seed=seed, epoch=epoch)
    probe.require((len(plan), joint_draw.plan_digest(plan)) == (counts[epoch - 1], hashes[epoch - 1]),
                  f"draw drift {epoch}")
    return plan


def as_record(batch):
    slots = [[s.a, s.b, str(s.seed), list(s.size_a), list(s.size_b)] for s in batch.slots]
    return [batch.height, batch.width, slots]


def check_repeat_files(parent):
    """Bind the control and its parent using streaming hashes, without loading a checkpoint."""
    control = parent.with_name("mp-face-472b80")
    for folder in (parent, control):
        hashes = {}
        for name in probe.PINS:
            with (folder / name).open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if folder == parent:
            probe.require(hashes == probe.PINS, "changed 46e3")
        else:
            digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            probe.require(digest == repeat.CONTROL_SHA256, "changed B80 control")
    return control


def repeat_preflight(parent, control):
    """Replay the four CPU schedules from the exact exported B80 training inventory."""
    root = parent.parent.parent / "derived/i472_pair_s80/indices"
    rows = []
    for part in ("original", "added"):
        folder = root / part
        probe.require(not i472_bands.record(folder, apply=False), "missing band provenance")
        with (folder / "index.jsonl").open("rb") as stream:
            rows.extend(map(json.loads, stream))
    vocab = Vocab.load(control / "vocab.json")
    probe.require(pc.input_digest(rows, vocab) == pair.TRAIN, "training order or labels changed")
    for epoch in range(1, 5):
        plan = checked_plan(rows, epoch, repeat.SEED)
        if epoch in repeat.STRESS:
            _, _, indices = probe.sample([as_record(b) for b in plan], rows, 1)
            probe.require([i + 1 for i in indices] == repeat.STRESS[epoch], "B80 stress drift")
        print("B80 verified", epoch, len(plan), flush=True)
        del plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--seed", type=int, choices=(SEED, repeat.SEED), default=SEED)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    counts, hashes, tag = COUNTS, HASHES, ""
    if args.seed == repeat.SEED:
        control = check_repeat_files(args.parent)
        if not args.live:
            repeat_preflight(args.parent, control)
            return
        counts, hashes, tag = repeat.COUNTS, repeat.HASHES, "_s80"
    init, tables = probe.material(args.logs, args.parent)
    rows = tables[400]
    probe.require(pc.input_digest(rows, init.vocab) == pair.TRAIN, "training order or labels changed")
    steps = pc.Schedule("b", init.recipe["state_sha256"], pair.TRAIN, hashes, counts).steps
    if args.live:
        torch.cuda.set_per_process_memory_fraction(0.88)
    results = {}
    for epoch in range(1, 5):
        plan = checked_plan(rows, epoch, args.seed)
        if epoch <= 2:
            continue
        dataset = ([as_record(batch) for batch in plan], rows)
        state = probe.setup(args.parent, init, seed=args.seed, total=steps) if args.live else None
        result = probe.profile(state, init.vocab, dataset, 1, clear_cache=False)
        if args.seed == repeat.SEED:
            result.update(seed=args.seed, cycle=steps, plan=hashes[epoch - 1])
        del state, dataset
        results[str(epoch)] = result
        print(epoch, result, flush=True)
    if args.live:
        (args.logs / f"i713_profile{tag}_results.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
