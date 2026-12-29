"""I-472 disposable GPU rehearsal with actual paired loaders and disk replay.

Use the 400-token profile's warmup and timing indices and the first five
batches of epoch two. This is a shortened training trajectory, with a short
schedule, no validation, no held-out reads, and no retained checkpoints.
"""

import argparse
import gc
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path

import cv2
import torch

import i472_profile as profile
from cuneiform.reader import paired_checkpoint as pc
from cuneiform.reader import paired_draw as draw
from cuneiform.reader import paired_loader as pl


def samples(rows):
    plans = []
    hashes = []
    for epoch in (1, 2):
        plan = draw.plan_epoch(rows[:95392], rows[95392:], seed=79, epoch=epoch)
        digest = hashlib.sha256()
        for b in plan:
            item = [b.height, b.width, [[s.a, s.b, str(s.seed), s.size_a, s.size_b] for s in b.slots]]
            digest.update((json.dumps(item, separators=(",", ":")) + "\n").encode())
        profile.require(digest.hexdigest() == profile.PLANS[400, epoch], "changed plan")
        indices = list(range(5)) if epoch == 2 else list(range(8)) + random.Random(472).sample(range(8, len(plan)), 96)
        plans.append([plan[i] for i in indices])
        hashes.append(hashlib.sha256(json.dumps([digest.hexdigest(), indices]).encode()).hexdigest())
    profile.require(all(s.a == s.b for s in plans[0][0].slots), "initial inputs differ")
    return plans, tuple(hashes)


def fingerprint(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().cpu().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run_part(state, requests, warmup, workers):
    net, opt, sched = state
    history = []
    if not 0 <= warmup < len(requests):
        raise ValueError("no timed batches")
    timed = start = time.perf_counter()
    batches = iter(pl.loader(requests, workers=workers, pin_memory=True))
    first = None
    for i in range(len(requests)):
        if i == warmup:
            torch.cuda.synchronize()
            timed = time.perf_counter()
        x, sizes, targets = next(batches)
        loss = profile.step(net, opt, sched, (x, sizes, [t.tolist() for t in targets]))
        if i == 0:
            first = fingerprint(p.grad for p in net.parameters() if p.grad is not None)
        history.append([loss, sched.last_epoch, sched.get_last_lr()])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - timed
    return dict(mean=elapsed / (len(requests) - warmup), startup=timed - start, history=history, grad=first)


def trial(parent, init, requests, cycle, path):
    schedule, seed = cycle
    torch.cuda.reset_peak_memory_stats()
    state = profile.setup(parent, init, total=schedule.steps, seed=seed)
    timing = run_part(state, requests[0], 8, 4)
    pc.save(path, schedule, *state)

    def continuation(model, workers):
        result = run_part(model, requests[1], 0, workers)
        return dict(
            history=result["history"],
            grad=result["grad"],
            weights=fingerprint(model[0].state_dict().values()),
            optimizer=fingerprint(v for group in model[1].state.values() for v in group.values()),
        )

    expected = continuation(state, 4)
    del state
    gc.collect()
    fresh = profile.setup(parent, init, total=schedule.steps, seed=seed)
    profile.require(pc.restore(path, schedule, *fresh) == 1, "wrong epoch")
    observed = continuation(fresh, 2)
    return dict(
        timing=timing,
        expected=expected,
        observed=observed,
        exact=expected == observed,
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.live:
        torch.cuda.set_per_process_memory_fraction(0.88)
    init, tables = profile.material(args.logs, args.parent)
    rows = tables[400]
    plans, hashes = samples(rows)
    inputs = pc.input_digest(rows, init.vocab)
    results = {}
    for arm in ("a", "b"):
        schedule = pc.Schedule(arm, init.recipe["state_sha256"], inputs, hashes, tuple(map(len, plans)))
        requests = [pl.Requests(p, rows, init.vocab, arm) for p in plans]
        if not args.live:
            for part in requests:
                for req in part:
                    pl.Scheduled()[req]
            print("verified", schedule, flush=True)
            continue
        with tempfile.TemporaryDirectory(dir=args.logs) as tmp:
            result = trial(args.parent, init, requests, (schedule, 79), Path(tmp) / "state.pt")
        results[arm] = result
        print(arm, result["timing"]["mean"], result["exact"], flush=True)
    if args.live:
        (args.logs / "i472_restart_results.json").write_text(json.dumps(results), encoding="utf8")


if __name__ == "__main__":
    main()
