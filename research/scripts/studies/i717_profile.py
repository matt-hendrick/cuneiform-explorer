"""I-717 bounded fresh training profile. No inference, evaluation, retained checkpoint or automatic launch.

Rebuild only selected pinned epochs, one at a time. Exercise the first 16 updates with a
compressed save boundary, then profile real jittered batches on the restored model. The
OneCycle length is unchanged. No claim about late losses or allocator stability.
"""

import argparse
import gc
import json
import random
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import cv2
import torch

import i717_inputs as design
from cuneiform import gpumem
from cuneiform.reader import joint_draw as joint, paired_checkpoint as pc, paired_loader as pl
from i472_profile import check_shared, checked, require, step
from i472_restart import fingerprint

PEAKS = "d68f772843004a0a934a83da16d00f0855b050dcf7677f4c7983b0b864a6c0f7"
WARM, TIMED, LIMIT = 8, 96, 64
METRICS = ("grid", "ctc", "combined")


def metrics(batch, rows, vocab):
    frames, longest, spare = [], 0, []
    for s in batch.slots:
        target = vocab.encode(rows[s.b]["signs"])
        longest = max(longest, len(target))
        t = s.size_b[0] * s.size_b[1] // 64
        frames.append(t)
        spare.append(t - len(target) - sum(a == b for a, b in zip(target, target[1:])))
    work = len(frames) * max(frames) * (2 * longest + 1)
    return dict(grid=batch.cells, ctc=work, combined=batch.cells * 80000 + 4 * work,
                batch=len(frames), length=longest, spare=min(spare))


def extremes(plan, rows, vocab, report, peaks):
    """Cover each proxy maximum, minimum alignment margin and all >75k singletons."""
    epoch = report["epoch"]
    best, forced = {}, {}
    records = [peaks[k] for k in METRICS] + peaks["oversize"]
    expected = {r["step"]: r for r in records if r["epoch"] == epoch}
    for i, batch in enumerate(plan, 1):
        m = metrics(batch, rows, vocab)
        require(m["spare"] > 0, "invalid CTC margin")
        if m["grid"] > 75000:
            require(len(batch.slots) == 1 and i in expected, "unlisted singleton")
        if i in expected:
            require(all(m[k] == expected[i][k] for k in METRICS), "profile peak drift")
            forced[i] = m
        for k, value in m.items():
            cost = -value if k == "spare" else value
            if k not in best or cost > best[k][0]:
                best[k] = cost, i, m
    require(forced.keys() == expected.keys(), "missing peak")
    require(best["grid"][0] == report["max_cells"] and -best["spare"][0] == report["min_spare_steps"],
            "grid or alignment changed")
    for k in METRICS:
        require(best[k][0] <= peaks[k][k], "global peak changed")
    forced.update({i: m for _, i, m in best.values()})
    return [(dict(epoch=epoch, step=i, **m), plan[i - 1]) for i, m in sorted(forced.items())]


def sample(rows, vocab, report, peaks):
    tight = min(report["epochs"], key=lambda r: r["min_spare_steps"])
    epochs = {1, joint.EPOCHS, tight["epoch"], *(r["epoch"] for r in peaks["oversize"]),
              *(peaks[k]["epoch"] for k in METRICS)}
    initial, timed, stress = [], [], []
    for j, epoch in enumerate(sorted(epochs)):
        plan = design.checked_plan(rows, report, epoch)
        if epoch == 1:
            initial = plan[:16]
        stress.extend(extremes(plan, rows, vocab, report["epochs"][epoch - 1], peaks))
        require(len(stress) <= LIMIT, "profile budget exceeded")
        n = TIMED // len(epochs) + int(j < TIMED % len(epochs))
        indices = random.Random(f"717:{epoch}").sample(range(16 if epoch == 1 else 0, len(plan)), n)
        timed.extend((dict(epoch=epoch, step=i + 1, grid=plan[i].cells), plan[i]) for i in indices)
        del plan
    require(len(initial) == 16 and len(timed) == TIMED and stress, "incomplete sample")
    random.Random(717).shuffle(timed)
    return initial, timed, stress


def check_steps(state, count):
    _, opt, sched = state
    require(sched.last_epoch == count and sched.get_last_lr() == [g["lr"] for g in opt.param_groups],
            "scheduler step or rate mismatch")
    require(opt.state and all(int(s["step"]) == count for s in opt.state.values()), "AdamW count mismatch")


def run(state, requests, workers, watch):
    """Per-update time includes waiting for the loader. Keep worker startup out of the timed section."""
    start = state[2].last_epoch
    history = []
    batches = iter(pl.loader(requests, workers=workers, pin_memory=True))
    torch.cuda.synchronize()
    for i in range(len(requests)):
        if start and i:  # Preserve Watch's first boundary peak and include the fresh restore.
            torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        x, sizes, targets = next(batches)
        loss = step(*state, (x, sizes, [t.tolist() for t in targets]))
        count = start + i + 1
        # The forward/backward tensors have left scope. Match the trainer's cache policy.
        prior = watch.cur["releases"]
        watch.step(x.shape, count)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        require(state[2].last_epoch == count, "skipped update")
        history.append(dict(update=count, loss=loss, rates=state[2].get_last_lr(), seconds=elapsed,
                            allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                            released=watch.cur["releases"] > prior, shared_gib=check_shared(watch.counter, count)))
        if count in (1, 13):
            print("I-717", count, watch.note(), flush=True)
    check_steps(state, start + len(requests))
    return history


def signature(state, history):
    net, opt, _ = state
    return dict(updates=[(r["update"], r["loss"], r["rates"]) for r in history],
                net=fingerprint(net.state_dict().values()),
                grads=fingerprint(p.grad for p in net.parameters() if p.grad is not None),
                optimizer=fingerprint(v for group in opt.state.values() for v in group.values()))


def replay(inputs, schedule, initial, path, make_watch):
    """Shorten only the first boundary. Restore in a freshly initialized network."""
    rows, vocab, report = inputs
    trial = replace(schedule, counts=(12, sum(schedule.counts[:2]) - 12, *schedule.counts[2:]))
    require(trial.steps == schedule.steps, "cycle changed")
    state = design.setup(*inputs, "cuda")
    watch = make_watch()
    prefix, suffix = [pl.Requests(p, rows, vocab, "b") for p in (initial[:12], initial[12:])]
    history = run(state, prefix, 4, watch)
    # Like the real epoch boundary, clear the allocator around an empty validation pass.
    watch.before_val(1)
    watch.end_epoch(1)
    pc.save(path, trial, *state)
    continued = run(state, suffix, 4, watch)
    expected = signature(state, continued)
    del state
    gc.collect()
    fresh = design.setup(rows, vocab, report, "cuda")
    require(pc.restore(path, trial, *fresh) == 1, "wrong restart epoch")
    check_steps(fresh, 12)
    watch = make_watch()
    resumed = run(fresh, suffix, 2, watch)
    require(signature(fresh, resumed) == expected, "restart drift")
    require([r["update"] for r in resumed] == [13, 14, 15, 16], "wrong restart counters")
    return fresh, history + continued + resumed, expected, watch


def measurements(ordered, output):
    mid = TIMED // 2
    times = [dict(point, **r) for (point, _), r in zip(ordered, output, strict=True)]
    before, extra, after = times[:mid], times[mid:-mid], times[-mid:]
    return dict(timed=before + after, extremes=extra,
                mean_s=sum(r["seconds"] for r in before + after) / TIMED,
                before_s=sum(r["seconds"] for r in before) / mid,
                after_s=sum(r["seconds"] for r in after) / mid)


def profile(inputs, schedule, samples, root):
    rows, vocab, report = inputs
    initial, timed, stress = samples
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        state, history, restart, watch = replay(inputs, schedule, initial, Path(tmp) / "restart.pt",
                                                lambda: gpumem.Watch(True))
    ordered = timed[:TIMED // 2] + stress + timed[TIMED // 2:]
    batches = initial[:WARM] + [b for _, b in ordered]
    output = run(state, pl.Requests(batches, rows, vocab, "b"), 4, watch)
    history.extend(output)
    releases = sum(r["released"] for r in history)
    return dict(preflight=design.PREFLIGHT, peaks=PEAKS, init=report["init"], restart=restart,
                releases=releases, release_frac=gpumem.RELEASE_FRAC, budget_gib=watch.budget0,
                executed=len(history), steps=state[2].last_epoch, reserved=max(r["reserved"] for r in history),
                allocated=max(r["allocated"] for r in history), shared_gib=max(r["shared_gib"] for r in history),
                **measurements(ordered, output[WARM:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    peaks = json.loads(checked(args.logs / "openai-plan717/peaks.json", PEAKS))
    rows, vocab, report, schedule = design.material(args.logs, args.data)
    inputs = rows, vocab, report
    samples = sample(*inputs, peaks)
    if not args.live:
        design.setup(*inputs, "cpu")
        initial, timed, stress = samples
        for req in pl.Requests(initial + [b for _, b in timed + stress], rows, vocab, "b"):
            pl.Scheduled()[req]
        print("I-717 verified", schedule.steps, len(stress), flush=True)
        return
    torch.cuda.set_per_process_memory_fraction(0.88)
    result = profile(inputs, schedule, samples, args.logs)
    dest = args.logs / "i717_profile_results.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2), encoding="utf8")
    temp.replace(dest)


if __name__ == "__main__":
    main()
