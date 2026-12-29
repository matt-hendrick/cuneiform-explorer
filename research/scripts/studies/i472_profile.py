"""I-472 training-only cost rehearsal. No saved weights or held-out inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from cuneiform import facefilter, gpumem, idaliases, ondisk
from cuneiform.reader import convnext_trunk as cx
from cuneiform.reader import face_arrays
from cuneiform.reader import face_ctc as face
from cuneiform.reader import paired_seeds
from cuneiform.reader import shared_vocab as shared

PINS = {
    "face.pt": "b423c3614ba7d4a313343b7ba417a7afc99e5e7615f6dcc54a79fbba9f4fc90a",
    "meta.json": "c87e3c0835890ed1c88af54554bd244ac1edd8061cb74a73bbdd70668e50a1ed",
    "vocab.json": "1b020622094200dabb07f7d14c7db66096a5d2f8621ea6b0f9a1d9b0d8e20dad",
    "arch.json": "c58b0f7236ada8327ed99394a3e43262d0ba0312615d3d5eb0ca2dcb74650c84",
}
PLANS = {
    (400, 1): paired_seeds.HASHES[79][0],
    (400, 2): paired_seeds.HASHES[79][1],
    (512, 1): "bd67eed0cbae238a6702a754833908431fd7fcdb18f1da33449840ddda81ba18",
    (512, 2): "f054b57c232033110cbd6c0f53362e8267c5f26d8e887aaef3d600fe5a08bf89",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, str(path))
    return raw


def material(logs, parent):
    split = json.loads(
        checked(
            Path("notebook/findings/records/i541_candidate_split.json"),
            "fd133c669e723245c718b826673c46efaeca15759140e47716ca6ba157f4b87b",
        )
    )
    hold = set(ondisk.ModelMeta.read(parent / "meta.json").as_dict()["val_pids"])
    hold.update(pid for group in split.values() for pid in group)
    require(len(hold) == 2696, "split drift")
    aliases = idaliases.load()
    hold = idaliases.close(hold, aliases)
    data = logs / "openai-crops541/full1"
    summary = json.loads(
        checked(data / "summary.json", "a6b2bf970ec66754aea462afabbfda7e82ba5a5250190b507a2412971896cd18")
    )
    original = []
    for row in map(
        json.loads,
        checked(
            logs / "openai-stage541/try2/review_rows.jsonl",
            "1417d55bf8191185a10f6a6e5dc11f72137592b959a7990350ad04daabec6006",
        ).splitlines(),
    ):
        require(not row["issues"], row["pid"])
        original.append(row)
    expanded = original.copy()
    for period, info in summary["periods"].items():
        for route, digest in info["sha256"].items():
            root = data / period / route
            for obj in map(json.loads, checked(root / "objects.jsonl", digest).splitlines()):
                if obj["registry_id"] in hold:
                    continue
                require(not hold.intersection(obj["aliases"]), obj["registry_id"])
                for row in obj["rows"]:
                    if not row["size_drop"] or (row["size_drop"] == facefilter.LONG and len(row["signs"]) <= 512):
                        expanded.append(dict(row, path=str((root / "faces" / row["file"]).resolve()), period=period))
    base = original + [r for r in expanded[len(original) :] if not r["size_drop"]]
    require((len(original), len(base), len(expanded)) == (95392, 115347, 115462), "row drift")
    require(not idaliases.close({r["pid"] for r in expanded}, aliases).intersection(hold), "protected training row")
    init = shared.paired_init(parent, PINS, original, base, shared.HeadMapping("v5", "v7", 472))
    require(
        init.recipe["state_sha256"] == "fc8066d9b81d6ad36808b81c05705cee11bb6fd159bab8fa2155fd83bfd7e122", "head drift"
    )
    return init, {400: base, 512: expanded}


def sample(plan, rows, side):
    """Warm up. Time a uniform sample separately from the highest memory shapes."""
    peaks = {}
    for i, (h, w, slots) in enumerate(plan):
        cells = len(slots) * h * w // 64
        t = max(s[side + 3][0] * s[side + 3][1] // 64 for s in slots)
        length = max(len(rows[s[side]]["signs"]) for s in slots)
        work = len(slots) * t * (2 * length + 1)
        for s in slots:
            pid = rows[s[side]]["pid"]
            if pid in {"P461120", "P565263", "P559909", "P364645"} and cells > peaks.get(pid, (0, 0))[0]:
                peaks[pid] = (cells, i)
        for key, value in {
            "grid": cells,
            "ctc": work,
            "combined": cells * 80000 + work * 4,
            "batch": len(slots),
            "long": length,
            "long_grid": cells if length > 400 else 0,
        }.items():
            if value > peaks.get(key, (0, 0))[0]:
                peaks[key] = (value, i)
    timed = random.Random(472).sample(range(8, len(plan)), 96)
    return list(range(8)), timed, sorted({i for _, i in peaks.values()})


def prepare(batch, rows, side, vocab):
    h, w, slots = batch
    images = []
    targets = []
    for s in slots:
        row = rows[s[side]]
        raw = checked(Path(row["path"]), row["crop_sha256"])
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(row["path"])
        require(image.shape == (row["h"], row["w"]), row["pid"])
        seed = int(s[2])
        random.seed(seed)
        np.random.seed((seed & 0xFFFFFFFF, seed >> 32))  # noqa: NPY002 - reproduce augment_photo legacy normal stream
        images.append(face.augment_face(image))
        targets.append(vocab.encode(row["signs"]))
    x, sizes = face_arrays.batch(images, extent=(h, w))
    require([list(pair) for pair in sizes] == [s[side + 3] for s in slots], "geometry drift")
    for (a, b), ids in zip(sizes, targets, strict=True):
        need = len(ids) + sum(i == j for i, j in zip(ids, ids[1:]))
        require(a * b // 64 >= need, "impossible CTC alignment")
    return torch.from_numpy(x), sizes, targets


def step(net, opt, sched, prepared):
    x, sizes, labels = prepared
    target = torch.tensor([k for seq in labels for k in seq], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, lens = net(x.cuda().contiguous(memory_format=torch.channels_last), sizes)
    lengths = torch.tensor(list(map(len, labels)))
    losses = torch.nn.functional.ctc_loss(
        y.float().log_softmax(-1).transpose(0, 1),
        target,
        torch.tensor(lens),
        lengths,
        reduction="none",
        zero_infinity=True,
    )
    loss = (losses / lengths.cuda()).mean()
    opt.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
    require(
        bool((torch.isfinite(losses) & (losses > 0)).all() & torch.isfinite(norm) & (norm > 0)), "bad training step"
    )
    opt.step()
    sched.step()
    return loss.item()


def setup(parent, init, *, total=80250, seed=79):
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    net = face.FaceCTC(
        len(init.vocab), encoder=face.model_encoder(parent), **cx.dir_size(parent), **face.model_arch(parent)
    )
    init.load(net, init.vocab)
    net = face.channels_last(net.cuda()).train()
    if not isinstance(net.cnn, cx.CnxTrunk):
        raise ValueError("wrong encoder")
    params = [
        net.cnn.pretrained_params(),
        net.cnn.new_params(),
        [p for n, p in net.named_parameters() if not n.startswith("cnn.")],
    ]
    rates = [cx.ENCODER_LR * 0.4, 2e-4, 2e-4]
    opt = torch.optim.AdamW([{"params": g, "lr": lr} for g, lr in zip(params, rates, strict=True)], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, rates, total_steps=total, pct_start=0.1)
    return net, opt, sched


def check_shared(counter, step_number):
    usage = counter.read()
    if usage is None:
        raise RuntimeError(f"step {step_number} shared GPU memory unknown: {counter.last_error or counter.why}")
    require(usage["shared"] <= gpumem.WARN_SHARED_GB, f"step {step_number} possible spill: {usage}")
    return usage["shared"]


def profile(state, vocab, dataset, side, *, clear_cache=True):
    plan, rows = dataset
    groups = sample(plan, rows, side)
    counter = gpumem.SharedCounter() if state is not None and not clear_cache else None
    results = []
    for group in groups:
        for i in group:
            prepared = prepare(plan[i], rows, side, vocab)
            if state is not None:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                loss = step(*state, prepared)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - start
                allocated = torch.cuda.max_memory_allocated()
                reserved = torch.cuda.max_memory_reserved()
                record = dict(step=i + 1, s=elapsed, loss=loss, allocated=allocated, reserved=reserved)
                if counter is not None:
                    record["shared_gib"] = check_shared(counter, i + 1)
                results.append(record)
                if clear_cache and reserved > 9 * 1024**3:
                    torch.cuda.empty_cache()
    if state is None:
        return {}
    timed = results[len(groups[0]) : len(groups[0]) + len(groups[1])]
    return dict(
        mean_s=sum(r["s"] for r in timed) / len(timed),
        steps=len(results),
        shared_peak=max(results, key=lambda r: r["shared_gib"]) if counter is not None else None,
        peak=max(results, key=lambda r: r["allocated"]),
        reserved=max(r["reserved"] for r in results),
        extremes=results[-len(groups[2]) :],
        initial_loss=results[0]["loss"],
    )


def schedules(logs, repeats):
    if not repeats:
        for (cap, epoch), sha in PLANS.items():
            yield cap, epoch, sha, logs / f"openai-pair472/plan{cap}-ep{epoch}.jsonl", 79, str(cap)
        return
    for seed in (80, 81):
        for epoch, sha in enumerate(paired_seeds.HASHES[seed], 1):
            yield 400, epoch, sha, logs / f"openai-replicate472/s{seed}-ep{epoch}.jsonl", seed, f"s{seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--repeats", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    init, tables = material(args.logs, args.parent)
    result = {}
    if args.live:
        torch.cuda.set_per_process_memory_fraction(0.88)
    for cap, epoch, sha, file, seed, label in schedules(args.logs, args.repeats):
        plan = list(map(json.loads, checked(file, sha).splitlines()))
        if args.repeats:
            paired_seeds.check_epoch(seed, epoch, len(plan), sha)
        for side in (0, 1):
            key = f"{label}-{epoch}-{side}"
            steps = sum(paired_seeds.COUNTS[seed]) + 50
            state = setup(args.parent, init, seed=seed, total=steps) if args.live else None
            result[key] = profile(state, init.vocab, (plan, tables[cap]), side, clear_cache=not args.repeats)
            del state
            print(key, result[key], flush=True)
    if args.live:
        name = "i472_repeat_profile_results.json" if args.repeats else "i472_profile_results.json"
        (args.logs / name).write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
