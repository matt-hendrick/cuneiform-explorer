"""Export a final matched pilot checkpoint for evaluation. No ranking or promotion."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import i472_bands
import i472_pair as pair
import i472_validation as val
from cuneiform import evalsets, ondisk, ondisk_files, valcounts
from cuneiform.reader import face_ctc, paired_checkpoint as pc, shared_vocab as shared
from cuneiform.reader import paired_seeds as seeds
from cuneiform.reader.vocab import Vocab

TRAIN_COMMIT = "f4d60b3fde14d55476b14c300cb8fffc2425f5ca"
REPEAT_COMMIT = "16c6f03b2349a108af4c764b0dfa9877efb593ba"


def index(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    payload = b"".join(
        (
            json.dumps({k: r[k] for k in ("pid", "period", "crop_sha256", "h", "w", "signs")}, separators=(",", ":"))
            + "\n"
        ).encode()
        for r in rows
    )
    f = directory / "index.jsonl"
    if not f.exists():
        with f.open("xb") as stream:
            stream.write(payload)
    if f.read_bytes() != payload:
        raise ValueError("training index mismatch")
    i472_bands.record(directory, apply=True)
    return hashlib.sha256(payload).hexdigest()


def export(paths, init, rows, schedule, metadata):
    state_path, _, parent, _ = paths
    state = checked_state(state_path, parent, init, rows, schedule)
    save_model(paths, init, rows, (schedule, state), metadata)


def checked_state(state_path, parent, init, rows, schedule):
    if len(schedule.counts) != 2:
        raise ValueError("wrong checkpoint or epoch")
    return final_state(state_path, parent, init, rows, schedule)


def final_state(state_path, parent, init, rows, schedule):
    """Verify the last epoch of the caller's pinned schedule."""
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if state["schedule"] != asdict(schedule) or state["epoch"] != len(schedule.counts):
        raise ValueError("wrong checkpoint or epoch")
    schedule.check(state["epoch"], state["scheduler"], state["optimizer"]["param_groups"])
    if (
        schedule.inputs != pc.input_digest(rows, init.vocab) + val.INPUTS + val.BATCHES
        or schedule.head != init.recipe["state_sha256"]
        or init.recipe["ordered_rows_sha256"] != shared.digest(init.vocab.itos)
        or init.recipe["parent"] != parent.name
    ):
        raise ValueError("inputs, shared head or parent changed")
    for name, digest in init.recipe["export_sha256"].items():
        with (parent / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("changed parent export")
    if not all(torch.isfinite(t).all() for t in state["net"].values()):
        raise ValueError("nonfinite model")
    return state


def save_model(paths, init, rows, checkpoint, metadata):
    _, destination, parent, index_root = paths
    schedule, state = checkpoint
    parts = {"original": rows[: metadata["original_n"]]}
    if schedule.arm == "b":
        parts["added"] = rows[metadata["original_n"] :]
    if not all(parts.values()) or not set(metadata["val_pids"]).isdisjoint(r["pid"] for r in rows):
        raise ValueError("bad partition")
    sha = {k: index(index_root / k, v) for k, v in parts.items()}
    lin = evalsets.record_lineage([index_root / k for k in parts], face_init=parent, frozen_val_held_out=False)
    if lin["ancestors"][0]["source"] == "unknown":
        raise ValueError("unknown parent")
    metadata = dict(
        metadata,
        lineage=lin,
        sel_pids=[],
        n_train=sum(map(len, parts.values())),
        keep="last",
        kept_epoch=len(schedule.counts),
        paired_init=init.recipe,
        paired_schedule=asdict(schedule),
        train_index_sha256=sha,
    )
    publish(destination, parent, init, state["net"], metadata)


def publish(destination, parent, init, weights, metadata):
    publish_reader(destination, (parent / "arch.json").read_bytes(), init.vocab, weights, metadata)


def publish_reader(destination, arch, vocab, weights, metadata):
    """A resumed read can reuse an export only after full provenance and tensor comparison."""
    code = metadata.pop("code_state")
    if not isinstance(code, dict):
        raise ValueError("missing code state")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / destination.name
        staging.mkdir()
        if isinstance(arch, bytes):
            (staging / "arch.json").write_bytes(arch)
        else:
            ondisk_files.ModelArch.write(staging / "arch.json", arch)
        vocab.save(staging / "vocab.json")
        ondisk.ModelMeta.write(staging / "meta.json", metadata, code_state=code)
        if destination.exists():
            for name in ("arch.json", "meta.json", "vocab.json"):
                if (destination / name).read_bytes() != (staging / name).read_bytes():
                    raise ValueError(f"existing export differs: {name}")
            verify_model(destination, vocab, weights)
            return
        torch.save(weights, staging / "face.pt")
        verify_model(staging, vocab, weights)
        staging.rename(destination)


def verify_model(staging, trained_vocab, expected):
    vocab = Vocab.load(staging / "vocab.json")
    net = face_ctc.load_model(staging, len(vocab), device="cpu")
    got = net.state_dict()
    if (
        vocab.itos != trained_vocab.itos
        or got.keys() != expected.keys()
        or any(got[k].dtype != t.dtype or not torch.equal(got[k], t) for k, t in expected.items())
    ):
        raise ValueError("read-back mismatch")


def history(folder, schedule, vocab, pids, seed=79):
    inputs = json.loads((folder / "inputs.json").read_bytes())
    code = inputs["code_state"]
    if code["dirty"] is not False or code["commit"] != (TRAIN_COMMIT if seed == 79 else REPEAT_COMMIT):
        raise ValueError("wrong training revision")
    identity = hashlib.sha256(json.dumps(asdict(schedule), sort_keys=True).encode()).hexdigest()
    counts = json.loads((folder / valcounts.FILE).read_bytes())
    if (
        inputs["itos"] != vocab.itos
        or inputs["seed"] != seed
        or inputs["schedule"] != json.loads(json.dumps(asdict(schedule)))
        or inputs["parent"] != "mp-face-46e3"
        or inputs["validation_run"] != identity
        or counts["run"] != identity
        or not counts["finished"]
        or counts["vocab_sha1"] != valcounts.vocab_sha1(vocab.itos)
    ):
        raise ValueError("wrong training diagnostics")
    ser, seconds = {}, {}
    for epoch in ("1", "2"):
        stats = json.loads((folder / f"epoch{epoch}.json").read_bytes())
        tabs = counts["epochs"][epoch]
        if set(tabs) != pids or stats["training"]["updates"] != schedule.counts[int(epoch) - 1]:
            raise ValueError("diagnostic IDs or schedule changed")
        ser[epoch] = sum(t[0] for t in tabs.values()) / sum(t[1] for t in tabs.values())
        seconds[epoch] = stats["training"]["seconds"]
        if ser[epoch] != stats["diagnostic"]["ser"]:
            raise ValueError("diagnostic SER mismatch")
    return dict(
        code_state=code,
        epoch_ser=ser,
        epoch_train_s=seconds,
        kept_ser=ser["2"],
        val_pids=sorted(pids),
        seed=seed,
        original_n=95392,
        recipe=dict(
            script="i472_pair.py",
            argv=["logs", "data", *([] if seed == 79 else ["--seed", str(seed)]), "--live"],
            env={"GOLD_PARSE": "v7", "OMP_NUM_THREADS": "1"},
            arm=schedule.arm,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("arm", choices=("a", "b"))
    parser.add_argument("--seed", type=int, choices=tuple(seeds.HASHES), default=79)
    args = parser.parse_args()
    data = args.data.absolute()
    parent = data / "models/mp-face-46e3"
    root = data / f"derived/i472_pair_s{args.seed}"
    folder = root / args.arm
    init, tables = pair.profile.material(args.logs, parent)
    rows = tables[400]
    checks, _ = val.prepare(data, args.logs, rows, init.vocab)
    schedule = pc.Schedule(
        args.arm,
        init.recipe["state_sha256"],
        pair.TRAIN + val.INPUTS + val.BATCHES,
        seeds.HASHES[args.seed],
        seeds.COUNTS[args.seed],
    )
    metadata = history(folder, schedule, init.vocab, {r["pid"] for r in checks}, args.seed)
    dest = data / "models" / f"mp-face-472{args.arm}{args.seed}"
    export((folder / "state.pt", dest, parent, root / "indices"), init, rows, schedule, metadata)


if __name__ == "__main__":
    main()
