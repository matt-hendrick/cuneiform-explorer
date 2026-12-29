# strict-ok: unreached run by hand after the pinned I-717 training verdict
"""Export the final I-717 joint reader for validation. No reader parent or promotion.

After pinning the actual training revision, supply the SHA-256 of the training
verdict and of the concatenated e1..e24 hashes.json bytes in numeric order.
Keep the referenced seed-79 training indices and their band records in place.
"""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

import torch

import i472_bands
import i472_export as pilot
import i713_export as prior
import i717_inputs as design
import i717_train as train
from cuneiform import evalsets
from cuneiform.paths import data_root
from cuneiform.reader import convnext_trunk as cx, joint_draw as joint, shared_vocab
from i472_profile import require

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jobs.specs import i717_train as job  # noqa: E402

TRAIN_COMMIT = "fa055d541fd47bb11652f819549204e111bf294a"
MODEL = "mp-face-717s79e24"
EPOCHS = range(1, joint.EPOCHS + 1)


def check_pins():
    require(re.fullmatch("[0-9a-f]{40}", TRAIN_COMMIT), "unapproved I-717 training revision")
    require(re.fullmatch("[0-9a-f]{64}", job.PROBE_SHA), "unreviewed I-717 profile")


def checkpoint(path, schedule, expected_sha):
    require(schedule.arm == "b" and schedule.counts == job.COUNTS and schedule.inputs == design.fresh.TRAIN,
            "wrong joint schedule")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected_sha, "checkpoint hash changed")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    require(state["epoch"] == joint.EPOCHS and state["schedule"] == asdict(schedule), "wrong final state")
    opt = state["optimizer"]
    schedule.check(joint.EPOCHS, state["scheduler"], opt["param_groups"])
    steps = sum(schedule.counts)
    require(opt["state"] and all(v["step"] == steps for v in opt["state"].values()), "AdamW update drift")
    weights = state["net"]
    require(weights and all(torch.isfinite(t).all() for t in weights.values()), "invalid trained weights")
    return weights


def history(store, schedule, vocab, pids, result):
    # The export commit can differ. The checkpoint identity must carry the verdict's training commit.
    inputs = train.identity(schedule, vocab)
    inputs["code_state"] = result["code_state"]
    reports = train.checkpoints.checked_epochs(store.output, inputs, store)
    require(len(reports) == joint.EPOCHS and reports == result["epochs"], "training history mismatch")
    for n, r in enumerate(reports, 1):
        require(r["periods"] == joint.quotas(joint.ORIGINAL, joint.ADDED, n), "period quota mismatch")
    return dict(prior.diagnostics(store.output, vocab, pids, reports),
                code_state=inputs["code_state"], validation_run=inputs["validation_run"],
                diagnostics=inputs["diagnostics"], period_draws=[r["periods"] for r in reports])


def lineage(data, pins):
    dirs = [data / "derived/i472_pair_s79/indices" / part for part in ("original", "added")]
    require(pins == i472_bands.INDEX_SHA256, "training index pins changed")
    for folder in dirs:
        require(not i472_bands.record(folder, apply=False), "missing band provenance")
    lin = evalsets.record_lineage(dirs, encoder_init=cx.default_weights("s"), frozen_val_held_out=False)
    require([d["rows"] for d in lin["data"]] == [sum(joint.ORIGINAL.values()), sum(joint.ADDED.values())],
            "wrong indexed population")
    return lin


def metadata(data, vocab, report, schedule):
    init = report["init"]
    require(init["arch"] == design.fresh.ARCH and init["state_sha256"] == schedule.head
            and init["encoder_sha256"] == cx.SIZES["s"].weights["sha256"], "wrong initial reader")
    return dict(
        lineage=lineage(data, report["inputs"]), seed=design.SEED, sel_pids=[], keep="last", kept_epoch=joint.EPOCHS,
        n_train=sum(joint.ORIGINAL.values()) + sum(joint.ADDED.values()), channels_last=True,
        blank_init=init["blank"], joint_init=init, joint_schedule=asdict(schedule),
        train_index_sha256=report["inputs"], preflight_sha256=design.PREFLIGHT, profile_sha256=job.PROBE_SHA,
        vocab_source="mp-face-472b79", ordered_rows_sha256=shared_vocab.digest(vocab.itos),
        sampling=dict(original=joint.ORIGINAL_DRAWS, added=joint.ADDED_DRAWS, max_tokens=400,
                      max_cells=18000, oversize="singleton"),
        recipe=dict(commit=TRAIN_COMMIT, script="i717_train.py", argv=["logs", "data", "--live"],
                    env={"GOLD_PARSE": "v7", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}),
    )


def export(args):
    check_pins()
    data = args.data.absolute()
    require(data.resolve() == data_root.data_dir().resolve(), "inconsistent data root")
    dest = data / "models" / MODEL
    prior.check_destination(dest)
    job.check_profile((args.logs / "i717_profile.verdict.json").read_bytes())
    result = prior.verdict(args.logs / "i717_train.verdict.json", args.verdict_sha,
                           card="I-717", commit=TRAIN_COMMIT, epochs=joint.EPOCHS)
    root = train.OUTPUT
    store = train.checkpoints.EpochStore(root, job.COUNTS)
    train.checkpoints.safe_path(root, store)
    require(prior.manifests(root, EPOCHS) == args.manifests_sha, "checkpoint manifests changed")
    rows, vocab, report, schedule = design.material(args.logs, data)
    checks, _ = train.validation.prepare(data, args.logs, rows, vocab)
    pids = {r["pid"] for r in checks}
    require(len(pids) == 2250 and pids.isdisjoint(r["pid"] for r in rows), "diagnostic overlap")
    meta = metadata(data, vocab, report, schedule)
    meta.update(history(store, schedule, vocab, pids, result))
    final = root / f"e{joint.EPOCHS}"
    state_sha = json.loads((final / "hashes.json").read_bytes())["state.pt"]
    meta.update(training_state_sha256=state_sha, training_verdict_sha256=args.verdict_sha,
                epoch_manifests_sha256=args.manifests_sha)
    weights = checkpoint(final / "state.pt", schedule, state_sha)
    require(prior.manifests(root, EPOCHS) == args.manifests_sha, "checkpoint manifests changed")
    pilot.publish_reader(dest, design.fresh.ARCH, vocab, weights, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verdict-sha", required=True)
    parser.add_argument("--manifests-sha", required=True)
    torch.set_num_threads(1)
    export(parser.parse_args())
