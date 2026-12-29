"""Fixed parent diagnostic split for both I-472 arms. No model selection or external evaluation."""

import hashlib
import json
from pathlib import Path

import torch
from rapidfuzz.distance import Levenshtein

import i472_profile as profile
import i541h_holdouts as parent
import train_face as trainer
from cuneiform import valcounts
from cuneiform.reader import face_ctc, paired_checkpoint

FILES = {
    "holdout_rows.jsonl": "9a87a2b6a939ad752cb828a494ad12323c8f3684f00bcdecd04311a7ba8135e7",
    "exceptions.jsonl": "88c4badc1142c7ab8c7104b0be249de83890902b148ac1879177cdc6d15b007c",
}
INPUTS = "b04bfb9762e1ff89b33b66c0eb43bcbe1b67691e3ede96f25a3247497f434976"
BATCHES = "4177769de7ec929de4553a53e1a3bf5ab883f7249b7f3669a627ec300394c072"


def relabel(original, dirs, labels):
    """Keep the parent's order even for the three rows stored separately."""
    remaining = {(r["pid"], r["file"], r["dir"]): r for r in labels}
    profile.require(len(remaining) == len(labels) == len(original), "missing or duplicate diagnostic target")
    rows = []
    for r in original:
        key = (r["pid"], r["file"], dirs[r["dir"]].name)
        d = remaining.pop(key, None)
        profile.require(d is not None and d["period"] == r["period"] and d["labels_equal"], f"section mismatch {key}")
        profile.checked(Path(r["path"]), d["crop_sha256"])
        rows.append(dict(r, signs=d["signs"], crop_sha256=d["crop_sha256"]))
    return rows


def prepare(data, logs, training, vocab):
    st = parent.settings(data)
    dirs, periods, allrows = parent.face_rows(data, st)
    hold, _ = parent.holdout_split(data, allrows, periods, st["env"].get("VAL_SPLIT_FROM", ""))
    profile.require(len(hold) == 2250 and hold.isdisjoint(r["pid"] for r in training), "diagnostic split drift")
    original = [r for r in allrows if r["pid"] in hold]
    labels = [
        json.loads(line)
        for name, sha in FILES.items()
        for line in profile.checked(logs / "openai-v7hold472" / name, sha).splitlines()
    ]
    rows = relabel(original, dirs, labels)
    profile.require(len(set(map(valcounts.face_key, rows))) == 3720, "diagnostic face keys")
    profile.require(paired_checkpoint.input_digest(rows, vocab) == INPUTS, "diagnostic input drift")
    batches = trainer.area_batches(rows, False, trainer.VAL_CELLS)
    profile.require(hashlib.sha256(json.dumps(batches).encode()).hexdigest() == BATCHES, "validation padding drift")
    return rows, batches


@torch.no_grad()
def evaluate(net, prepared, vocab, recorder, epoch):
    """Mirror train_face's ordinary greedy SER and epoch-one collapse check before checkpointing."""
    rows, batches = prepared
    dataset = trainer.DS(rows, vocab, False)
    nl = vocab.itos.index("<nl>")
    blank = breaks = frames = errors = signs = 0
    net.eval()
    try:
        for indices in batches:
            x, sizes, targets = trainer.collate([dataset[i] for i in indices])
            with torch.autocast(trainer.DEV, dtype=torch.bfloat16, enabled=trainer.DEV == "cuda"):
                y, lengths = net(trainer.to_dev(x), sizes)
            b, n, f = face_ctc.argmax_counts(y, lengths, nl)
            blank += b
            breaks += n
            frames += f
            for i, (idx, target) in enumerate(zip(indices, targets, strict=True)):
                lines = face_ctc.decode_lines(y[i].float().cpu(), lengths[i], vocab.itos)
                hyp = recorder.face(rows[idx], lines, target.tolist())
                ref = [vocab.itos[t] for t in target.tolist() if t != nl]
                errors += recorder.count(rows[idx], Levenshtein.distance(ref, hyp), ref, hyp)
                signs += len(ref)
    finally:
        net.train()
    profile.require(frames > 0 and signs > 0, "empty validation")
    guard = dict(blank=round(blank / frames, 4), nl=round(breaks / frames, 4))
    if epoch == 1 and (why := face_ctc.collapse_problem(**guard)) is not None:
        raise ValueError(f"epoch one collapse: {why}")
    result = dict(ser=errors / signs, periods=recorder.period_ser(), frames=frames, **guard)
    recorder.add(epoch)
    return result
