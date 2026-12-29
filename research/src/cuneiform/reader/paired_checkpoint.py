"""Epoch-boundary checkpoints for the two matched I-472 schedules."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from pathlib import Path

    from cuneiform.reader.paired_draw import Rows
    from cuneiform.reader.vocab import Vocab


def input_digest(rows: Rows, vocab: Vocab) -> str:
    """Bind slot indices to both arms' ordered data and class IDs, independent of storage paths."""
    digest = hashlib.sha256(json.dumps(vocab.itos, separators=(",", ":")).encode())
    for row in rows:
        sample = (row["period"], row["pid"], row["crop_sha256"], row["h"], row["w"], row["signs"])
        digest.update(json.dumps(sample, separators=(",", ":")).encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class Schedule:
    arm: str
    head: str
    inputs: str
    plans: tuple[str, ...]
    counts: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.arm not in ("a", "b") or not self.head or not self.inputs or not all(self.plans):
            raise ValueError("missing arm, initial state, inputs or plan identity")
        if not self.counts or min(self.counts) <= 0 or len(self.plans) != len(self.counts):
            raise ValueError("invalid number of paired batches")

    @property
    def steps(self) -> int:
        return sum(self.counts) + 50  # train_face's cushion, with actual epoch lengths

    def check(self, epoch: int, counters: dict[str, Any], groups: list[dict[str, Any]]) -> None:
        if not 1 <= epoch <= len(self.counts) or counters["last_epoch"] != sum(self.counts[:epoch]):
            raise ValueError("checkpoint is not at the expected epoch boundary")
        if counters["total_steps"] != self.steps or counters["_last_lr"] != [g["lr"] for g in groups]:
            raise ValueError("checkpoint schedule or optimizer rate mismatch")


def save(
    path: Path,
    schedule: Schedule,
    net: torch.nn.Module,
    opt: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.OneCycleLR,
) -> None:
    counters = scheduler.state_dict()
    epoch = sum(end <= counters["last_epoch"] for end in accumulate(schedule.counts))
    schedule.check(epoch, counters, opt.param_groups)
    device = next(net.parameters()).device
    state = {
        "schedule": asdict(schedule),
        "epoch": epoch,
        "net": net.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": counters,
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    partial = path.with_suffix(".pt.tmp")
    torch.save(state, partial)
    partial.replace(path)


def restore(
    path: Path,
    schedule: Schedule,
    net: torch.nn.Module,
    opt: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.OneCycleLR,
) -> int:
    """Return completed epochs. Reject another arm or a changed future plan before mutation."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    device = next(net.parameters()).device
    if state["schedule"] != asdict(schedule) or scheduler.total_steps != schedule.steps:
        raise ValueError("paired training arm, model, inputs or plan changed")
    if (state["cuda"] is not None) != (device.type == "cuda"):
        raise ValueError("paired training device type changed")
    epoch = state["epoch"]
    if not isinstance(epoch, int):
        raise ValueError("invalid epoch")
    schedule.check(epoch, state["scheduler"], state["optimizer"]["param_groups"])
    net.load_state_dict(state["net"])
    opt.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    return epoch
