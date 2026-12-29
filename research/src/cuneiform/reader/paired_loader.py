"""I-472. Load scheduled training batches without copying a corpus into each worker.

The sampler stays in the main process and sends one batch of paths, crop
hashes, target IDs and seeds to a worker. Replay is keyed by the scheduled
slot, independent of worker count, prefetch, and every previous crop size.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from cuneiform.processes import pool
from cuneiform.reader import face_arrays, face_ctc

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from cuneiform.reader.paired_draw import Batch, Rows, Slot
    from cuneiform.reader.vocab import Vocab

type Arm = Literal["a", "b"]
type Output = tuple[torch.Tensor, list[tuple[int, int]], list[torch.Tensor]]


@dataclass(frozen=True, slots=True)
class Crop:
    path: str
    digest: str
    stored: tuple[int, int]
    valid: tuple[int, int]
    target: list[int]
    seed: int
    noise_seed: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Request:
    height: int
    width: int
    crops: list[Crop]


class Requests(Sampler[Request]):
    def __init__(self, plan: Sequence[Batch], rows: Rows, vocab: Vocab, arm: Arm) -> None:
        if arm not in ("a", "b"):
            raise ValueError("unknown arm")
        self.plan, self.rows, self.vocab, self.arm = plan, rows, vocab, arm

    def __len__(self) -> int:
        return len(self.plan)

    def crop(self, slot: Slot) -> Crop:
        index, size = (slot.a, slot.size_a) if self.arm == "a" else (slot.b, slot.size_b)
        if not 0 <= index < len(self.rows):
            raise ValueError("scheduled index outside arm")
        row = self.rows[index]
        target = self.vocab.encode(row["signs"])
        need = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if not target or 0 in target or need > (size[0] // 16) * (size[1] // 4):
            raise ValueError(f"{row['path']}: invalid or unalignable target")
        return Crop(row["path"], row["crop_sha256"], (row["h"], row["w"]), size, target, slot.seed, slot.noise_seed)

    def __iter__(self) -> Iterator[Request]:
        for batch in self.plan:
            yield Request(batch.height, batch.width, [self.crop(slot) for slot in batch.slots])


def image(crop: Crop) -> np.ndarray:
    raw = Path(crop.path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != crop.digest:
        raise ValueError(f"{crop.path}: crop hash changed")
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None or g.shape != crop.stored:
        raise ValueError(f"{crop.path}: invalid image or changed dimensions")
    random.seed(crop.seed)
    np.random.seed(crop.noise_seed)  # noqa: NPY002 - face_ctc.augment_photo uses this stream
    return face_ctc.augment_face(g)


class Scheduled(Dataset[Output]):
    def __getitem__(self, index: Request) -> Output:
        req = index
        py = random.getstate()
        np_state = np.random.get_state()  # noqa: NPY002 - preserve the caller's augmentation stream
        try:
            images = [image(c) for c in req.crops]
        finally:
            random.setstate(py)
            np.random.set_state(np_state)  # noqa: NPY002 - restore the same stream also on failure
        x, sizes = face_arrays.batch(images, extent=(req.height, req.width))
        if sizes != [c.valid for c in req.crops]:
            raise ValueError("scheduled augmentation geometry changed")
        return torch.from_numpy(x), sizes, [torch.tensor(c.target) for c in req.crops]


def unchanged[T](value: T) -> T:
    return value


def loader(requests: Requests, *, workers: int, pin_memory: bool) -> DataLoader[Output]:
    """Use a separate torch generator so rebuilding a loader leaves model RNG unchanged."""
    return DataLoader(
        Scheduled(),
        batch_size=None,
        sampler=requests,
        collate_fn=unchanged,
        num_workers=workers,
        multiprocessing_context=pool.loader_context(workers),
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(472),
    )
