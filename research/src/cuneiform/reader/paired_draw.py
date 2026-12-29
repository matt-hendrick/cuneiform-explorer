"""I-472 paired D6 pilot scheduling. No training, image reads or global RNG changes.

A indexes original rows, B indexes that same ordered prefix followed by added rows.
Use the same plan on both sides. For each slot seed random with seed and numpy.random
with noise_seed before ordinary augment_face. Check stride-trimmed valid pixel sizes,
then pad with each sample's mean to the common batch extent. No line cuts or warps.
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cuneiform import periods

Rows = Sequence[Mapping[str, Any]]
Size = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Slot:
    a: int
    b: int
    seed: int
    size_a: Size
    size_b: Size

    @property
    def noise_seed(self) -> tuple[int, int]:
        return self.seed & 0xFFFFFFFF, self.seed >> 32


@dataclass(frozen=True, slots=True)
class Batch:
    slots: tuple[Slot, ...]
    height: int
    width: int

    @property
    def cells(self) -> int:
        return (self.height // 16) * (self.width // 4) * len(self.slots)


def period_shares(sizes: Mapping[str, int]) -> dict[str, float]:
    """Continuous train_face.balance_plan(.5, 3) before integer apportionment."""
    remaining = sum(sizes.values())
    weights = {p: math.sqrt(sizes[p]) for p in sorted(sizes)}
    shares: dict[str, float] = {}
    while weights:
        scale = remaining / sum(weights.values())
        capped = [p for p, w in weights.items() if scale * w > 3 * sizes[p]]
        if not capped:
            shares.update({p: scale * w for p, w in weights.items()})
            break
        for p in capped:
            shares[p] = 3 * sizes[p]
            remaining -= 3 * sizes[p]
            del weights[p]
    return shares


def apportion(shares: dict[str, float], total: int, epoch: int) -> dict[str, int]:
    """Difference between cumulative largest-remainder allocations."""
    def cumulative(n: int) -> dict[str, int]:
        counts = {p: math.floor(n * w) for p, w in shares.items()}
        extra = total * n - sum(counts.values())
        for p in sorted(shares, key=lambda p: (counts[p] - n * shares[p], p))[:extra]:
            counts[p] += 1
        return counts

    now, before = cumulative(epoch), cumulative(epoch - 1)
    result = {p: now[p] - before[p] for p in now}
    if sum(result.values()) != total or min(result.values()) < 0:
        raise ValueError("infeasible period quota")
    return result


def quotas(original: Mapping[str, int], added: Mapping[str, int], epoch: int) -> tuple[dict[str, int], dict[str, int]]:
    """One-based epoch. Match the original image total exactly in each arm."""
    if epoch < 1 or not original or not added or min(*original.values(), *added.values()) <= 0:
        raise ValueError("expected a positive epoch and nonempty period pools")
    if original.keys() & added.keys():
        raise ValueError("original and added periods overlap")
    total = sum(original.values())
    control = period_shares(original)
    mixed = control.copy()
    for period in sorted(added):
        neighbour = periods.get(period).group
        if neighbour not in control:
            raise ValueError(f"missing D2 neighbour for {period}")
        mixed[period] = added[period] * control[neighbour] / original[neighbour]
    factor = total / sum(mixed.values())
    expanded = {p: factor * n for p, n in mixed.items()}
    return apportion(control, total, epoch), apportion(expanded, total, epoch)


def _matched(sizes: list[Size], groups: dict[str, list[int]], a: dict[str, int], b: dict[str, int],
             key: str) -> list[tuple[int, int]]:
    shared = []
    displaced: list[int] = []
    replacements: list[int] = []
    for p in sorted(groups):
        rng = random.Random(f"{key}:{p}")
        n, k = a.get(p, 0), b[p]
        if p in a and k > n:
            raise ValueError(f"{p} gained draws after dilution")
        # Each full or partial pass is an independent permutation. Both
        # prefixes are balanced and no partial pass repeats a row.
        draws: list[int] = []
        while len(draws) < max(n, k):
            draws.extend(rng.sample(groups[p], min(len(groups[p]), max(n, k) - len(draws))))
        if p in a:
            shared.extend((i, i) for i in draws[:k])
            displaced.extend(draws[k:])
        else:
            replacements.extend(draws)

    def shape_order(indices: list[int]) -> list[int]:
        # Similar native area, then similar aspect within narrow rank windows.
        indices.sort(key=lambda i: sizes[i][0] * sizes[i][1])
        return [i for start in range(0, len(indices), 128)
                for i in sorted(indices[start:start + 128], key=lambda j: sizes[j][0] / sizes[j][1])]

    shared.extend(zip(shape_order(displaced), shape_order(replacements), strict=True))
    return shared


def _slot(a: int, b: int, sizes: list[Size], seed: int) -> Slot:
    # First two draws in face_ctc.augment_geom, then face_arrays.batch.
    rng = random.Random(seed)
    scale, stretch = rng.uniform(0.75, 1.25), rng.uniform(0.9, 1.1)

    def valid(h: int, w: int) -> Size:
        return max(16, int(h * scale)) // 16 * 16, max(16, int(w * scale * stretch)) // 4 * 4

    return Slot(a, b, seed, valid(*sizes[a]), valid(*sizes[b]))


def _pack(chunk: list[Slot], sizes: list[Size], limit: int) -> list[Batch]:
    """Stock area budget in each arm plus a joint padded cap except singletons."""
    def area(i: int) -> int:
        h, w = sizes[i]
        return (h // 16) * (w // 4)

    out = []
    current: list[Slot] = []
    height = width = cells_a = cells_b = 0
    for slot in sorted(chunk, key=lambda s: max(area(s.a), area(s.b))):
        h, w = max(slot.size_a[0], slot.size_b[0]), max(slot.size_a[1], slot.size_b[1])
        x, y = area(slot.a), area(slot.b)
        padded = (len(current) + 1) * (max(height, h) // 16) * (max(width, w) // 4)
        if current and (padded > limit or 1.6 * max(cells_a + x, cells_b + y) > limit):
            out.append(Batch(tuple(current), height, width))
            current = []
            height = width = cells_a = cells_b = 0
        current.append(slot)
        height, width = max(height, h), max(width, w)
        cells_a += x
        cells_b += y
    if current:
        out.append(Batch(tuple(current), height, width))
    return out


def plan_epoch(  # strict-ok: unused-symbol called by hand for the I-472 and I-652 preflight replays
    original: Rows, added: Rows, *, seed: int, epoch: int, max_cells: int = 18000,
) -> list[Batch]:
    """Deterministic from input order, seed and one-based epoch, independent of loader and restart."""
    if max_cells <= 0:
        raise ValueError("expected positive cell budget")
    groups: dict[str, list[int]] = defaultdict(list)
    sizes: list[Size] = []

    def collect(rows: Rows) -> Counter[str]:
        counts: Counter[str] = Counter()
        for row in rows:
            h, w = row["h"], row["w"]
            if h <= 0 or w <= 0:
                raise ValueError("invalid crop dimensions")
            groups[row["period"]].append(len(sizes))
            sizes.append((h, w))
            counts[row["period"]] += 1
        return counts

    a, b = quotas(collect(original), collect(added), epoch)
    key = f"paired-draw:{seed}:{epoch}"
    return batch_draws(sizes, groups, (a, b), keys=(key, key), max_cells=max_cells)


def batch_draws(
    sizes: list[Size], groups: dict[str, list[int]], plans: tuple[dict[str, int], dict[str, int]], *,
    keys: tuple[str, str], max_cells: int,
) -> list[Batch]:
    """Pack the period draws. Equal plans give identical slot indices for a single reader.

    The first key seeds each period's permutation. The second can give the single reader its own
    batch order and augmentation seeds without changing which rows a period draws.
    """
    key, shuffle_key = keys
    a, b = plans
    rng = random.Random(shuffle_key)
    pairs = _matched(sizes, groups, a, b, key)
    rng.shuffle(pairs)
    slots = [_slot(i, j, sizes, rng.getrandbits(64)) for i, j in pairs]
    batches = []
    for start in range(0, len(slots), 256):
        batches.extend(_pack(slots[start:start + 256], sizes, max_cells))
    rng.shuffle(batches)
    return batches
