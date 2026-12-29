# strict-ok: unreached imported by hand for the I-717 CPU schedule preflight
"""I-717 fresh ten-period schedule. Generate one epoch at a time.

The I-472 control keeps its period quotas and sampled original rows. Add D2
neighbour draws without thinning the original pool. Both indices in a slot
denote the same draw into original + added, so paired_loader.Requests with
arm "b" pads to the actual batch only. Augmentation and packing use a new
stream. Bind plan_digest separately from paired_checkpoint.input_digest.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import chain
from typing import TYPE_CHECKING

from cuneiform import periods
from cuneiform.reader import paired_draw as draw

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

EPOCHS = 24
# I-541_vocab and I-541_split after the internal reservations and 400 cap.
ORIGINAL = {"ur3": 57667, "ob": 9631, "mb": 772, "nb": 12250, "na": 15072}
ADDED = {"lb": 3170, "oakk": 4678, "ed3": 8567, "oa": 2525, "ach": 1015}
ORIGINAL_DRAWS = sum(ORIGINAL.values())
ADDED_DRAWS = 19324


def quotas(original: Mapping[str, int], added: Mapping[str, int], epoch: int) -> dict[str, int]:
    """Use continuous capped original rates and round the two budgets separately."""
    if not 1 <= epoch <= EPOCHS:
        raise ValueError("unknown joint epoch")
    if dict(original) != ORIGINAL or dict(added) != ADDED:
        raise ValueError("joint inventory changed")
    control = draw.period_shares(original)
    extra = {}
    for p in sorted(added):
        group = periods.get(p).group
        extra[p] = added[p] * control[group] / original[group]
    total = sum(extra.values())
    if round(total) != ADDED_DRAWS:
        raise ValueError("unexpected neighbour allocation")
    scaled = {p: v * ADDED_DRAWS / total for p, v in extra.items()}
    counts = draw.apportion(control, ORIGINAL_DRAWS, epoch) | draw.apportion(scaled, ADDED_DRAWS, epoch)
    if any(counts[p] > 3 * n for p, n in chain(original.items(), added.items())):
        raise ValueError("joint period exceeds three passes")
    return counts


def plan_epoch(  # strict-ok: unused-symbol I-717 CPU preflight before training
    original: draw.Rows, added: draw.Rows, *, seed: int, epoch: int, max_cells: int = 18000,
) -> list[draw.Batch]:
    """One deterministic epoch. Oversize singletons retain their whole valid grid."""
    if max_cells <= 0:
        raise ValueError("expected positive cell budget")
    counts = quotas(Counter(r["period"] for r in original), Counter(r["period"] for r in added), epoch)
    groups: dict[str, list[int]] = defaultdict(list)
    sizes: list[draw.Size] = []
    for i, row in enumerate(chain(original, added)):
        size = row["h"], row["w"]
        if min(size) <= 0:
            raise ValueError("invalid crop dimensions")
        groups[row["period"]].append(i)
        sizes.append(size)

    # Equal quotas select independent permutations per period with no displaced
    # rows or replacements. Keep I-472's per-period keys for the control draws.
    return draw.batch_draws(sizes, groups, (counts, counts),
                            keys=(f"paired-draw:{seed}:{epoch}", f"joint-draw:{seed}:{epoch}"), max_cells=max_cells)


def plan_digest(plan: Sequence[draw.Batch]) -> str:  # strict-ok: unused-symbol I-717 CPU preflight
    """SHA-256 of the ordered I-713 batch records, compact JSON with LF after each."""
    digest = hashlib.sha256()
    for batch in plan:
        slots = [(s.a, s.b, str(s.seed), s.size_a, s.size_b) for s in batch.slots]
        digest.update(json.dumps([batch.height, batch.width, slots], separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()
