"""The run viewer's "changed by" view (split from viewer_core, I-417): where run B's reading of a tablet differs
from run A's, each change judged against gold (fixed, broke, both wrong ...). Reads viewer_core's tablet views."""
from __future__ import annotations

from itertools import pairwise
from typing import Any
import viewer_core as V


# ------------------------------------------------------------------ "changed by": run B vs run A

CHANGE_CLASSES = ("fixed", "broke", "both_wrong", "both_right", "changed", "added", "removed")


def _pair_class(a_right, b_right) -> str:
    if a_right is None or b_right is None:
        return "changed"  # no gold: changed, correctness unknown
    if b_right and not a_right:
        return "fixed"
    if a_right and not b_right:
        return "broke"
    return "both_right" if a_right else "both_wrong"


def change_diff(a: list[Any], b: list[Any]) -> tuple[list[Any], list[Any]]:
    """Where does run B's reading of one surface differ from run A's?

    a, b: [(sign name, right)] for the scored predicted signs (not 'x') of one surface in reading
    order; right = the sign is matched to gold in the chosen diff mode (None without gold).
    The two sequences are aligned with edit_align; between consecutive identical anchors the
    leftovers are paired in order (as classify_pair does) and the surplus is added / removed.
    Returns (a_cls, b_cls), one entry per sign: None = unchanged, else
      paired:   'fixed' (A wrong, B right) | 'broke' (A right, B wrong) | 'both_wrong' |
                'both_right' (rare: both matched, to different gold signs) | 'changed' (no gold)
      unpaired: 'added' (B only) | 'removed' (A only)
    """
    a_cls, b_cls = [None] * len(a), [None] * len(b)
    m = V.edit_align([s for s, _ in a], [s for s, _ in b])
    anchors = [(-1, -1)] + m + [(len(a), len(b))]
    for (a0, b0), (a1, b1) in pairwise(anchors):
        af, bf = list(range(a0 + 1, a1)), list(range(b0 + 1, b1))
        for ai, bi in zip(af, bf, strict=False):   # the leftovers of the longer side are classed below
            a_cls[ai] = b_cls[bi] = _pair_class(a[ai][1], b[bi][1])
        for ai in af[len(bf):]:
            a_cls[ai] = "removed"
        for bi in bf[len(af):]:
            b_cls[bi] = "added"
    return a_cls, b_cls


def _pred_signs_by_surface(view: dict[str, Any], field: str) -> dict[str, Any]:
    """surface -> [((row, k), sign name, right)] over a tablet_view's scored predicted signs."""
    out: dict[str, list[Any]] = {}
    for ri, r in enumerate(view["rows"]):
        L = r["pred"]
        if not L:
            continue
        for k, s in enumerate(L["signs"]):
            if s["st"] == "x":
                continue
            right = (s.get(field) == "match") if view["has_gold"] else None
            out.setdefault(L["surface"], []).append((f"{ri}:{k}", s["s"], right))
    return out


def compare_views(va: dict[str, Any], vb: dict[str, Any]) -> dict[str, Any]:
    """Per diff mode ('line' = line-aligned st, 'seq' = surface sequence sq): change classes of B's
    signs and of A's signs, keyed 'row:k' into each view's rows[row].pred.signs[k], and counts.
    added/removed counts also say how many of those signs were right (added_right, removed_right)."""
    modes = {}
    for mode, field in (("line", "st"), ("seq", "sq")):
        A_, B_ = _pred_signs_by_surface(va, field), _pred_signs_by_surface(vb, field)
        ma, mb = {}, {}
        cnt = dict.fromkeys(CHANGE_CLASSES, 0)
        cnt.update(added_right=0, removed_right=0, unchanged=0)
        for surf in list(A_) + [s for s in B_ if s not in A_]:
            sa, sb = A_.get(surf, []), B_.get(surf, [])
            ca, cb = change_diff([(n, r) for _, n, r in sa], [(n, r) for _, n, r in sb])
            for (key, _, right), c in zip(sa, ca, strict=True):
                if c:
                    ma[key] = c
                if c == "removed":
                    cnt["removed"] += 1
                    cnt["removed_right"] += bool(right)
            for (key, _, right), c in zip(sb, cb, strict=True):
                if c:
                    mb[key] = c
                    cnt[c] += 1
                    if c == "added":
                        cnt["added_right"] += bool(right)
                else:
                    cnt["unchanged"] += 1
        cnt["other"] = sum(cnt[c] for c in CHANGE_CLASSES if c not in ("fixed", "broke"))
        modes[mode] = {"a": ma, "b": mb, "counts": cnt}
    return {"a": va["run"], "b": vb["run"], "pid": va["pid"], "has_gold": va["has_gold"], "modes": modes}


def compare_tablet(run_a: str, run_b: str, pid: str) -> dict[str, Any]:
    return compare_views(V.tablet_view(run_a, pid), V.tablet_view(run_b, pid))
