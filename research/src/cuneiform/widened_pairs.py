"""The paired numbers a comparison's decision rule reads (README, Key protocol rules: seeds; IDEAS I-079, I-448, I-527):
the spread between training runs per evaluation set (SIGMA_BY_SET), the seed gate (gate: the pooled sign-F1 difference
ARM - CONTROL, its paired tablet-bootstrap SE, 5000 draws, seed 0, and the interval widened for training variance,
half = 1.96 sqrt(SE^2 + 2 sigma^2)), one pair as the rule reads it (widened_pair; pooled_pair for a pooled comparison)
and FINDINGS §82's direction rule over seed-matched pairs (direction_rule). The tablets' count rows come from the
runs' score caches (cuneiform.scorecache.sign_counts); the commands are scripts/metrics/seed_gate.py,
widened_pairs.py, power.py and paired_ci.py."""
from __future__ import annotations

from typing import Any

import numpy as np

from cuneiform.pooled import sign_f1

AMBIGUOUS = 10      # seed_gate.py's exit code when one seed per arm does not decide (a job tests `$?`)

# Spread of pooled sign F1 between training runs of one recipe, per evaluation set (frozen set codes, as
# cuneiform.evalsets.frozen_set_of_run). Measured: §86 (OB val, NB val .003, MB .005) and §86 item 27 (ob-genres-val
# .011, the OB data v2 arm: three runs .284/.304/.301), §86 item 97 (ur3-val-read .003, two Ur III seeds), §86 item
# 103 (ur3-t150 .0042: the Ur III .003 scaled to test150's size, set before its read) and mb-val3 .005 (MB's sigma;
# mb-face-05 / 05r1 read .443 / .438 on it, commit 2ab50bc6d: |diff| / sqrt 2 = .0035, so MB's .005 is the larger,
# kept). Unlisted sets have no measured spread. The set is the run name's prefix (frozen_set_of_run): a `_diag_` run
# has none, and its job gives SIGMA_SEED.
# The forward versions (IDEAS I-275, I-325: a set less its fragment-photo tablets, or less the census's tablets whose
# gold is not on the photo or which show no legible sign, evalsets.FORWARD_OF) take their base set's sigma: a few
# tablets fewer, not measured apart. na-val has no measured spread, so na-valv2 has none either. ur3-val-readv3 (v2:
# ur3-val-read less 2) likewise takes ur3-val-read's, and nb-ebl-valv2 (v3: nb-ebl-val with two gold texts corrected,
# IDEAS I-367) nb-ebl-val's.
SIGMA_BY_SET = {"ob-val": .003, "nb-ebl-val": .003, "mb-val": .005, "mb-val2": .005, "ob-genres-val": .011,
                "ur3-val-read": .003, "ur3-t150": .0042, "mb-val3": .005, "mb-val3v2": .005, "ob-genres-valv2": .011,
                "ur3-val-readv2": .003, "ob-valv2": .003, "ob-genres-valv3": .011, "mb-val3v3": .005,
                "ur3-val-readv3": .003, "nb-ebl-valv2": .003}


def gate(ctl: dict[str, Any], arm: dict[str, Any], sigma: float,
         equiv: float | None = None) -> tuple[str, float, float]:
    """(verdict, d, half): verdict is 'gain', 'loss', 'null' or 'ambiguous'. CTL and ARM: {tablet: count row} as
    scorecache.sign_counts returns them, over the same tablets (else ValueError).
      DECIDED (gain or loss): |d| > half + 1.5 sigma            -> one seed suffices
      DECIDED (null):         EQUIV given and |d| + half <= EQUIV -> one seed suffices
      AMBIGUOUS:              otherwise                          -> train a second seed per arm"""
    if set(ctl) != set(arm):
        raise ValueError(f"runs cover different tablets: {len(set(ctl) ^ set(arm))} not in both")
    common = sorted(ctl)
    a0 = np.array([ctl[p] for p in common], float); a1 = np.array([arm[p] for p in common], float)
    B = np.random.default_rng(0).integers(0, len(common), (5000, len(common)))
    se = float(np.std([sign_f1(a1[b]) - sign_f1(a0[b]) for b in B]))
    d = sign_f1(a1) - sign_f1(a0)
    half = 1.96 * float(np.sqrt(se ** 2 + 2 * sigma ** 2))
    if abs(d) > half + 1.5 * sigma:
        return ("gain" if d > 0 else "loss"), d, half
    if equiv is not None and abs(d) + half <= equiv:
        return "null", d, half
    return "ambiguous", d, half


def widened_pair(ctl: dict[str, Any], arm: dict[str, Any], sigma: float, equiv: float,
                 exclude: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
    """d, half, lo, hi, clears ('above' / 'below' / None) and equivalent for ARM - CONTROL (tablet count dicts as
    scorecache.sign_counts returns them), without the EXCLUDE tablets."""
    c = {p: v for p, v in ctl.items() if p not in exclude}
    a = {p: v for p, v in arm.items() if p not in exclude}
    if not c:
        raise ValueError("no tablet left after the exclusion")
    _v, d, half = gate(c, a, sigma)
    d, half = float(d), float(half)
    lo, hi = d - half, d + half
    return {"d": round(d, 5), "half": round(half, 5), "lo": round(lo, 5), "hi": round(hi, 5),
            "clears": "above" if lo > 0 else "below" if hi < 0 else None,
            "equivalent": bool(abs(d) + half <= equiv), "n_tablets": len(c), "sigma": sigma, "equiv": equiv}


def direction_rule(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """§82's direction rule over seed-matched pairs: passes when the mean difference is > 0 and no pair's widened
    interval lies wholly below 0."""
    if not pairs:
        raise ValueError("the direction rule needs at least one pair")
    mean = sum(p["d"] for p in pairs) / len(pairs)
    below = [i for i, p in enumerate(pairs) if p["clears"] == "below"]
    return {"mean_d": round(mean, 5), "pairs_below": below, "passes": mean > 0 and not below, "n_pairs": len(pairs)}


def pooled_pair(res: dict[str, Any], equiv: float, label: str) -> dict[str, Any]:
    """The pooled result RES (cuneiform.power.pool) as widened_pairs.py's JSON of one pair (clears 0, equivalent within
    EQUIV), with the pooling's weights, spread and per-set numbers kept under "pooled"."""
    d, half = res["d"], res["half"]
    lo, hi = d - half, d + half
    p = {"d": round(d, 5), "half": round(half, 5), "lo": round(lo, 5), "hi": round(hi, 5),
         "clears": "above" if lo > 0 else "below" if hi < 0 else None, "equivalent": bool(abs(d) + half <= equiv),
         "n_tablets": sum(s["n_tablets"] for s in res["sets"]), "equiv": equiv, "pooled": res}
    return {"label": label, "pairs": [p], "direction": {"mean_d": p["d"], "n_pairs": 1,
                                                        "pairs_below": [0] if p["clears"] == "below" else [],
                                                        "passes": d > 0 and p["clears"] != "below"}}
