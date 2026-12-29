"""I-713. Seed 80 B-only repeat from 46e3 with the original paired padding.

Preflight checks the approved B80 export, indices and plans without loading weights.
Live checks the training crops and fresh mapped head, then runs 8 warmups, 96 timed
updates and 7 stress cases per new epoch. Normal caching. No retained checkpoint.
"""

import math
from dataclasses import replace
from functools import partial

from cuneiform import gpumem
from cuneiform.jobs import profilejob
from cuneiform.reader import paired_seeds
from jobs.specs import i713_profile as base

SEED = 80
CONTROL_SHA256 = "efdeef416826c1923977f196009872661a9c5c21e6721ec75a108b0ebc751cd9"
COUNTS = paired_seeds.COUNTS[SEED] + (40077, 40160)
HASHES = paired_seeds.HASHES[SEED] + (
    "f1cca231261d4bb67b4ad54af1f794f0101058ab7d874066677f68cabc97535a",
    "30cde48a816cbc62cfe28ed9c4bec1c6dcac7721bee09c99b3c14d90ae3bb1ca",
)
# One-based union of the profile sampler's extrema, including K.6503 at 75,484 cells.
STRESS = {
    3: [4215, 7181, 13263, 17099, 20333, 29263, 36719],
    4: [1495, 1897, 3166, 5959, 8070, 8765, 16615],
}


def decide(result):
    verdict = base.decide(result)
    for key, trial in result.items():
        epoch = int(key)
        if (trial["seed"] != SEED or trial["plan"] != HASHES[epoch - 1]
                or trial["cycle"] != sum(COUNTS) + 50
                or [r["step"] for r in trial["extremes"]] != STRESS[epoch]):
            raise ValueError("wrong B80 schedule or stress cases")
        if not (0 < trial["mean_s"] < math.inf and 0 < trial["peak"]["allocated"] <= trial["reserved"]
                and 0 <= trial["shared_peak"]["shared_gib"] <= gpumem.WARN_SHARED_GB):
            raise ValueError("invalid B80 timing, memory or spill")
    return verdict


PROFILE = replace(
    base.PROFILE,
    title="Seed 80 four-epoch B training memory and cost",
    question="Do the two new seed 80 B schedules fit under normal caching?",
    arms=tuple(profilejob.Arm(f"_i713_b80_{epoch}", ()) for epoch in STRESS),
    steps=111,
    screen=partial(base.screen, seed=SEED),
    decide=decide,
)
