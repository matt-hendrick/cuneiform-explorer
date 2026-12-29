"""The lineage plan's versions (scripts/studies/lineage_plan.py; IDEAS I-208, I-392, I-442): which frozen sets a NEW
model's training data must be clean for, i.e. their tablets (less the ones a trainer holds out as its val split), twins,
near-copies (every list up to the newest) and other records of the same object. The one source of the versions; the
sets themselves and their roles come from cuneiform.evalsets.

v1 (I-208 .. I-392): the guarded sets only (evalsets.LINEAGE_GUARDED: tests, carved-out and released vals); the val sets
  a trainer holds out (ob-val, ur3-val) or no training set held (ob-genres-val, nb-ebl-val, the multi-column vals) were
  left to the builders' opt-in lists (SAME_OBJECT v5-v8), which no builder applied: their copies trained (I-404 found
  47 in the wholesale trunk's dirs).
v2 (I-442, 2026-12-02): every frozen set, decided per set purpose (PURPOSE, the set catalogue's roles since I-441): a
  val's or a dev set's copies in training inflate its scores just as a test's do, and every decision is made on a val.
A model keeps the plan it was trained under (a job's named exception names it: cuneiform.jobs.lineageplan); a new model
takes LATEST. The plan file a run writes records its version.

What a plan's result depends on besides its version (IDEAS I-404, 2026-12-03): the near-copy lists it reads (every list
up to evalsets.LINEAGE_TEXT_COPIES, the newest unless pinned) and the museum-key twins file (evalsets.MUSEUM_TWINS).
Guard (plan, near_copies, museum_twins) names all three; a run stopped at a gate and continued by a later stage is
judged under the Guard its first stage recorded (cuneiform.jobs.trunkstage), and held() sets the two lists for a check
made under it."""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from . import evalsets as E

if TYPE_CHECKING:
    from typing import Any
    from collections.abc import Generator

VERSIONS = {"v1": "the guarded sets (evalsets.LINEAGE_GUARDED; IDEAS I-208, I-392)",
            "v2": "every frozen set by purpose: tests, vals and dev sets (lineage_plans.PURPOSE; IDEAS I-442)"}
LATEST = list(VERSIONS)[-1]
# v2: per set role, whether a new model's training must leave out its copies, and why: the roles of the set catalogue
# (benchmark/records/set_catalogue_v0.json "roles", cuneiform.setcatalogue; IDEAS I-441): test, val and dev, each kept
# clean (a test reports the headline; decisions are made on a val, so a copy in training favours the arm that
# trains on it, I-442; a dev set's tablets are its parent's, evalsets.SUBSET_OF)
PURPOSE = E.CATALOGUE.purposes()


def version(v: str | None = None) -> str:
    """V checked against VERSIONS; None is the newest (LATEST). An unknown one stops (ValueError)."""
    w = LATEST if v is None else v
    if w not in VERSIONS:
        raise ValueError(f"lineage plan {w!r}: one of {list(VERSIONS)} (cuneiform.lineage_plans.VERSIONS)")
    return w


def sets(v: str | None = None) -> list[str]:
    """The frozen set codes (evalsets.frozen_sets order) a new model's training data must be clean for under the
    lineage plan V (version): v1 the LINEAGE_GUARDED ones; v2 every frozen set whose role PURPOSE covers; a role it does
    not name stops (rule 4: a new purpose is decided, not defaulted)."""
    w = version(v)
    # the held-out benchmark sets (cuneiform.sealedsets) are not in a plan: they have their own guard at every training
    # run (sealedguard.check: by id, museum key, text and photo), which a lineage that trained on them (W's, every model
    # of record's) passes only with PRE_SEAL=1, recorded, and then never reads them (the forward-only rule)
    fs = [s for s in E.frozen_sets() if s[0] not in E.CATALOGUE.sealed()]
    if w == "v1":
        return [c for c, _r, _i, _s in fs if c in E.LINEAGE_GUARDED]
    bad = sorted({r for _c, r, _i, _s in fs if r not in PURPOSE})
    if bad:
        raise ValueError(f"frozen sets with roles {bad}: lineage_plans.PURPOSE does not say whether the lineage plan "
                         "covers them")
    return [c for c, r, _i, _s in fs if c in E.LINEAGE_GUARDED or PURPOSE[r][0]]


@dataclass(frozen=True)
class Guard:
    """The versions a lineage plan's result depends on: the plan (VERSIONS), the near-copy lists up to NEAR_COPIES
    (evalsets.NEAR_COPY_VERSIONS) and the museum-key twins file MUSEUM_TWINS."""
    plan: str
    near_copies: str
    museum_twins: str

    def check(self) -> Guard:
        """Itself, each part known (an unknown one stops: ValueError)."""
        version(self.plan)
        if self.near_copies not in E.NEAR_COPY_VERSIONS:
            raise ValueError(f"near-copy list {self.near_copies!r}: one of {list(E.NEAR_COPY_VERSIONS)}")
        if not self.museum_twins.startswith("museum_key_twins_v") or not self.museum_twins.endswith(".json"):
            raise ValueError(f"museum twins file {self.museum_twins!r}: museum_key_twins_v<N>.json")
        return self

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def words(self) -> str:
        return f"plan {self.plan}, near-copies to {self.near_copies}, {self.museum_twins}"


def newest(plan: str | None = None) -> Guard:
    """The Guard in force in this code: PLAN (default LATEST) with the lists the lineage guard reads today."""
    return Guard(version(plan), E.NEWEST_NEAR_COPIES, E.MUSEUM_TWINS)


def guard_of(d: dict[str, Any]) -> Guard:
    """A recorded Guard ({"plan", "near_copies", "museum_twins"}), checked; a missing or unknown part stops."""
    try:
        return Guard(d["plan"], d["near_copies"], d["museum_twins"]).check()
    except (KeyError, TypeError) as e:
        raise ValueError(f"a recorded lineage-plan version {d!r} lacks {e}") from None


_HELD = ("MUSEUM_TWINS", "LINEAGE_TEXT_COPIES", "_MUSEUM_TWINS", "_MUSEUM_COVERED")   # evalsets' guard lists, caches


@contextlib.contextmanager
def held(g: Guard) -> Generator[None]:
    """The lineage guard's lists set to G's (near-copies up to G.near_copies, G.museum_twins; the twins' caches
    cleared when the file changes) for the checks made inside, then restored (cuneiform.jobs.firstread's guard versions
    do the same for a test read)."""
    g.check()
    ns = vars(E)
    old = {k: ns[k] for k in _HELD}
    try:
        if g.museum_twins != ns["MUSEUM_TWINS"]:
            ns.update(MUSEUM_TWINS=g.museum_twins, _MUSEUM_TWINS=None, _MUSEUM_COVERED=None)
        ns["LINEAGE_TEXT_COPIES"] = g.near_copies
        yield
    finally:
        ns.update(old)
