"""The decision rule of a job spec, evaluated on paired comparisons (IDEAS I-285): one verdict from the numbers, never
from parsed print lines. Pure: the pairs come from cuneiform.jobs.steps (cuneiform.widened_pairs.gate, the
interval paired_ci prints: +-1.96 sqrt(SE_tablet^2 + 2 sigma^2)).

Verdicts (spec.VERDICTS), for Rule.kind "data" (a refresh: the new data carries adopted fixes, so a tie adopts it):
  NOT ADOPTED                    a primary-set pair arm - control wholly below 0, or the seed-matched mean below
                                 harm_mean (and, with check_blocks_data, a check-set pair wholly below 0)
  CANDIDATE                      fewer seeds than seeds_for_record and every primary pair wholly above 0: a gain on
                                 too few seeds to move a model of record (the next seed is its own job)
  ADOPTED                        seeds_for_record seeds or more, and the record test passes: the mean of the record
                                 pairs (arm - BASE, or arm - control) > 0 on the primary set, none of them wholly
                                 below 0 on the primary or the check set
  DATA ADOPTED, NO GAIN CLAIMED  otherwise
For Rule.kind "setting" (a tie adopts nothing): NOT ADOPTED on a loss as above or when every primary pair is
EQUIVALENT (the null closed by the band); ADOPTED / CANDIDATE on a gain as above; UNDECIDED otherwise.
With Rule.mean_interval (I-321) the record test asks more than a mean above 0: the seed-matched mean of arm - control
(one paired bootstrap of all the seeds' runs, widened like a pair) must lie wholly above 0, and no pair wholly below.
Everything above is the adopt-headline tier (I-354: models of record, recipes, headline numbers). The other two
tiers (cuneiform.power) judge one decision pair: the seed-matched mean (Rule.mean_interval) or the single seed's pair.
  adopt-cheap     ADOPTED when the pair's d > 0 and its widened lower end >= -Rule.delta, and no check-set pair's lower
                  end is below -delta (then a quick rule-7 review before the merge); NOT ADOPTED otherwise.
  explore         on Rule.subset's pairs when the rule declares one (the whole set's are reported): PARK on a pair
                  wholly below 0 or an upper end below Rule.target; CONTINUE when d >= power.EXPLORE_BAR x target; NOT
                  YET otherwise. Never closed.
Any rule-6 flag (a surprise: a large difference, a wrong-tablet control close to the read, a tablet newly at F1 0)
makes the verdict UNDECIDED, with the verdict the numbers alone give as `provisional`: rule 6 first."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from .. import power as PW

if TYPE_CHECKING:
    from typing import Any
    from .spec import Rule

Z95, Z90 = 1.96, 1.645


@dataclass(frozen=True)
class Pair:
    """One paired comparison B - A on one set: the pooled sign-F1 difference d and its widened 95% half-width."""
    set: str
    a: str                      # the run compared against (control, or BASE)
    b: str                      # the run compared (arm, or control)
    d: float
    half: float
    sigma: float
    equiv: float | None = None
    seed: int | None = None

    @property
    def below(self) -> bool:
        """The widened interval lies wholly below 0."""
        return self.d + self.half < 0

    @property
    def above(self) -> bool:
        return self.d - self.half > 0

    @property
    def h90(self) -> float:
        return self.half * Z90 / Z95

    @property
    def equivalent(self) -> bool:
        """paired_ci's TOST: the widened 90% interval inside +-equiv."""
        return self.equiv is not None and -self.equiv < self.d - self.h90 and self.d + self.h90 < self.equiv

    def text(self) -> str:
        return (f"{self.set} {self.b} - {self.a} {self.d:+.4f} +-{self.half:.4f}"
                + (" (wholly below 0)" if self.below else " (wholly above 0)" if self.above else "")
                + (" EQUIVALENT" if self.equivalent else ""))

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "below": self.below, "above": self.above, "equivalent": self.equivalent}


@dataclass
class Verdict:
    verdict: str
    provisional: str            # the verdict from the numbers alone (= verdict unless rule-6 flags)
    reasons: list[str]
    flags: list[str] = field(default_factory=list)

    def line(self, card: str) -> str:
        why = "; ".join(self.reasons)
        if self.flags:
            why = f"rule 6 first ({'; '.join(self.flags)}); the numbers alone: {self.provisional}; " + why
        return f"VERDICT {card}: {self.verdict} ({why})"


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def subset_key(rule: Rule) -> str:
    """The QUESTION key of the primary set's pairs on an explore rule's declared subset."""
    return f"{rule.primary}@subset"


def evaluate(rule: Rule, question: dict[str, list[Pair]], record: dict[str, list[Pair]] | None = None,
             flags: list[str] | None = None, mean_pair: Pair | None = None) -> Verdict:
    """The verdict of RULE (spec.Rule) on QUESTION ({set: arm - control pairs, one per seed}; an explore rule's subset
    pairs under subset_key(rule)) and RECORD ({set: arm - BASE pairs}, used when rule.record_vs == "base"); MEAN_PAIR:
    the deciding seed-matched mean pair (on the subset for an explore rule that declares one), which
    rule.mean_interval requires. The tier (rule.tier) picks the rule. A missing primary pair stops (ValueError): no
    verdict from nothing."""
    PW.check_tier(rule.tier)
    if rule.tier != "adopt-headline":
        return _tiered(rule, question, list(flags or []), mean_pair)
    flags = list(flags or [])
    prim = question.get(rule.primary) or []
    if not prim:
        raise ValueError(f"no {rule.primary} pair: the rule cannot be evaluated")
    chk = question.get(rule.check) or [] if rule.check else []
    if rule.check and not chk:
        raise ValueError(f"no {rule.check} pair (the rule's check set)")
    seeds = len(prim)
    mean = _mean([p.d for p in prim])
    reasons = [f"{rule.primary} arm - control " + ", ".join(f"seed {p.seed}: {p.d:+.4f} +-{p.half:.4f}" for p in prim)
               + (f", mean {mean:+.4f}" if seeds > 1 else "")]
    if chk:
        reasons.append(f"{rule.check} " + ", ".join(f"seed {p.seed}: {p.d:+.4f} +-{p.half:.4f}" for p in chk))
    for p in prim:
        if abs(p.d) > rule.rule6_delta:
            flags.append(f"|{p.text()}| > {rule.rule6_delta}")

    loss = [p for p in prim if p.below]
    if loss:
        v = "NOT ADOPTED"
        reasons.append(f"{len(loss)} {rule.primary} pair(s) wholly below 0")
    elif rule.harm_mean is not None and mean < rule.harm_mean:
        v = "NOT ADOPTED"
        reasons.append(f"mean {mean:+.4f} < {rule.harm_mean}")
    elif rule.check_blocks_data and any(p.below for p in chk):
        v = "NOT ADOPTED"
        reasons.append(f"a {rule.check} pair wholly below 0 (it blocks the data too)")
    elif seeds < rule.seeds_for_record:
        if all(p.above for p in prim):
            v = "CANDIDATE"
            reasons.append(f"a gain on {seeds} seed(s); a model of record moves on {rule.seeds_for_record}: the next "
                           "seed is its own job")
        elif rule.kind == "setting" and all(p.equivalent for p in prim):
            v = "NOT ADOPTED"
            reasons.append(_null_closed(rule))
        else:
            v = "DATA ADOPTED, NO GAIN CLAIMED" if rule.kind == "data" else "UNDECIDED"
            reasons.append(f"not wholly below 0; {seeds} seed(s) < {rule.seeds_for_record}: no record move")
    else:
        rec = (record or {}) if rule.record_vs == "base" else question
        rp, rc = rec.get(rule.primary) or [], (rec.get(rule.check) or []) if rule.check else []
        if not rp:
            raise ValueError(f"no record pair on {rule.primary} (record_vs {rule.record_vs})")
        rmean = _mean([p.d for p in rp])
        label = "arm - BASE" if rule.record_vs == "base" else "arm - control"
        if getattr(rule, "mean_interval", False):
            if mean_pair is None:
                raise ValueError("rule.mean_interval: no seed-matched mean pair")
            mp = mean_pair
            reasons.append(f"seed-matched mean {mp.d:+.4f} +-{mp.half:.4f}"
                           + (" (wholly above 0)" if mp.above else " (wholly below 0)" if mp.below else ""))
            gain = mp.above and not any(p.below for p in rp + rc)
        else:
            gain = rmean > 0 and not any(p.below for p in rp) and not any(p.below for p in rc)
        if gain and getattr(rule, "mean_interval", False):
            v = "ADOPTED"
            reasons.append("record test passes: the seed-matched mean's widened interval lies wholly above 0, no pair "
                           "wholly below 0")
        elif gain:
            v = "ADOPTED"
            reasons.append(f"record test passes: {label} mean {rmean:+.4f} > 0, no pair wholly below 0")
        elif rule.kind == "setting" and all(p.equivalent for p in prim):
            v = "NOT ADOPTED"
            reasons.append(_null_closed(rule))
        else:
            v = "DATA ADOPTED, NO GAIN CLAIMED" if rule.kind == "data" else "UNDECIDED"
            reasons.append(f"record test fails: {label} mean {rmean:+.4f}"
                           + ("; the mean's interval does not lie wholly above 0"
                              if getattr(rule, "mean_interval", False) and mean_pair is not None and not mean_pair.above
                              else "")
                           + ("; a pair wholly below 0" if any(p.below for p in rp + rc) else ""))
    return Verdict("UNDECIDED" if flags else v, v, reasons, flags)


def _null_closed(rule: Rule) -> str:
    """The reason for an EQUIVALENT null: closed only when the band is no wider than the rule's target (I-354; README:
    a test that could not see the gain worth having parks the idea, it does not close it)."""
    if rule.equiv <= rule.target:
        return f"EQUIVALENT within +-{rule.equiv}: the null is closed"
    return (f"EQUIVALENT within +-{rule.equiv}, a band wider than the target {rule.target:+.4f}: not closed, parked "
            "(an effect of the target's size is not ruled out)")


def _tiered(rule: Rule, question: dict[str, list[Pair]], flags: list[str], mean_pair: Pair | None) -> Verdict:
    """adopt-cheap and explore (module docstring): one decision pair, the tier's outcome, rule 6 first."""
    prim = question.get(rule.primary) or []
    if not prim:
        raise ValueError(f"no {rule.primary} pair: the rule cannot be evaluated")
    chk = (question.get(rule.check) or []) if rule.check else []
    if rule.check and not chk:
        raise ValueError(f"no {rule.check} pair (the rule's check set)")
    sub = rule.tier == "explore" and getattr(rule, "subset", None)
    dec = (question.get(subset_key(rule)) or []) if sub else prim
    if sub and not dec:
        raise ValueError(f"no pair on the declared subset {rule.subset}")
    if rule.mean_interval:
        if mean_pair is None:
            raise ValueError("rule.mean_interval: no seed-matched mean pair")
        dp = mean_pair
    elif len(dec) == 1:
        dp = dec[0]
    else:
        raise ValueError(f"tier {rule.tier} on {len(dec)} seeds needs the seed-matched mean (mean_interval)")
    reasons = [f"tier {rule.tier}, target {rule.target:+.4f}",
               f"{rule.primary} arm - control " + ", ".join(f"seed {p.seed}: {p.d:+.4f} +-{p.half:.4f}" for p in prim)]
    if sub:
        reasons.append(f"on the declared subset ({rule.subset}) " + ", ".join(f"seed {p.seed}: {p.d:+.4f} +-"
                                                                              f"{p.half:.4f}" for p in dec))
    if rule.mean_interval:
        reasons.append(f"seed-matched mean {dp.d:+.4f} +-{dp.half:.4f}")
    if chk:
        reasons.append(f"{rule.check} " + ", ".join(f"seed {p.seed}: {p.d:+.4f} +-{p.half:.4f}" for p in chk))
    for p in prim:
        if abs(p.d) > rule.rule6_delta:
            flags.append(f"|{p.text()}| > {rule.rule6_delta}")
    if rule.tier == "adopt-cheap":
        delta = rule.delta
        assert delta is not None, "adopt-cheap states its margin (spec.validate)"
        v, why = PW.cheap_outcome(dp.d, dp.half, delta)
        harm = [p for p in chk if p.d - p.half < -delta]
        lost = [p for p in prim if p.below]          # a seed's pair wholly below 0 is never non-inferior
        if v == "ADOPTED" and lost:
            v, why = "NOT ADOPTED", f"{why}; but {len(lost)} {rule.primary} pair(s) wholly below 0"
        elif v == "ADOPTED" and harm:
            v, why = "NOT ADOPTED", f"{why}; but {len(harm)} {rule.check} pair(s) with the lower end below -{rule.delta}"
    else:
        # a loss anywhere parks it: on the subset, on the whole primary set (a subset gain must not hide a whole-set
        # loss: I-349's width split, -.100 on ob-val) or on the check set
        v, why = PW.explore_outcome(dp.d, dp.half, rule.target, any(p.below for p in dec + prim + chk))
    reasons.append(why)
    return Verdict("UNDECIDED" if flags else v, v, reasons, flags)
