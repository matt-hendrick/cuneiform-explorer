"""Gate tiers and the power of a decision rule (IDEAS I-354; owner 2026-12-01; README, "Key protocol rules").

Every decision rule declares one of three tiers, which says how much evidence the decision needs:
  explore         continue an idea when its point estimate on the declared subset is promising: at least half the
                  stated target effect (EXPLORE_BAR), with no pair wholly below 0. Outcomes CONTINUE, NOT YET, PARK;
                  never "closed". PARK when a pair lies wholly below 0 or the widened interval's upper end is below the
                  target (the target is ruled out at this alpha); NOT YET otherwise.
  adopt-cheap     read-time steps, data cleanup, small fixes: a non-inferiority test. ADOPTED when the difference is
                  above 0 and the widened interval's lower end is at or above -delta (NONINF_DELTA, .005, unless the
                  rule states another margin), plus a quick rule-7 review before the change is merged; else NOT
                  ADOPTED.
  adopt-headline  models of record, recipes, headline numbers: the strict rule (the widened interval, with the spread
                  between training runs, lies wholly above 0; two seeds; a rule-7 review).

The widened interval is the library's: d +- 1.96 sqrt(SE^2 + 2 sigma^2), SE the paired tablet-bootstrap standard
error of the pooled sign-F1 difference and sigma the spread between training runs on the set (widened_pairs.SIGMA_BY_SET;
0 for a read-time change of one model).

The power estimator: the smallest true effect a rule passes with probability POWER (.80) at alpha .05 (the 95%
interval), from the tablet-level noise of a paired comparison on the set. That noise comes from a reference pair of
existing reads of the set (REF_PAIRS: two training runs of one recipe where they exist), by the same paired bootstrap
as widened_pairs.gate (se_bootstrap) or by the delta method from the per-tablet counts (se_delta; the two agree to a few
per cent). Under the alternative the estimate is normal with standard deviation sqrt(SE^2 + V_train) for the
seed-matched mean of k seeds per arm, while the rule's interval keeps the per-pair widening sqrt(SE^2 + 2 sigma^2)
(steps.seeds_mean_gate: the conservative side). The tablet SE is never divided by the seed count: every seed is read
on the same tablets, so their tablet sampling error is shared (I-631). V_train (train_var) is the training variance of
the mean: 2 sigma^2 / k for k independent matched pairs, sigma^2 (1 + 1/k) when one control is reused by k arms, and in
general the covariance of the distinct runs under their signed weights. So, with t = 1.96 sqrt(SE^2 + 2 sigma^2) and
s = sqrt(SE^2 + V_train):
  adopt-headline  passes when d > t                      detectable = t + z_power s
  adopt-cheap     passes when d > max(0, t - delta)     detectable = max(0, t - delta) + z_power s
  explore         continues when d >= max(EXPLORE_BAR target, target - t) (the upper end must reach the target:
                  explore_outcome parks below it, I-630)   detectable = z_power s / (1 - EXPLORE_BAR), the smallest target
                  whose explore test continues with probability POWER when the true effect equals the target (the
                  upper-end condition does not bind there while t >= z_power s, which holds since t >= 1.96 s)
A spec whose target is below its rule's detectable effect is refused unless it states why it accepts the low power.
The analytic power ignores the explore rule's per-pair loss vetoes and the conditional second seed; simulate_explore
runs the rule itself (I-631) and the job's power check prints both.

Pooling (pool): when a change applies to every period, the paired tablet differences of several periods' sets are
pooled into one weighted difference, sum_s w_s (F1_arm,s - F1_ctl,s), with a bootstrap that resamples tablets within
each set, and widened for the training spread: independent per-period models add 2 sum_s w_s^2 sigma_s^2; one model
reading every set (shared) adds 2 (sum_s w_s sigma_s)^2. The weights are stated: "equal" (1 / number of sets), "gold"
(each set's share of the visible gold signs, as if the sets were one), or explicit numbers."""
from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt
from typing import TYPE_CHECKING

import numpy as np

from .pooled import sign_f1

if TYPE_CHECKING:
    from typing import Any
    from collections.abc import Sequence

TIERS = ("explore", "adopt-cheap", "adopt-headline")
OUTCOMES = {"explore": ("CONTINUE", "NOT YET", "PARK"),
            "adopt-cheap": ("ADOPTED", "NOT ADOPTED"),
            "adopt-headline": ("ADOPTED", "DATA ADOPTED, NO GAIN CLAIMED", "NOT ADOPTED", "CANDIDATE")}
NONINF_DELTA = .005          # the owner's non-inferiority margin for adopt-cheap (2026-12-01)
EXPLORE_BAR = .5             # explore continues when the point estimate reaches this share of the target
ALPHA, POWER = .05, .80
Z_ALPHA = 1.96               # two-sided 95%: the library's widened interval
Z_POWER = 0.8416212335729143  # the normal quantile at POWER

# Reference pairs (IDEAS I-354): per set, two existing reads whose paired tablet differences stand for a comparison's
# tablet-level noise on that set. Two training runs of one recipe where they exist (their difference is noise alone);
# else the closest pair, said so. A forward version (evalsets.FORWARD_OF) uses its base set's pair on the tablets
# they share. A spec may name its own (ReadSet.power_ref), e.g. a read-time change of one model. A member that is the
# set's read of record is named RECORD, and ref_pair reads the run from cuneiform.records (one source: IDEAS I-396);
# tests/jobs/test_power_ref_pairs.py checks that the two members of every pair are still read alike.
RECORD = "<the set's read of record>"
REF_PAIRS = {
    "ob-val": ("ob-val.ob-face-22.detr-lmv2-crops2", "ob-val.ob-face-22r1.detr-lmv2-crops2",
               "two seeds of ob-face-22 (one recipe)"),
    "ob-genres-valv3": ("ob-genres-valv3.ob-face-28.detr-lmv3-b05-up2-edgeLBT",
                        "ob-genres-valv3.ob-face-29.detr-lmv3-b05-up2-edgeLBT",
                        "I-268's control and arm (batching only; +.006, far inside its interval): no seed pair read"),
    "nb-ebl-val": ("nb-ebl-val.nb-face-00.a0.3-b1", "nb-ebl-val.nb-face-00r1.a0.3-b1",
                   "two seeds of nb-face-00 (one recipe; §86's NB sigma)"),
    "mb-val3v3": ("mb-val3v3.mp-face-04m.detr-mblm3b-blank1-bands-up2",
                  "mb-val3v3.mp-face-04mr1.detr-mblm3b-blank1-bands-up2",
                  "I-321's two control seeds on mp-face-01m (one recipe)"),
    "ur3-val-read": (RECORD, "ur3-val-read.ur3-face-12d3.detr-lm",
                     "two seeds of ur3-face-12d: its read of record and seed 3's (§86 item 97)"),
    "na-val": ("na-val-seld.na-face-00.detr-lmna2-a0.3-b1", RECORD,
               ("na-face-00 and na-val's read of record, na-face-01 (two recipes: no NA seed pair exists, so this "
                "overstates the noise)")),
}


def ref_pair(code: str) -> tuple[str, str, str]:
    """(run A, run B, why) of CODE's reference pair (REF_PAIRS; KeyError when it has none), RECORD read as the set's
    read of record from cuneiform.records (which raises when the set has none)."""
    from . import records as RC
    a, b, why = REF_PAIRS[code]
    rec = str(RC.read_of_record(code)["run"]) if RECORD in (a, b) else ""
    return (rec if a == RECORD else a, rec if b == RECORD else b, why)


def _phi(x: float) -> float:
    return .5 * (1 + erf(x / sqrt(2)))


def check_tier(tier: str) -> None:
    if tier not in TIERS:
        raise ValueError(f"tier {tier!r}: one of {', '.join(TIERS)}")


def se_bootstrap(ctl: np.ndarray, arm: np.ndarray, draws: int = 5000, seed: int = 0) -> float:
    """The paired tablet-bootstrap SE of F1(arm) - F1(ctl) (count rows, one per tablet, same order), as widened_pairs.gate:
    DRAWS resamples of the tablets, seed SEED."""
    ctl, arm = np.asarray(ctl, float), np.asarray(arm, float)
    if ctl.shape != arm.shape or not len(ctl):
        raise ValueError(f"paired rows needed (ctl {ctl.shape}, arm {arm.shape})")
    B = np.random.default_rng(seed).integers(0, len(ctl), (draws, len(ctl)))
    return float(np.std([sign_f1(arm[b]) - sign_f1(ctl[b]) for b in B]))


def _f1_tot(t: np.ndarray) -> float:
    P = t[1] / max(1e-12, t[0]); R = t[3] / max(1e-12, t[2])
    return 2 * P * R / max(1e-12, P + R)


def se_delta(ctl: np.ndarray, arm: np.ndarray) -> float:
    """The SE of F1(arm) - F1(ctl) by the delta method: the set's per-tablet covariance of the eight counts, through the
    gradient of the pooled difference at the mean tablet (no resampling; the bootstrap's large-sample value)."""
    x = np.hstack([np.asarray(ctl, float)[:, :4], np.asarray(arm, float)[:, :4]])
    n = len(x)
    if n < 2:
        raise ValueError("the delta method needs two or more tablets")
    m = x.mean(0)

    def diff(v: np.ndarray) -> float:
        return _f1_tot(v[4:]) - _f1_tot(v[:4])
    g = np.zeros(8)
    for j in range(8):
        h = max(1e-6, abs(m[j]) * 1e-6)
        up, dn = m.copy(), m.copy()
        up[j] += h; dn[j] -= h
        g[j] = (diff(up) - diff(dn)) / (2 * h)
    cov = np.cov(x, rowvar=False, ddof=0)
    return float(sqrt(max(0.0, g @ cov @ g) / n))


def rule_sd(se: float, sigma: float) -> float:
    """The standard deviation the rule's interval is built on (per pair): sqrt(SE^2 + 2 sigma^2)."""
    return sqrt(se ** 2 + 2 * sigma ** 2)


def train_var(sigma: float, ctl_runs: Sequence[str], arm_runs: Sequence[str], *, rho: float = 0.0,
              sigma_arm: float | None = None) -> float:
    """The training variance of mean(ARM_RUNS) - mean(CTL_RUNS) (I-631): position i of the two lists is seed i's
    matched pair. Each distinct run name is one training draw with standard deviation SIGMA (a control) or SIGMA_ARM
    (an arm; default SIGMA): a name repeated (a control shared by several arms) is one run carrying its summed weight,
    so its whole variance, never divided by the seed count. A matched arm and control are correlated RHO (0: their
    training draws are independent). k distinct matched pairs give (sA^2 + sC^2 - 2 rho sA sC) / k; one shared control
    and k arms give sC^2 + sA^2 / k. A run in both roles, unequal lists or an impossible correlation stop."""
    if not ctl_runs or len(ctl_runs) != len(arm_runs):
        raise ValueError(f"one control per arm, position by position ({len(ctl_runs)} controls, {len(arm_runs)} arms)")
    if set(ctl_runs) & set(arm_runs):
        raise ValueError(f"runs in both roles: {sorted(set(ctl_runs) & set(arm_runs))}")
    if not -1 <= rho <= 1:
        raise ValueError(f"rho {rho}: a correlation")
    sa = sigma if sigma_arm is None else sigma_arm
    k = len(arm_runs)
    names = list(dict.fromkeys([*ctl_runs, *arm_runs]))
    ix = {n: i for i, n in enumerate(names)}
    w = np.zeros(len(names)); sd = np.zeros(len(names))
    for c, a in zip(ctl_runs, arm_runs):
        w[ix[c]] -= 1 / k; w[ix[a]] += 1 / k
        sd[ix[c]], sd[ix[a]] = sigma, sa
    corr = np.eye(len(names))
    for c, a in set(zip(ctl_runs, arm_runs)):
        corr[ix[c], ix[a]] = corr[ix[a], ix[c]] = rho
    if np.linalg.eigvalsh(corr).min() < -1e-12:
        raise ValueError(f"rho {rho} with a control shared by {k} arms is not a valid correlation")
    cov = corr * np.outer(sd, sd)
    return float(max(0.0, w @ cov @ w))


def _design(seeds: int, controls: int | None) -> tuple[list[str], list[str]]:
    """Run names of SEEDS arms against CONTROLS distinct controls (None or SEEDS: matched; 1: one shared)."""
    if seeds < 1:
        raise ValueError(f"seeds {seeds}: at least 1")
    controls = seeds if controls is None else controls
    if controls not in (1, seeds):
        raise ValueError(f"controls {controls}: 1 (shared) or {seeds} (one per seed)")
    return [f"c{i % controls}" for i in range(seeds)], [f"a{i}" for i in range(seeds)]


def true_sd(se: float, sigma: float, seeds: int = 1, *, controls: int | None = None, rho: float = 0.0) -> float:
    """The standard deviation of the seed-matched mean of SEEDS seeds per arm: sqrt(SE^2 + train_var), the tablet SE
    whole (shared by every seed) and the training variance of the mean for CONTROLS distinct controls (None: one per
    seed, matched; 1: one shared) at matched correlation RHO. The default is sqrt(SE^2 + 2 sigma^2 / seeds)."""
    c, a = _design(seeds, controls)
    return sqrt(se ** 2 + train_var(sigma, c, a, rho=rho))


def mean_uncertainty(se: float, sigma: float, ctl_runs: Sequence[str], arm_runs: Sequence[str], *,
                     rho: float = 0.0) -> dict[str, Any]:
    """The uncertainty of a seed-matched mean, kept apart (I-631): SE the tablet SE of the mean (the synchronized
    bootstrap of every run: steps.seeds_mean_gate), SIGMA the training spread per run. Returns the tablet SE; the
    training SD of the mean (train_var over the distinct runs); the 95% half-width of the mean, calibrated
    (1.96 sqrt(SE^2 + train_var)); the training SD of one fresh pair; the 95% half-width for what a single fresh pair
    would show on this population (the mean's whole uncertainty plus the fresh pair's own training variance; the
    tablet SE enters once, being the estimate's: a fresh pair's population-level effect, not its read on these same
    tablets, where SE^2 would cancel, nor on new tablets, where it would enter twice); and the rule's half-width (the per-pair widening the decision uses,
    1.96 sqrt(SE^2 + 2 sigma^2), unchanged so past verdicts reproduce)."""
    tv = train_var(sigma, ctl_runs, arm_runs, rho=rho)
    tp = train_var(sigma, ["c"], ["a"], rho=rho)
    return {"se_tablet": se, "sd_train_mean": sqrt(tv), "half_mean": Z_ALPHA * sqrt(se ** 2 + tv),
            "sd_train_pair": sqrt(tp), "half_fresh_pair": Z_ALPHA * sqrt(se ** 2 + tv + tp),
            "half_rule": Z_ALPHA * rule_sd(se, sigma), "pairs": len(arm_runs),
            "controls": len(set(ctl_runs)), "arms": len(set(arm_runs)), "rho": rho}


def bar(tier: str, se: float, sigma: float, *, delta: float | None = None, target: float | None = None) -> float:
    """The point estimate the TIER's rule needs to pass (adopt, or for explore continue)."""
    check_tier(tier)
    t = Z_ALPHA * rule_sd(se, sigma)
    if tier == "adopt-headline":
        return t
    if tier == "adopt-cheap":
        if delta is None:
            raise ValueError("adopt-cheap needs its margin delta")
        return max(0.0, t - delta)
    if target is None or target <= 0:
        raise ValueError("explore needs a target effect > 0")
    return max(EXPLORE_BAR * target, target - t)      # explore_outcome parks when d + half < target (I-630)


def detectable(tier: str, se: float, sigma: float, *, seeds: int = 1, delta: float | None = None,
               power: float = POWER) -> float:
    """The smallest true effect the TIER's rule passes with probability POWER (for explore: the smallest target; inf
    when the upper-end condition alone keeps the power below POWER)."""
    check_tier(tier)
    zp = Z_POWER if power == POWER else _z(power)
    s = true_sd(se, sigma, seeds)
    if tier == "explore":
        # at effect = target the explore rule continues with probability phi(min(target / 2, t) / s): the upper-end
        # term t binds only when t < z_power s
        return float("inf") if Z_ALPHA * rule_sd(se, sigma) < zp * s else zp * s / (1 - EXPLORE_BAR)
    return bar(tier, se, sigma, delta=delta) + zp * s


def power_at(tier: str, effect: float, se: float, sigma: float, *, seeds: int = 1, delta: float | None = None,
             target: float | None = None) -> float:
    """The probability the TIER's rule passes when the true effect is EFFECT (explore: with the stated TARGET), from
    the normal approximation of the deciding estimate (explore: no per-pair veto or conditional seed; simulate_explore
    for those)."""
    s = true_sd(se, sigma, seeds)
    return 1 - _phi((bar(tier, se, sigma, delta=delta, target=target) - effect) / s)


@dataclass(frozen=True)
class ExploreDesign:
    """An explore rule as a job runs it, for simulate_explore: TARGET; the deciding set's single-pair tablet SE and
    the SIGMA its intervals carry; SEEDS always trained; the seed-gate outcomes that train one more seed
    (SECOND_SEED_ON, empty: none); the gate's EQUIV; RULE6_DELTA (None: no rule-6 hold counted); CHECKS, (SE, SIGMA,
    EFFECT) of each other set whose pairs veto (the check set, the whole primary set beside a subset)."""
    target: float
    se: float
    sigma: float
    seeds: int = 1
    second_seed_on: tuple[str, ...] = ()
    equiv: float | None = None
    rule6_delta: float | None = None
    checks: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.target <= 0:
            raise ValueError("explore needs a target effect > 0")
        if self.seeds < 1:
            raise ValueError(f"seeds {self.seeds}: at least 1")
        bad = [o for o in self.second_seed_on if o not in ("gain", "loss", "null", "ambiguous")]
        if bad:
            raise ValueError(f"second_seed_on: {bad} (gain, loss, null, ambiguous)")


@dataclass(frozen=True)
class Truth:
    """What simulate_explore assumes beyond the rule: the true training SD (SIGMA_TRUE; None: the design's sigma),
    the correlation of the seeds' tablet errors (TABLET_CORR: 1, the default, the card's rule that the seeds share
    their tablets) and of a matched arm's and control's training draws (RHO)."""
    sigma_true: float | None = None
    tablet_corr: float = 1.0
    rho: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.tablet_corr <= 1:
            raise ValueError(f"tablet_corr {self.tablet_corr}: in [0, 1]")
        if not -1 <= self.rho <= 1:
            raise ValueError(f"rho {self.rho}: a correlation")


def _sim_pairs(x: ExploreDesign, effect: float, tr: Truth, draws: int,
               rng: np.random.Generator) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Every possible pair's d per set (deciding set first; draws x seeds), and the deciding set's per-run F1 shifts
    of arm and control (for the measured spread)."""
    st = x.sigma if tr.sigma_true is None else tr.sigma_true
    if x.sigma == 0 and st > 0:
        raise ValueError("sigma 0 with sigma_true > 0: the checks' training spread cannot be scaled")
    scale = st / x.sigma if x.sigma > 0 else 0.0
    kmax = x.seeds + (1 if x.second_seed_on else 0)
    za = rng.standard_normal((draws, kmax))
    zc = tr.rho * za + sqrt(1 - tr.rho ** 2) * rng.standard_normal((draws, kmax))
    ds, runs = [], []
    for sej, sgj, ej in [(x.se, x.sigma, effect), *x.checks]:
        shared = rng.standard_normal((draws, 1)) * sej * sqrt(tr.tablet_corr)
        own = rng.standard_normal((draws, kmax, 2)) * sej * sqrt((1 - tr.tablet_corr) / 2)
        ds.append(ej + shared + own[..., 0] - own[..., 1] + sgj * scale * (za - zc))
        runs.append((st * za + own[..., 0], st * zc + own[..., 1]))
    return ds, runs[0][0], runs[0][1]


def simulate_explore(x: ExploreDesign, effect: float, truth: Truth | None = None, draws: int = 100_000,
                     seed: int = 0) -> dict[str, float]:
    """The explore rule X as the job applies it (rule._tiered, job.py's seed scheduling) at true effect EFFECT, by
    simulation (I-631, from I-630's audit). Per draw: x.seeds matched pairs, plus one more seed when the seed gate on
    the first pair (widened_pairs.gate with the set's sigma and equiv: gain or loss when |d| > half + 1.5 sigma, null when
    |d| + half <= equiv, else ambiguous) gives one of x.second_seed_on; each pair's d = EFFECT + tablet error (SD
    x.se, correlated TRUTH.tablet_corr across seeds) + its arm's and control's training draws (SD truth.sigma_true,
    correlation truth.rho). With more than one pair the decision is the seed-matched mean (Rule.mean_interval): tablet
    SE se sqrt((1 + (n-1) tablet_corr) / n), widened per pair by max(sigma, the measured spread) where the job
    measures one (two or more seeds always trained: steps.measured_sigma over every trained seed; here on the
    deciding tablets, while the job measures it on the whole primary set). PARK when any pair (deciding set or a
    check) lies wholly below 0 or the decision's upper end is below the target; CONTINUE when d >= EXPLORE_BAR
    target; NOT YET otherwise. A check's tablet errors are independent of the deciding set's, its training draws the
    same standardized draws (one model reads every set) scaled by its sigma. A deciding-set pair with |d| >
    rule6_delta holds the verdict (rule 6; the provisional verdict stands). The gate reads the deciding set: with a
    declared subset the job gates on the whole primary set, a joint input this does not model. Returns the shares of
    CONTINUE, NOT YET, PARK (provisional), of CONTINUE with no rule-6 hold, of draws that train the extra seed, and
    the mean number of pairs."""
    tr = truth or Truth()
    ds, f1a, f1c = _sim_pairs(x, effect, tr, draws, np.random.default_rng(seed))
    d0, h0 = ds[0], Z_ALPHA * rule_sd(x.se, x.sigma)
    a1 = np.abs(d0[:, 0])
    gate = np.where(a1 > h0 + 1.5 * x.sigma, np.where(d0[:, 0] > 0, "gain", "loss"), "ambiguous").astype(object)
    if x.equiv is not None:
        gate = np.where((gate == "ambiguous") & (a1 + h0 <= x.equiv), "null", gate)
    second = np.isin(gate, list(x.second_seed_on))
    n = np.where(second, x.seeds + 1, x.seeds)
    used = np.arange(d0.shape[1])[None, :] < n[:, None]
    m = np.where(used, d0, 0).sum(1) / n
    sg = np.full(draws, float(x.sigma))
    if x.seeds >= 2:          # job.py measures the spread only when two or more seeds are always trained
        sg = np.maximum(sg, np.sqrt((_svar(f1a, used, n) + _svar(f1c, used, n)) / 2))
    hm = Z_ALPHA * np.sqrt(x.se ** 2 * (1 + (n - 1) * tr.tablet_corr) / n + 2 * sg ** 2)
    below = np.zeros(draws, bool)
    for dj, (sej, sgj, _e) in zip(ds, [(x.se, x.sigma, 0.0), *x.checks]):
        below |= (used & (dj + Z_ALPHA * rule_sd(sej, sgj) < 0)).any(1)
    park = below | (m + hm < x.target)            # (m + hm < 0 implies it: the target is > 0)
    cont = ~park & (m >= EXPLORE_BAR * x.target)
    hold = (used & (np.abs(d0) > (np.inf if x.rule6_delta is None else x.rule6_delta))).any(1)
    return {"continue": float(cont.mean()), "not_yet": float((~park & ~cont).mean()), "park": float(park.mean()),
            "continue_no_hold": float((cont & ~hold).mean()), "second_seed": float(second.mean()),
            "pairs": float(n.mean()), "draws": float(draws)}


def _svar(f: np.ndarray, used: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Each draw's sample variance over its trained seeds (USED; N of them)."""
    mu = np.where(used, f, 0).sum(1) / n
    return (np.where(used, f - mu[:, None], 0) ** 2).sum(1) / (n - 1)


STAGED_SCREENS = ("A", "B", "A|B", "A|upper", "mean", "all")


@dataclass(frozen=True)
class StagedDesign:
    """A staged multi-stratum comparison as one decision, for simulate_staged (I-631, for I-472; the owner's
    2026-12-13 decision; notebook/reports/I-472_decision.md is the pilot). Strata (periods) have tablet SEs SE, the
    per-run training SD floors the rule carries SIGMA and useful gains USEFUL; the primary effect is their equal mean,
    whose floor is the strata floors' mean (one model reads every stratum: perfectly shared shifts, the conservative
    planning value) and whose useful gain is MEAN_USEFUL. One matched pair screens; when SCREEN passes, REPEATS fresh
    independent matched pairs confirm (the screening pair is kept out of confirmation). SCREEN, over the strata and the
    mean with the calibrated half-widths h(k) = 1.96 sqrt(SE^2 + train_var(floor, k pairs)):
      A        the mean or any stratum reaches its useful gain
      B        any of them reaches half its useful gain, its h(1) upper end reaches the useful gain and the forecasts
               h(REPEATS) and h(REPEATS + 1) are below it (the interval still permits a useful effect that the
               follow-ups can resolve)
      A|B      either (the pilot's screen)
      A|upper  A, or the mean's h(1) upper end reaches MEAN_USEFUL
      mean     the mean reaches MEAN_USEFUL
      all      always confirm (a fixed 1 + REPEATS pairs)
    Confirmation, on the repeats' mean with the calibrated mean interval (tablet SE whole, never divided by the
    seed count; training variance train_var over the REPEATS independent pairs, its SD the larger of the floor and
    the spread measured over the repeats, pooled over arm and control): evidence when the mean's lower end is above
    0; safe when every stratum's lower end is above -HARM; a practical pass when evidence, safe and the repeats'
    observed mean reaches ADOPT_BAR (a bar on the estimate, not on the lower end; evidence alone already forces the
    mean above 1.96 sqrt(SE_mean^2 + train_var), so a lower bar is inert; negative disables it). A screening pair with a stratum at
    or below -HARM and no screen pass is a harm-only repeat: costed and reported apart, never counted as efficacy.
    HOURS_PAIR prices one matched pair (I-472_periods.md: 142.72 GPU-h, reads excluded)."""
    se: tuple[float, ...]
    sigma: tuple[float, ...]
    useful: tuple[float, ...]
    mean_useful: float = .010
    adopt_bar: float = .010
    harm: float = .005
    screen: str = "A|B"
    repeats: int = 2
    hours_pair: float = 142.72

    def __post_init__(self) -> None:
        if not self.se or not len(self.se) == len(self.sigma) == len(self.useful):
            raise ValueError(f"one se, sigma and useful gain per stratum ({len(self.se)}, {len(self.sigma)}, "
                             f"{len(self.useful)})")
        if min(self.se) < 0 or min(self.sigma) < 0 or min(self.useful) <= 0 or self.mean_useful <= 0:
            raise ValueError("se and sigma >= 0, useful gains > 0")
        if self.harm <= 0:
            raise ValueError(f"harm {self.harm}: a tolerable loss > 0")
        if self.screen not in STAGED_SCREENS:
            raise ValueError(f"screen {self.screen!r}: one of {STAGED_SCREENS}")
        if self.repeats < 2:
            raise ValueError(f"repeats {self.repeats}: at least 2 (the spread is measured over the repeats)")


def _pairs(k: int) -> tuple[list[str], list[str]]:
    return [f"c{i}" for i in range(k)], [f"a{i}" for i in range(k)]


def _best_lower(x1: np.ndarray, floor: np.ndarray, se: np.ndarray, minimum: float) -> np.ndarray:
    """The largest lower end two repeats can reach once the first shows X1, over every second result whose mean
    reaches MINIMUM (I-472_decision.md, "Bound"): with the second at x1 + 2q the mean is x1 + q and the pooled
    two-run spread is at least |q| / sqrt 2, so the lower end is at most x1 + q - 1.96 sqrt(SE^2 + max(floor, |q| /
    sqrt 2)^2), concave in q with its peak at max(sqrt 2 floor, 2 SE / sqrt(1.96^2 - 2)). The bound falls as SE
    grows, so it holds only when the final interval's tablet SE is at least SE (SE 0: always)."""
    q = np.maximum(np.maximum(sqrt(2) * floor, 2 * se / sqrt(Z_ALPHA ** 2 - 2)), minimum - x1)
    return x1 + q - Z_ALPHA * np.sqrt(se ** 2 + np.maximum(floor ** 2, q ** 2 / 2))


@dataclass(frozen=True)
class StagedTruth:
    """What simulate_staged assumes beyond the rule: each stratum's true per-run training SD (SIGMA_TRUE; None: the
    design's floors) and the correlation of a run's standardized training shifts across strata (PERIOD_CORR: 1, one
    shift moves every stratum; 0, independent). Arm and control draws are independent."""
    sigma_true: tuple[float, ...] | None = None
    period_corr: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.period_corr <= 1:
            raise ValueError(f"period_corr {self.period_corr}: in [0, 1]")


def simulate_staged(x: StagedDesign, effect: float | Sequence[float], truth: StagedTruth | None = None,
                    draws: int = 200_000, seed: int = 0) -> dict[str, float]:
    """The staged decision X (StagedDesign) at true per-stratum gains EFFECT (one number: every stratum), by
    simulation (I-631). Each stratum's tablet error (SD se, independent across strata) is shared by every pair; each
    run's training shift per stratum follows TRUTH (StagedTruth). Returns shares of draws: screen (go), harm_only (a
    screening stratum at or below -harm without go), evidence, safe_evidence and passed (practical) among go;
    diag_pass, a harm-only repeat that would pass practically (reported, never efficacy); first_harm_pass, go and
    passed though the screening pair showed a stratum at or below -harm; veto_j, go and evidence with stratum j's
    lower end at or below -harm; reversals among go (screening mean > 0 and repeats' mean < 0, and the reverse);
    hours, the expected GPU-hours of the efficacy path, and harm_hours, the extra for automatic harm-only repeats.
    With two repeats, optional stopping after the first follow-up: stop_evidence skips the last pair when the mean's
    lower end can no longer clear 0 (_best_lower), stop_practical when it can no longer clear 0 with the mean at
    adopt_bar or a stratum can no longer clear -harm, granting the final interval no tablet SE (the pilot's robust
    bound: the job's tablet SE is estimated after the last pair); the *_known keys assume the planning tablet SE
    exact instead (optimistic). Each is replayed against the full decision (lost_*: skipped draws that would have
    passed; an implementation check, since the simulated SE is fixed) and its hours saved (save_*) are counted only
    when nothing is lost (NaN otherwise). The bound needs the job to measure each spread on the same tablets as d
    (the mean's from each run's equal-mean F1)."""
    tr = truth or StagedTruth()
    period_corr = tr.period_corr
    ns = len(x.se)
    se, fl, use = np.asarray(x.se, float), np.asarray(x.sigma, float), np.asarray(x.useful, float)
    st = fl if tr.sigma_true is None else np.asarray(tr.sigma_true, float)
    eff = np.broadcast_to(np.asarray(effect, float), (ns,))
    if st.shape != (ns,):
        raise ValueError(f"sigma_true: one per stratum ({ns})")
    rng = np.random.default_rng(seed)
    w = np.full(ns, 1 / ns)
    npair = 1 + x.repeats
    e = rng.standard_normal((draws, ns)) * se

    def shifts() -> np.ndarray:
        g = rng.standard_normal((draws, npair, 1))
        own = rng.standard_normal((draws, npair, ns))
        return (sqrt(period_corr) * g + sqrt(1 - period_corr) * own) * st

    fa, fc = shifts(), shifts()
    d = eff + e[:, None, :] + fa - fc                                    # (draws, pair, stratum)

    def with_mean(a: np.ndarray) -> np.ndarray:
        return np.concatenate([a, (a @ w)[..., None]], -1)

    d, fa, fc = with_mean(d), with_mean(fa), with_mean(fc)
    se_a = np.r_[se, sqrt(float(((w * se) ** 2).sum()))]
    fl_a, use_a = np.r_[fl, w @ fl], np.r_[use, x.mean_useful]

    def half(k: int) -> np.ndarray:
        return Z_ALPHA * np.sqrt(se_a ** 2 + train_var(1.0, *_pairs(k)) * fl_a ** 2)

    d1 = d[:, 0]
    a = (d1 >= use_a).any(1)
    b = ((d1 >= use_a / 2) & (d1 + half(1) >= use_a) & (half(x.repeats) < use_a)
         & (half(x.repeats + 1) < use_a)).any(1)
    go = {"A": a, "B": b, "A|B": a | b, "A|upper": a | (d1[:, -1] + half(1)[-1] >= use_a[-1]),
          "mean": d1[:, -1] >= use_a[-1], "all": np.ones(draws, bool)}[x.screen]
    harm1 = (d1[:, :ns] <= -x.harm).any(1)
    harm_only = harm1 & ~go
    r = d[:, 1:].mean(1)
    meas = np.sqrt((fa[:, 1:].var(1, ddof=1) + fc[:, 1:].var(1, ddof=1)) / 2)
    tv = train_var(1.0, *_pairs(x.repeats))
    lower = r - Z_ALPHA * np.sqrt(se_a ** 2 + tv * np.maximum(fl_a, meas) ** 2)
    evidence = lower[:, -1] > 0
    safe = (lower[:, :ns] > -x.harm).all(1)
    passed = evidence & safe & (r[:, -1] >= x.adopt_bar)
    ngo = max(1, int(go.sum()))
    out = {"screen": go.mean(), "harm_only": harm_only.mean(), "evidence": (go & evidence).mean(),
           "safe_evidence": (go & evidence & safe).mean(), "passed": (go & passed).mean(),
           "diag_pass": (harm_only & passed).mean(), "first_harm_pass": (harm1 & go & passed).mean(),
           "rev_pos_neg": (go & (d1[:, -1] > 0) & (r[:, -1] < 0)).sum() / ngo,
           "rev_neg_pos": (go & (d1[:, -1] < 0) & (r[:, -1] > 0)).sum() / ngo,
           "pairs": 1 + x.repeats * go.mean(), "hours": x.hours_pair * (1 + x.repeats * go.mean()),
           "harm_hours": x.hours_pair * x.repeats * harm_only.mean()}
    out |= {f"veto_{j}": (go & evidence & (lower[:, j] <= -x.harm)).mean() for j in range(ns)}
    if x.repeats == 2:
        if tv != 1.0:         # _best_lower's bound is for the mean of two matched pairs: train_var 2 s^2 / 2
            raise RuntimeError(f"train_var of two matched pairs is {tv}, not 1")
        x1 = d[:, 1]
        # the robust bound grants the final interval no tablet SE (the job's SE is a bootstrap estimate that includes
        # the skipped pair, not known when stopping); _known: the planning SE assumed exact, an optimistic bound
        for tag, sk in (("", np.zeros_like(se_a)), ("_known", se_a)):
            no_evid = _best_lower(x1[:, -1], fl_a[-1], sk[-1], -np.inf) <= 0
            no_bar = _best_lower(x1[:, -1], fl_a[-1], sk[-1], x.adopt_bar) <= 0
            no_safe = (_best_lower(x1[:, :ns], fl_a[:ns], sk[:ns], -np.inf) <= -x.harm).any(1)
            for mode, stop, would in (("evidence", no_evid, evidence), ("practical", no_bar | no_safe, passed)):
                skip = go & stop
                lost = (skip & would).mean()
                out |= {f"stop_{mode}{tag}": skip.mean(), f"lost_{mode}{tag}": lost,
                        f"save_{mode}{tag}": x.hours_pair * skip.mean() if lost == 0 else float("nan")}
    return {k: float(v) for k, v in out.items()} | {"draws": float(draws)}


def explore_rule_text(x: ExploreDesign) -> str:
    """The job's power-check line for an explore rule (I-631): simulate_explore at the target and at half of it on
    the deciding set's reference noise; information beside the analytic check, which decides whether the spec runs."""
    res = []
    for eff in (x.target, x.target / 2):
        r = simulate_explore(x, eff, draws=20_000)
        res.append(f"at {eff:+.4f} CONTINUE {r['continue']:.2f} ({r['continue_no_hold']:.2f} with no rule-6 hold), "
                   f"PARK {r['park']:.2f}, {r['pairs']:.2f} pairs")
    return ("the explore rule simulated (upper end, per-pair vetoes"
            + (", the conditional extra seed" if x.second_seed_on else "") + "; not modelled: check-set and "
            "whole-set vetoes, the gate, spread and rule-6 flags read on the whole primary set beside a subset, "
            "zero-score and wrong-tablet flags): "
            + "; ".join(res))


def mean_uncertainty_text(half: float, sigma: float, ctl_runs: Sequence[str], arm_runs: Sequence[str]) -> str:
    """The seed-matched mean's uncertainty kept apart, for steps.mean_pair (I-631; mean_uncertainty, training draws
    independent): the tablet SE (recovered from the rule's HALF and SIGMA), the training SD of the mean over the
    distinct runs (a shared control counts once, whole), the calibrated 95% half-width of the mean, and a single fresh
    pair's; information only, the rule's interval decides."""
    se = max(0.0, (half / Z_ALPHA) ** 2 - 2 * sigma ** 2) ** .5
    u = mean_uncertainty(se, sigma, ctl_runs, arm_runs)
    return (f"uncertainty apart (information; the rule's +-{u['half_rule']:.4f} decides): tablet SE {se:.4f}; "
            f"training SD of the mean {u['sd_train_mean']:.4f} ({u['pairs']} pair(s), {u['controls']} distinct "
            f"control(s), {u['arms']} arm(s), independent draws); the mean +-{u['half_mean']:.4f}; a single fresh "
            f"pair +-{u['half_fresh_pair']:.4f}")


def _z(p: float) -> float:
    """The standard normal quantile at P (bisection on _phi; exact enough for a printed power)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _phi(mid) < p else (lo, mid)
    return (lo + hi) / 2


@dataclass(frozen=True)
class Power:
    """The power check of one comparison."""
    set: str
    n_tablets: int
    se: float
    sigma: float
    seeds: int
    tier: str
    detectable: float
    target: float
    power_at_target: float
    source: str

    @property
    def ok(self) -> bool:
        return self.target >= self.detectable

    def text(self) -> str:
        return (f"{self.set} ({self.n_tablets} tablets; tablet SE {self.se:.4f} from {self.source}; sigma "
                f"{self.sigma}; {self.seeds} seed(s) per arm): "
                + (f"explore continues with power {POWER:.2f} on a target of {self.detectable:+.4f} or more"
                   if self.tier == "explore" else
                   f"{self.tier} detects {self.detectable:+.4f} at alpha {ALPHA}, power {POWER:.2f}")
                + f"; target {self.target:+.4f} (power there {self.power_at_target:.2f}): "
                + ("can see it" if self.ok else "UNDERPOWERED"))


def check(code: str, ctl: np.ndarray, arm: np.ndarray, *, sigma: float, tier: str, target: float, seeds: int,
          delta: float | None, source: str) -> Power:
    """The power check of a comparison on CODE from a reference pair's count rows (CTL, ARM)."""
    se = se_bootstrap(ctl, arm)
    det = detectable(tier, se, sigma, seeds=seeds, delta=delta)
    pw = power_at(tier, target, se, sigma, seeds=seeds, delta=delta, target=target)
    return Power(code, len(ctl), se, sigma, seeds, tier, det, target, pw, source)


# ---- outcomes per tier ----------------------------------------------------------------------------------------------
def cheap_outcome(d: float, half: float, delta: float) -> tuple[str, str]:
    """adopt-cheap's non-inferiority: (ADOPTED | NOT ADOPTED, why)."""
    lo = d - half
    if d > 0 and lo >= -delta:
        return "ADOPTED", (f"{d:+.4f} > 0 and the widened lower end {lo:+.4f} >= -{delta}: non-inferior (a quick "
                           "rule-7 review before the merge)")
    return "NOT ADOPTED", (f"{d:+.4f}" + (" <= 0" if d <= 0 else "") + (f"; the widened lower end {lo:+.4f} < -{delta}"
                                                                        if lo < -delta else ""))


def explore_outcome(d: float, half: float, target: float, any_below: bool = False) -> tuple[str, str]:
    """explore's outcome: (CONTINUE | NOT YET | PARK, why). Never closed."""
    if any_below or d + half < 0:
        return "PARK", f"{d:+.4f} +-{half:.4f}: a loss (a pair wholly below 0)"
    if d + half < target:
        return "PARK", (f"{d:+.4f} +-{half:.4f}: the upper end {d + half:+.4f} is below the target {target:+.4f} "
                        "(the target is ruled out on this subset; parked, not closed)")
    if d >= EXPLORE_BAR * target:
        return "CONTINUE", f"{d:+.4f} >= {EXPLORE_BAR} x the target {target:+.4f}: promising"
    return "NOT YET", (f"{d:+.4f} < {EXPLORE_BAR} x the target {target:+.4f}, and the target is not ruled out "
                       f"(upper end {d + half:+.4f})")


def headline_outcome(d: float, half: float) -> tuple[str, str]:
    """adopt-headline's strict rule on one (mean) pair: (ADOPTED | NOT ADOPTED | UNDECIDED, why)."""
    if d - half > 0:
        return "ADOPTED", f"{d:+.4f} +-{half:.4f} lies wholly above 0 (two seeds and a rule-7 review still needed)"
    if d + half < 0:
        return "NOT ADOPTED", f"{d:+.4f} +-{half:.4f} lies wholly below 0"
    return "UNDECIDED", f"{d:+.4f} +-{half:.4f} does not clear 0"


def outcome(tier: str, d: float, half: float, *, target: float | None = None, delta: float | None = None,
            any_below: bool = False) -> tuple[str, str]:
    """The TIER's outcome for one (mean) pair d +- half: for a decide function (a trunk spec) or a re-check."""
    check_tier(tier)
    if tier == "explore":
        if target is None:
            raise ValueError("explore needs its target")
        return explore_outcome(d, half, target, any_below)
    if tier == "adopt-cheap":
        if delta is None:
            raise ValueError("adopt-cheap needs its margin delta")
        return cheap_outcome(d, half, delta)
    return headline_outcome(d, half)


# ---- pooling across periods -----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Stratum:
    """One set's paired count rows (control, arm: one row per tablet, same order) and its training spread."""
    set: str
    ctl: np.ndarray
    arm: np.ndarray
    sigma: float


def weights_of(strata: list[Stratum], weights: str | Sequence[float]) -> list[float]:
    """The stated weights: "equal", "gold" (each set's share of the visible gold signs), or numbers (one per set,
    normalised to sum 1). No default (rule 4)."""
    if weights == "equal":
        w = [1.0] * len(strata)
    elif weights == "gold":
        w = [float(np.asarray(s.ctl, float)[:, 2].sum()) for s in strata]
    elif isinstance(weights, (list, tuple)) and len(weights) == len(strata):
        w = [float(x) for x in weights]
    else:
        raise ValueError(f"weights {weights!r}: 'equal', 'gold' or one number per set")
    if any(x < 0 for x in w) or sum(w) <= 0:
        raise ValueError(f"weights {w}: non-negative, not all 0")
    return [x / sum(w) for x in w]


def pool(strata: list[Stratum], weights: str | Sequence[float], spread: str, draws: int = 5000, seed: int = 0) -> dict[str, Any]:
    """The pooled paired difference over several sets: d = sum_s w_s (F1(arm_s) - F1(ctl_s)), its SE from a bootstrap
    that resamples tablets within each set (DRAWS, seed SEED), and the half-width widened for the training spread,
    SPREAD "independent" (one model per period: 2 sum w^2 sigma^2) or "shared" (one model reads every set:
    2 (sum w sigma)^2)."""
    if not strata:
        raise ValueError("nothing to pool")
    if spread not in ("independent", "shared"):
        raise ValueError(f"spread {spread!r}: independent or shared")
    w = weights_of(strata, weights)
    rng = np.random.default_rng(seed)
    per, boot = [], np.zeros(draws)
    for s, ws in zip(strata, w):
        c, a = np.asarray(s.ctl, float), np.asarray(s.arm, float)
        if c.shape != a.shape or not len(c):
            raise ValueError(f"{s.set}: paired rows needed")
        B = rng.integers(0, len(c), (draws, len(c)))
        bs = np.array([sign_f1(a[b]) - sign_f1(c[b]) for b in B])
        boot += ws * bs
        per.append({"set": s.set, "weight": round(ws, 4), "d": float(sign_f1(a) - sign_f1(c)),
                    "se": float(bs.std()), "sigma": s.sigma, "n_tablets": len(c)})
    d = sum(ws * p["d"] for ws, p in zip(w, per))
    se = float(boot.std())
    var_t = (2 * sum((ws * s.sigma) ** 2 for ws, s in zip(w, strata)) if spread == "independent"
             else 2 * sum(ws * s.sigma for ws, s in zip(w, strata)) ** 2)
    half = Z_ALPHA * sqrt(se ** 2 + var_t)
    return {"d": float(d), "se": se, "half": float(half), "lo": float(d - half), "hi": float(d + half),
            "weights": weights if isinstance(weights, str) else [float(x) for x in weights], "spread": spread,
            "sets": per}
