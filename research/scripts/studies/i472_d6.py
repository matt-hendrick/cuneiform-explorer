"""I-472 | Joint decision scenarios, not a gate. Replay with python -m scripts.studies.i472_d6."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist

import numpy as np

OLD = ("ur3", "ob", "mb", "nb", "na")
NEW = ("oakk", "ed3", "oa", "lb", "ach")
# Every vector is [original 5, equal-five mean, additions]. Values in absolute F1.
BASE = np.array([.0019, .0022, .006 * sqrt(56 / 55), .0024, .0024])
FLOOR = np.array([.003, .003, .005, .003, .005])
GOAL = np.array([.010, .010, .020, .010, .020, .010] + [.020] * 5)
Z = np.array([1.96] * 6 + [NormalDist().inv_cdf(.995)] * 5)
HARM, HOURS = .005, 139.


@dataclass(frozen=True)
class Scenario:
    spread: float = 1.
    floor: float = 1.
    common: bool = True
    se150: float = .0075


def endpoints(a):
    return np.column_stack((a[:, :5], a[:, :5].mean(axis=1), a[:, 5:]))


@dataclass
class Noise:
    """Tablet draw shared even with the screening pair. Independent arm runs."""
    se: np.ndarray
    floor: np.ndarray
    first: np.ndarray
    second: np.ndarray
    follow: np.ndarray
    width: np.ndarray

    @classmethod
    def draw(cls, scenario, n):
        rng = np.random.default_rng(472)
        se = np.r_[BASE, scenario.se150 * np.sqrt(150 / np.array([150, 150, 150, 150, 75]))]
        floor = np.r_[FLOOR, [.005] * 5]
        tablet = endpoints(rng.normal(size=(n, 10)) * se)

        def arm():
            return endpoints(rng.normal(size=(n, 1 if scenario.common else 10)) * floor * scenario.spread)

        first = tablet + arm() - arm()
        a, b, c, d = arm(), arm(), arm(), arm()
        second = tablet + a - b
        follow = (second + (tablet + c - d)) / 2
        # Two repeats each of treatment and control. Sample variance within arm, averaged.
        pooled_var = ((a - c)**2 + (b - d)**2) / 4
        sd = np.insert(floor, 5, FLOOR.mean()) * scenario.floor
        se_all = np.insert(se, 5, np.linalg.norm(BASE) / 5)
        width = Z * np.sqrt(se_all**2 + np.maximum(sd**2, pooled_var))
        return cls(se_all, sd, first, second, follow, width)


def screen(y, noise):
    def half(k):
        return Z * np.sqrt(noise.se**2 + 2 * noise.floor**2 / k)

    reached = y >= GOAL
    forecast = (y >= GOAL / 2) & (y + half(1) >= GOAL) & (half(2) < GOAL) & (half(3) < GOAL)
    return reached, reached | forecast


def decisions(y, noise, effect):
    reached, passed = screen(y, noise)
    original = passed[:, :6].any(1)
    added = passed[:, 6:]
    go = original | added.any(1)
    loss = (y[:, :5] <= -HARM).any(1)
    diagnostic = loss & ~go
    mu = noise.follow + effect
    lower = mu - noise.width
    evidence = original & (lower[:, 5] > 0)
    veto = lower[:, :5] <= -HARM
    safe = evidence & ~veto.any(1)
    practical = safe & (mu[:, 5] >= GOAL[5])
    clear = practical & ~loss & (y[:, 5] > 0)
    new = (lower[:, 6:] > 0) & (mu[:, 6:] >= GOAL[6:])
    wins = new & added
    skip = futile(noise, effect, original, added) & go & ~loss
    if np.any(skip & (evidence | wins.any(1))):
        raise ArithmeticError("stop discarded evidence or a new-period win")
    return {
        "A": reached.any(1), "old": original, "new": added.any(1), "go": go, "diagnostic": diagnostic,
        "evidence": evidence, "safe": safe, "practical": practical, "clear": clear, "any": wins.any(1),
        "both": clear & wins.any(1), "skip": skip, "oldOnlyStop": ~original & added.any(1),
        "fullGo": original | reached[:, 6:].any(1), "fullWin": (new & reached[:, 6:]).any(1),
        "opposite": original & (y[:, 5] * mu[:, 5] < 0),
        "adverse": original & ((mu[:, :5] + noise.width[:, :5]) <= -HARM).any(1),
        **{p: wins[:, i] for i, p in enumerate(NEW)},
        **{p: evidence & veto[:, i] for i, p in enumerate(OLD)},
    }


def futile(noise, effect, original, added):
    """Upper bound on each achievable lower endpoint. Grant zero tablet error and ignore practical bars."""
    best = noise.second + effect - (Z - sqrt(2)) * noise.floor
    return (~original | (best[:, 5] <= 0)) & ~(added & (best[:, 6:] > 0)).any(1)


def fixed(noise, effect):
    """Precommitted alternative. Use the same two follow-up pairs, no screening pair or adaptive selection."""
    mu = noise.follow + effect
    lower = mu - noise.width
    first = noise.second + effect
    last = 2 * mu - first
    primary = (lower[:, 5] > 0) & (mu[:, 5] >= GOAL[5]) & (lower[:, :5] > -HARM).all(1)
    clear = primary.copy()
    for pair in (first, last):
        clear &= (pair[:, 5] > 0) & (pair[:, :5] > -HARM).all(1)
    win = (lower[:, 6:] > 0) & (mu[:, 6:] >= GOAL[6:])
    return {"fx": primary, "fxClear": clear, "fxAny": win.any(1), "fxBoth": clear & win.any(1)}


def simulate(noise, old, new):
    effect = np.array([*old, np.mean(old), *new])
    stats = decisions(noise.first + effect, noise, effect) | fixed(noise, effect)
    result = {name: 100 * value.mean() for name, value in stats.items()}
    result.update(hours=HOURS * (1 + 2 * stats["go"].mean()), extra=2 * HOURS * stats["diagnostic"].mean(),
                  saved=HOURS * stats["skip"].mean(), fullSaved=2 * HOURS * (stats["go"] & ~stats["fullGo"]).mean(),
                  coverMean=100 * (np.abs(noise.follow[:, 5]) <= noise.width[:, 5]).mean(),
                  coverUr=100 * (np.abs(noise.follow[:, 0]) <= noise.width[:, 0]).mean())
    return result


def grid():
    for v in (0, .005, .010, .015, .020):
        for u in (0, .020):
            yield f"{v:.3f}-{u:.3f}", [v] * 5, [u] * 5
    for i, p in enumerate(OLD):
        for loss in (-.005, -.010):
            old = [.015] * 5
            old[i] = loss
            yield f"{p}{loss:.3f}", old, [.020] * 5
    for i in (0, 4):
        new = [0.] * 5
        new[i] = .020
        yield NEW[i], [0.] * 5, new
    yield "large", [0.] * 5, [.040] * 5
    yield "adverse", [-.005] * 5, [.040] * 5


def main():
    modes = {"base": Scenario(), "double": Scenario(spread=2), "both": Scenario(2, 2),
             "independent": Scenario(common=False), "precise": Scenario(se150=.0024)}
    header = True
    for name, scenario in modes.items():
        noise = Noise.draw(scenario, 100_000)
        for label, old, new in grid():
            result = simulate(noise, old, new)
            if header:
                print("mode,scenario," + ",".join(result))
                header = False
            print(name, label, *(f"{v:.3f}" for v in result.values()), sep=",")


if __name__ == "__main__":
    main()
