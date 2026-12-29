"""`cuneiform compare RUN_A RUN_B` (IDEAS I-518; the owner's request in I-479): two reads of the same tablets compared
without gold, as the owner did by hand for a provisional checkpoint's preview (2026-12-05). Nothing is scored: this
says where two models read alike and where they differ, not which is right.

Alignment is by content, never by line label: one model finding an extra line shifts every label after it (matching
by label gave a false 16% agreement on P492014). Signs: each surface's signs, its lines in the reader's order, are
aligned as one sequence (difflib, no junk heuristic): equal runs are signs read alike, a replaced run of equal length
is 1:1 substitutions (swapped), the rest is read by one model only. Lines (--lines): each surface's lines are paired
to maximise the signs they share (a dynamic programme over the two line lists; a line that shares nothing with the
other side stands alone), then shown side by side with their mean confidence.

  default   per run: tablets, lines, signs, mean confidence (and PROVISIONAL when the read was made with a provisional
            checkpoint: `cuneiform setup --provisional`); the tablets only one run holds; signs read alike,
            substituted, only by A, only by B; the mean confidence of each side where they agree and where they
            substitute; the confident disagreements (a substitution both sides read at >= CONFIDENT)
  --signs   the same by sign type (numeral: N(SIGN); compound: |...|; plain), the most common substitutions and
            one-side-only signs, and the confident disagreements listed
  --lines   every tablet's surfaces, lines aligned by content, side by side
  --tablet P (repeatable): only these tablets."""
from __future__ import annotations

import difflib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform import predstore as PS, provisional as PV


if TYPE_CHECKING:
    from collections.abc import Iterable

CONFIDENT = 0.8


class CompareError(Exception):
    pass


@dataclass(frozen=True)
class Line:
    surface: str
    label: str
    signs: tuple[str, ...]
    conf: tuple[float | None, ...]

    @property
    def mean(self) -> float | None:
        xs = [c for c in self.conf if c is not None]
        return sum(xs) / len(xs) if xs else None


def lines_of(pred: dict[str, Any]) -> list[Line]:
    """A tablet's predicted lines (predstore's prediction), confidences per sign (None where the run has none or
    their count differs from the signs')."""
    out = []
    for ln in pred["lines"]:
        signs = tuple((ln.get("atf") or "").split())
        conf = [None if c is None else float(c) for c in (ln.get("sign_conf") or [])]
        col = ln.get("column")
        surf = ln["surface"] + ("" if col in (None, "", "0", 0) else f" col {col}")
        out.append(Line(surf, str(ln.get("label") or ""), signs,
                        tuple(conf) if len(conf) == len(signs) else (None,) * len(signs)))
    return out


def load(run_dir: Path, only: Iterable[str] | None = None) -> dict[str, list[Line]]:
    if PS.layout(run_dir) is None:
        raise CompareError(f"{run_dir} holds no prediction")
    return {p: lines_of(pr) for p, pr in PS.preds(run_dir, only).items()}



def kind(sign: str) -> str:
    return "numeral" if "(" in sign else "compound" if sign.startswith("|") else "plain"


@dataclass
class Tally:
    """The signs of two reads, aligned: (sign, conf A, conf B) alike; (sign A, sign B, conf A, conf B, tablet)
    substituted; (sign, conf, tablet) only on one side."""
    agree: list[tuple[str, float | None, float | None]] = field(default_factory=list)
    subs: list[tuple[str, str, float | None, float | None, str]] = field(default_factory=list)
    only_a: list[tuple[str, float | None, str]] = field(default_factory=list)
    only_b: list[tuple[str, float | None, str]] = field(default_factory=list)


def by_surface(lines: list[Line]) -> dict[str, list[Line]]:
    out: dict[str, list[Line]] = {}
    for ln in lines:
        out.setdefault(ln.surface, []).append(ln)
    return out


def tally(a: dict[str, list[Line]], b: dict[str, list[Line]]) -> Tally:
    """The sign alignment of every tablet both reads hold, surface by surface."""
    t = Tally()
    for pid in sorted(set(a) & set(b)):
        sa, sb = by_surface(a[pid]), by_surface(b[pid])
        for surf in sorted(set(sa) | set(sb)):
            xa = [(s, c) for ln in sa.get(surf, []) for s, c in zip(ln.signs, ln.conf)]
            xb = [(s, c) for ln in sb.get(surf, []) for s, c in zip(ln.signs, ln.conf)]
            sm = difflib.SequenceMatcher(None, [x[0] for x in xa], [x[0] for x in xb], autojunk=False)
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op == "equal":
                    t.agree += [(xa[i][0], xa[i][1], xb[j][1]) for i, j in zip(range(i1, i2), range(j1, j2))]
                elif op == "replace" and i2 - i1 == j2 - j1:
                    t.subs += [(xa[i][0], xb[j][0], xa[i][1], xb[j][1], pid)
                               for i, j in zip(range(i1, i2), range(j1, j2))]
                else:
                    t.only_a += [(xa[i][0], xa[i][1], pid) for i in range(i1, i2)]
                    t.only_b += [(xb[j][0], xb[j][1], pid) for j in range(j1, j2)]
    return t


def pair_lines(la: list[Line], lb: list[Line]) -> list[tuple[Line | None, Line | None, int]]:
    """The lines of one surface paired by content: (line A, line B, signs shared), in order, maximising the signs
    shared; a line sharing no sign with its counterpart stands alone (None on the other side)."""
    def shared(x: Line, y: Line) -> int:
        return sum(m.size for m in difflib.SequenceMatcher(None, x.signs, y.signs, autojunk=False).get_matching_blocks())
    n, m = len(la), len(lb)
    s = [[shared(la[i], lb[j]) for j in range(m)] for i in range(n)]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + s[i - 1][j - 1] if s[i - 1][j - 1] else -1)
    out: list[tuple[Line | None, Line | None, int]] = []
    i, j = n, m
    while i or j:
        if i and j and s[i - 1][j - 1] and dp[i][j] == dp[i - 1][j - 1] + s[i - 1][j - 1]:
            out.append((la[i - 1], lb[j - 1], s[i - 1][j - 1]))
            i, j = i - 1, j - 1
        elif j and (not i or dp[i][j] == dp[i][j - 1]):
            out.append((None, lb[j - 1], 0))
            j -= 1
        else:
            out.append((la[i - 1], None, 0))
            i -= 1
    return out[::-1]


def mean(xs: Iterable[float | None]) -> str:
    v = [x for x in xs if x is not None]
    return f"{sum(v) / len(v):.2f}" if v else "n/a"


def share(k: int, n: int) -> str:
    return f"{k}/{n} = {k / n:.0%}" if n else f"{k}/0"


def run_line(tag: str, name: str, reads: dict[str, list[Line]], prov: dict[str, Any] | None) -> str:
    lines = [ln for v in reads.values() for ln in v]
    return (f"{tag} {name}: {len(reads)} tablets, {len(lines)} lines, {sum(len(ln.signs) for ln in lines)} signs, mean "
            f"confidence {mean(c for ln in lines for c in ln.conf)}"
            + (f"  PROVISIONAL ({PV.describe(prov)}; information only)" if prov is not None else ""))


def rated(subs: list[tuple[str, str, float | None, float | None, str]]) -> list[tuple[str, str, float, float, str]]:
    """The substitutions both runs gave a confidence for."""
    return [(a, b, ca, cb, p) for a, b, ca, cb, p in subs if ca is not None and cb is not None]


def summary(t: Tally) -> list[str]:
    na, nb = len(t.agree) + len(t.subs) + len(t.only_a), len(t.agree) + len(t.subs) + len(t.only_b)
    both = [x for x in rated(t.subs) if min(x[2], x[3]) >= CONFIDENT]
    more = [x for x in rated(t.subs) if x[3] > x[2]]
    return [(f"signs read alike {len(t.agree)} (of A's {share(len(t.agree), na)}, of B's {share(len(t.agree), nb)}); "
             f"substituted {len(t.subs)}; only A {len(t.only_a)}; only B {len(t.only_b)}"),
            (f"mean confidence where alike: A {mean(x[1] for x in t.agree)}, B {mean(x[2] for x in t.agree)}; where "
             f"substituted: A {mean(x[2] for x in t.subs)}, B {mean(x[3] for x in t.subs)} (B the more confident in "
             f"{share(len(more), len(rated(t.subs)))}); only A {mean(x[1] for x in t.only_a)}, only B "
             f"{mean(x[1] for x in t.only_b)}"),
            f"confident disagreements (a substitution both read at >= {CONFIDENT}): {len(both)} of {len(t.subs)}"]


def sign_details(t: Tally) -> list[str]:
    out = ["by sign type (A's sign; B's for only B):"]
    out += [f"  {k:<9} alike {sum(kind(x[0]) == k for x in t.agree):>5}  substituted "
            f"{sum(kind(x[0]) == k for x in t.subs):>5}  only A {sum(kind(x[0]) == k for x in t.only_a):>5}  "
            f"only B {sum(kind(x[0]) == k for x in t.only_b):>5}" for k in ("numeral", "compound", "plain")]
    out.append("most common substitutions (A -> B): " + ", ".join(
        f"{a}->{b} {n}" for (a, b), n in Counter((x[0], x[1]) for x in t.subs).most_common(12)))
    out += [f"most common {nm}: " + ", ".join(f"{s} {n}" for s, n in Counter(x[0] for x in xs).most_common(12))
            for nm, xs in (("only A", t.only_a), ("only B", t.only_b))]
    conf = sorted((x for x in rated(t.subs) if max(x[2], x[3]) >= CONFIDENT), key=lambda x: -max(x[2], x[3]))
    out.append(f"confident disagreements (either side >= {CONFIDENT}): {len(conf)}")
    out += [f"  {x[4]}  A {x[0]:<16} {x[2]:.2f}   B {x[1]:<16} {x[3]:.2f}" for x in conf[:30]]
    return out


def line_details(a: dict[str, list[Line]], b: dict[str, list[Line]]) -> list[str]:
    def show(tag: str, ln: Line) -> str:
        c = ln.mean
        return f"    {tag} {ln.label:>5} [{'  - ' if c is None else f'{c:.2f}'}] {' '.join(ln.signs)}"
    out: list[str] = []
    for pid in sorted(set(a) & set(b)):
        sa, sb = by_surface(a[pid]), by_surface(b[pid])
        for surf in sorted(set(sa) | set(sb)):
            out.append(f"{pid} {surf}")
            for x, y, k in pair_lines(sa.get(surf, []), sb.get(surf, [])):
                out += [show("A", x)] if x else []
                out += [show("B", y) + (f"   ({k} alike)" if x else "   (B only)")] if y else []
                out += ["          (A only)"] if x and not y else []
    return out


def report(a_dir: Path, b_dir: Path, tablets: list[str] | None, lines: bool, signs: bool) -> str:
    a, b = load(a_dir, tablets), load(b_dir, tablets)
    out = [run_line("A", a_dir.name, a, PV.of(a_dir)), run_line("B", b_dir.name, b, PV.of(b_dir))]
    common = set(a) & set(b)
    if not common:
        raise CompareError(f"{a_dir.name} and {b_dir.name} hold no tablet in common")
    lone = [f"only {k}: {', '.join(sorted(x))}" for k, x in (("A", set(a) - common), ("B", set(b) - common)) if x]
    out.append(f"tablets compared: {len(common)}" + (f" (not compared: {'; '.join(lone)})" if lone else ""))
    t = tally(a, b)
    out += summary(t)
    out += sign_details(t) if signs else []
    out += line_details(a, b) if lines else []
    return "\n".join(out)


def find_run(name: str, runs: Path) -> Path:
    """A run by its name in RUNS, or a run folder's path."""
    p = Path(name)
    d = p if p.is_dir() else runs / name
    if not d.is_dir():
        raise CompareError(f"no read {name} in {runs}")
    return d

