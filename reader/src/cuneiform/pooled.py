"""Pooled precision, recall and F1, the headline metric of every report (README, "Key protocol rules"): counts summed
over the tablets first, then P = matched predicted / predicted, R = matched visible gold / visible gold. Moved here
(IDEAS I-259) from eight copies in scripts/metrics (paired_ci, seed_gate, by_kind, mb_report, nb_test_report,
face_any_order: `prf` / `f1` on tablet count rows; reading_eval and word_eval: `score` on word Counters), each now an
import of these, the same arithmetic in the same order."""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import numpy as np


def sign_prf(a: np.ndarray) -> tuple[float, float, float]:
    """(P, R, F1) of tablet count rows a[:, :4] = (predicted, matched predicted, visible gold, matched visible), as
    scorecache.tablet_scores returns them; extra columns are ignored."""
    P = a[:, 1].sum() / max(1, a[:, 0].sum()); R = a[:, 3].sum() / max(1, a[:, 2].sum())
    return P, R, 2 * P * R / max(1e-9, P + R)


def sign_f1(a: np.ndarray) -> float:
    """Pooled F1 of tablet count rows (sign_prf's third value)."""
    return sign_prf(a)[2]


def word_counts(pred: dict[str, Counter[str]], gold: dict[str, tuple[Counter[str], Counter[str]]]) -> tuple[int, int, int, int]:
    """(matched predicted, predicted, matched visible gold, visible gold) of one tablet under today's word score
    (word_prf): PRED predicted words per surface, GOLD per surface (all words, visible words), as gold_words_of."""
    pm = pv = rm = gv = 0
    for surf in set(pred) | set(gold):
        p = pred.get(surf, Counter()); ga, gvis = gold.get(surf, (Counter(), Counter()))
        pm += sum(min(c, ga[w]) for w, c in p.items()); pv += sum(p.values())
        rm += sum(min(c, gvis[w]) for w, c in p.items()); gv += sum(gvis.values())
    return pm, pv, rm, gv


def prf_of_counts(pm: float, pv: float, rm: float, gv: float) -> tuple[float, float, float]:
    """(P, R, F1) of pooled word counts (word_counts, fragment_word_counts)."""
    P, R = pm / max(1, pv), rm / max(1, gv)
    return P, R, 2 * P * R / max(1e-9, P + R)


def word_prf(pairs: Iterable[tuple[dict[str, Counter[str]], dict[str, tuple[Counter[str], Counter[str]]]]]) -> tuple[float, float, float]:
    """Pooled word (P, R, F1) over [(predicted words per surface -> Counter, gold per surface -> (all words Counter,
    visible words Counter))]: precision against all gold words of the surface, recall of its visible ones."""
    t = [0, 0, 0, 0]
    for pred, gold in pairs:
        t = [a + b for a, b in zip(t, word_counts(pred, gold), strict=True)]
    return prf_of_counts(*t)


def _max_matching(pred: Counter[str], targets: Sequence[tuple[str, ...]]) -> int:
    """The most gold words matched one to one by predicted words: PRED the predicted words (a Counter), TARGETS one
    tuple per gold word of the forms it accepts (one or two). A gold word with one form takes its matches first (some
    maximum matching does so: a prediction moved from a two-form word to an unmatched one-form word keeps the size);
    the two-form words are then matched on what is left by augmenting paths (Kuhn), so the count is the maximum."""
    left = Counter(pred)
    n = 0
    for (f,), k in Counter(t for t in targets if len(t) == 1).items():
        m = min(k, left[f]); left[f] -= m; n += m
    doubles = [t for t in targets if len(t) > 1]
    held: dict[str, list[int]] = {}

    def augment(i: int, seen: set[str]) -> bool:
        for f in doubles[i]:
            if f in seen or left[f] + len(held.get(f, ())) == 0:
                continue
            seen.add(f)
            if left[f] > 0:
                left[f] -= 1; held.setdefault(f, []).append(i)
                return True
            for j_at, j in enumerate(held[f]):
                if augment(j, seen):
                    held[f][j_at] = i
                    return True
        return False

    return n + sum(augment(i, set()) for i in range(len(doubles)))


def fragment_word_counts(pred: Mapping[str, Counter[str]], gold: Mapping[str, Sequence[tuple[str, str | None]]]) -> tuple[int, int, int, int]:
    """(matched predicted, predicted, matched gold, gold) of one tablet under the fragment-aware word score (IDEAS
    I-552): PRED predicted words per surface, GOLD per surface [(word, visible part or None)] (reading.gold_word_forms_of).
    Each gold word accepts its visible part or the whole word, and is matched at most once (a maximum one-to-one
    matching per surface, so no prediction counts twice and no gold word is matched twice). Recall is over the gold
    words with a visible part (wholly restored words are left out, as in word_prf; a word with a gap written in it,
    a-...-ta, is in, its visible part a-ta, where word_prf leaves it out); precision is against every gold word, a
    wholly restored one accepting only its whole word (as in word_prf)."""
    pm = pv = rm = gv = 0
    for surf in set(pred) | set(gold):
        p = pred.get(surf, Counter()); g = gold.get(surf, [])
        forms = [(w,) if v is None or v == w else (v, w) for w, v in g]
        pm += _max_matching(p, forms); pv += sum(p.values())
        rm += _max_matching(p, [f for f, (_w, v) in zip(forms, g, strict=True) if v is not None])
        gv += sum(v is not None for _w, v in g)
    return pm, pv, rm, gv


def fragment_word_prf(pairs: Iterable[tuple[Mapping[str, Counter[str]], Mapping[str, Sequence[tuple[str, str | None]]]]]) -> tuple[float, float, float]:
    """Pooled (P, R, F1) of the fragment-aware word score (fragment_word_counts) over [(predicted, gold forms)]."""
    t = [0, 0, 0, 0]
    for pred, gold in pairs:
        t = [a + b for a, b in zip(t, fragment_word_counts(pred, gold), strict=True)]
    return prf_of_counts(*t)
