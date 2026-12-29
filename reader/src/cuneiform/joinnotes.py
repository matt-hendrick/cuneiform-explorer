"""Same-object links stated in eBL notes (IDEAS I-252, I-309, I-320): note_links_v3 reads the joins and equations a note
states between museum numbers (cuneiform.museumkeys' v3 keys), by note rule (NOTE_RULES: "v3", "v3b", the default,
"v3c" and "v3d"). Pure functions of the note's text; cuneiform.evalsets re-exports the public names."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import TYPE_CHECKING

from .museumkeys import numbers_v3

if TYPE_CHECKING:
    from collections.abc import Iterable

# eBL notes: joins ("+ K.6116", "(+) Sm.814", "K.3874 + K.17933 ... all transliterated here", "joins K.20260") and
# equations ("1848,0720.121 = K.12398 = BM.139436"). Duplicates ("// K.1808+") and parallels ("l.23 = BM.51367+ ii 15")
# are not joins: a "+" or "=" between two numbers joins those two only, and a leading "+" joins the note's own fragment
# only at the start of a clause. A clause with a hedge ("?", possibly, probably, perhaps, maybe, quasi, "when number
# verified" ...) gives hedged links; a clause that denies a join ("no join", "not the same tablet", "(No [SC])") or
# speaks of a photo mismatch gives none. "X joins Y" with X another number links X and Y, not the note's fragment
# ("CBS.16: ... BM.36193 [EJ], joins BM.35892": a Philadelphia tablet does not join a London one).
_NOTE_SPLIT = re.compile(r"\n|;|//|(?<=[a-z\]\)]{2})\.\s+(?=[A-Z(])")
_NOTE_HEDGE = re.compile(r"\?|possib|probab|perhaps|maybe|\bmay\b|\bmight\b|likely|eventual|vermutlich|quasi|"
                         r"if correct|not sure|uncertain|\bseems?\b|suggest|propos|verif|verfi|\bcheck|unclear|not certain", re.I)
_NOTE_DENY = re.compile(r"\bno\s+join|\bnot\s+(?:a\s+|an\s+)?(?:physical\s+)?join|does\s*n[o']t\s+join|\bnot\s+(?:the\s+)?"
                        r"same\s+tablet|\bNo!|\(\s*No\b|\bNo\s*\[|\bnot\s+part\s+of|\breject|\bcontra\b|\bwrong(?:ly)?\b|"
                        r"\berror\b|mismatch", re.I)
_NOTE_JOIN_WORD = re.compile(r"\bjoin(?:s|ed|ing)?\b(?:\s+(?:to|with))?|same\s+tablet\s+as", re.I)
_NOTE_HERE = re.compile(r"\b(?:transliterated|included|incorporated|added|given)\s+here\b", re.I)
_NOTE_LEAD = re.compile(r"(?:^|[,:\]\)]|\.\s)\s*(?:(?:possibly|probably|perhaps|maybe|prob\.|poss\.|also|and)\s+)*"
                        r"(?:\+\s?/\s?\(\+\)|\(\+\)\s?/\s?\+|\(\+\)|\+)\s*\??\s*$", re.I)
_NOTE_CONNECT = re.compile(r"\s*(?:\+\s?/\s?\(\+\)|\(\+\)\s?/\s?\+|\(\+\??\)|\+\s*\+|\+\?|\+)\s*\??\s*")
_NOTE_PAREN_LEAD = re.compile(r"\(\+\??\)\s*\??\s*$")      # "vDijk's edition (+)1883,0118.693": "(+)" is a join anywhere
_NOTE_LIST = re.compile(r"(?:\s|,|\band\b|\[[^\]]{0,40}\]|\(\+\)|\+|\?|/)*", re.I)
# v3b (IDEAS I-302): a list after a join word may also name who made each join in parentheses ("Further joins K.7282
# (Eric Schmidtchen), K.12131 (Eric Schmidtchen), K.19432 (Eric Schmidtchen)"): v3 stopped at the first "(Name)", so
# K.16825's joins to K.12131 and to na-val's K.19432 were dropped. A parenthesised name is one to four capitalised words
# or initials with no digit, accented letters included ("(Eric Schmidtchen)", "(EJ)", "(R.B.)", "(W. G. Lambert)",
# "(Jiménez/Mitto)"); "(or possibly ...)", "(o 20'-23')", "(= K.4608)" and a manuscript siglum ("(B)", "(MS B)",
# "(Ms. B)", "(Text A)") are not names and still end the list.
_NOTE_W = r"(?:[A-ZÀ-ÖØ-ÞĀ-Ž][A-Za-zÀ-ÖØ-öø-ÿĀ-ž'’\-]*\.?|van|von|de|der|den)"
_NOTE_NAME = (r"(?-i:\((?![A-Z]\))(?!(?:MSS?|Mss?|Text)\.?\s)\s?" + _NOTE_W + r"(?:\s?/?\s?" + _NOTE_W
              + r"){0,4}\s?\))")
_NOTE_LIST_V3B = re.compile(r"(?:\s|,|\band\b|\[[^\]]{0,40}\]|" + _NOTE_NAME + r"|\(\+\)|\+|\?|/)*", re.I)
# v3c (IDEAS I-309, FINDINGS §95): the join statements v3b dropped, from the I-231 review (§92) and a survey of the
# 2,038 note clauses whose numbers v3b links to nothing (rule 8). Museum twins v6 reads it; NOTE_RULE stays v3b.
#   - numbers are read with key rule v3b ("may be same tablet as 1879,0708.318, Rm 2 121": v3 read Rm.2);
#   - pieces named together are linked to each other, not only to the note's fragment: "See K.19702, K.19704, K.19703
#     for possible joins" (K.2873's note) makes K.19703 a possible twin of K.19702 and K.19704, with the clause's hedge
#     (a join is one object: pieces joined to one fragment are pieces of one tablet);
#   - "same tablet" with the numbers before it ("Rm II 121 and 1879,0708.96 might be same tablet", "K.5806, K.16252
#     and K.17271 also likely part of the same tablet", "K.3908 same tablet?"), and "same tablet, no join" is no
#     denial (it says the pieces do not touch);
#   - more join words: "part of", "same object / manuscript / Ms. as", "may / might / probably belong to", "join w.",
#     and every join word of a clause, not only the first ("Probably same tablet as K.2467+ and maybe a sandwich join
#     to Rm-II.480");
#   - more list material after a join word: "&", ":", "also", hedge adverbs ("joins most likely K.3707", hedged) and
#     a parenthesised publication ("same tablet as K.8142 (BAM 524) and K.6198+ (BAM 530+)");
#   - a list closed by a join mark ("BM.41843, BM.41950, BM.42050, maybe +/(+)?", "Sm.1209(+)?");
#   - a bare list (only numbers, commas, "and", initials) that is a note's first paragraph (K.5802: "K.10842,
#     1880,0719.360, K.9510, K.1659, K.7148 [FWG]") or the paragraph right after a join to a "X+" group (K.16880: "Joins
#     K.2109+ / K.8223, K.14758, K.13682, Sm.173"): what the list is is not said (pieces or manuscripts), so the links
#     are hedged (possible twins);
#   - the denials "does not (seem to) belong" and "no direct / obvious / physical join" (v3b read "similar in script
#     to BM.48379+, but no direct join apparent" as a join). The hedge words stay v3b's: "apparently part of the same
#     tablet", "plausible but (+) in any case" and "certain ..., presumably already made" are firm statements.
_NOTE_PUB = r"(?-i:\([A-Z][A-Za-z]{1,7}\.?(?:\s[IVX]+)?\s\d+[^()]{0,16}\))"      # "(BAM 524)", "(CT 31, 1-5)"
_NOTE_ADV = r"\b(?:most\s+|quite\s+|very\s+)?(?:likely|probably|possibly|perhaps|maybe|certainly)\b"
_NOTE_LIST_V3C = re.compile(r"(?:\s|,|:|&|\band\b|\balso\b|" + _NOTE_ADV + r"|\[[^\]]{0,40}\]|" + _NOTE_NAME + "|"
                            + _NOTE_PUB + r"|\(\+\)|\+|\?|/)*", re.I)
_NOTE_RETRACT = re.compile(r"\bis\s+(?:wrong|not\s+correct|incorrect)|\bnot\s+correct\b|\bcan\s*not\s+be\s+true|"
                           r"\bnot\s+true\b", re.I)
_NOTE_DOUBT = re.compile(r"\breally\s+(?:belong|join)|\bdoubt|\bquestionable|\bnot\s+(?:be\s+)?confirmed|"
                         r"\bcan\s*not\s+be\s+excluded", re.I)   # "Sm.123+Sm.1991 could not be confirmed"
_NOTE_LOCAL_HEDGE = re.compile(r"\b(?:prob|poss)\.", re.I)
_NOTE_EXCEPT = re.compile("except|based on|restor", re.I)   # "..., except K.3333+", "restoration based on K.3653"
_NOTE_NO_SUBJ = re.compile(r"[.?!]\s|\([^)]*[a-z]{3}[^)]*\)")   # a sentence end or a remark between: no subject
_NOTE_CF_LEAD = re.compile(r"^\s*(?:cf\.?|compare)\s*", re.I)   # "cf. BM.41843, BM.41950, maybe +/(+)?"
_NOTE_COPULA = re.compile(r"(?:\s|,|\+|\[[^\]]{0,40}\]|\b(?:is|are|was|were|be|may|might|could|rather|also|probably|"
                          r"possibly|perhaps|likely|seems?\s+to\s+be)\b)*", re.I)
_NOTE_BARE = re.compile(r"(?:\s|,|&|\band\b|\[[^\]]{0,40}\]|\+|\?)*", re.I)
NOTE_RULES = {"v3": _NOTE_LIST, "v3b": _NOTE_LIST_V3B, "v3c": _NOTE_LIST_V3C, "v3d": _NOTE_LIST_V3C}
NOTE_KEY_RULES = {"v3": "v3", "v3b": "v3", "v3c": "v3b", "v3d": "v3b"}  # the key rule (numbers_v3) each note rule reads with
# what note_links_v3 reads by default; museum_key_twins_v4.json was frozen with "v3", v6 with "v3c", v7 with "v3d"
NOTE_RULE = "v3b"
_NOTE_DENY_V3C = re.compile(_NOTE_DENY.pattern + r"|\bdo(?:es)?\s*n[o']t\s+(?:seem\s+to\s+)?belong|\bnot\s+belong"
                            r"|\bno\s+(?:direct|obvious|physical)\s+join|(?<!not )\bexclude"   # "... to exclude ... join"
                            r"|\bnot\s+to\s+be\s+confused", re.I)   # "not to be confused with “BM.35193 (Sp-II.746)”"
_NOTE_NO_JOIN = re.compile(r"\bno\s+(?:\w+\s+)?join\b|\bnot\s+(?:a\s+|an\s+)?(?:physical\s+|direct\s+)?join\b", re.I)
_NOTE_JOIN_WORD_V3C = re.compile(
    r"\bjoin(?:s|ed|ing)?\b(?:\s+(?:to|with|w\.))?|(?:the\s+)?same\s+(?:tablet|object|manuscript|ms\.?)\s+as\b"
    r"|\bpart\s+of\b(?:\s+the\s+same\s+tablet(?:\s+as\b)?)?"
    r"|\b(?:may|might|could|probably|possibly|perhaps)\s+(?:also\s+)?belongs?\s+to\b(?:\s+the\s+same\s+tablet\s+as\b)?", re.I)
_NOTE_SAME_TRAIL = re.compile(r"\bsame\s+(?:tablet|object)\b(?!\s+(?:as|of|number|no)\b)"     # "same tablet of EAE": a series
                              r"|\bpart\s+of\s+the\s+same\s+tablet\b(?!\s+as\b)", re.I)
# "(could be same tablet)", "not necessarily same tablet", "If K.3829 and 1883,0118.466 do join"
_NOTE_HEDGE_V3C = re.compile(_NOTE_HEDGE.pattern + r"|\bcould\b|\breally\b|not\s+necessarily|not\s+excluded|^\s*if\b"
                             r"|\b(?:once|until|when)\s+(?:the\s+)?join", re.I)   # "once the join is confirmed"
# v3c also ends a clause at a sentence end after a number or a bracket ("Non-contiguous join to K.18448 + K.19299.
# Duplicate Sm.504 ..."; "... [EJ]. + BM.55060"); v3b split only after two letters
# (never after "cf.", "dup.", "dupl.", "comp.": the number after one is a duplicate, and the cue stays with it)
_NOTE_SPLIT_V3C = re.compile(r"\n|;|//|(?<=[A-Za-z0-9\]\)]{2})(?<![Cc]f)(?<![Dd]up)(?<![Dd]upl)(?<!comp)\.\s+(?=[A-Z+(])")
_NOTE_DUP_CUE = re.compile(r"//|\bcompare\b|\bcf\b\.?|\bdup", re.I)   # a number after one is a duplicate's, not a piece
_NOTE_SAME_ANY = re.compile(r"\bsame\s+(?:tablet|object)\b|\bbelongs?\b|\bpart\s+of\b", re.I)  # "may belong, no direct join"
_NOTE_TRAIL_MARK = re.compile(r"\s*(?P<c>,)?\s*(?P<h>(?:maybe|perhaps|possibly|probably)\s*)?"
                              r"(?P<m>\+\s?/\s?\(\+\)|\(\+\)\s?/\s?\+|\(\+\)|\+)\s*\??\s*(?:\[[^\]]{0,40}\]\s*)*", re.I)


def note_links_v3(note: str, own: set[str], rule: str = NOTE_RULE) -> list[tuple[str, str, bool, str]]:
    """Same-object links stated in an eBL note: [(key a, key b, hedged, evidence)], keys tagged as object_keys_v3.
    `own`: the note's fragment's own v3 keys (the first sorted one stands for the fragment in its links). Numbers joined
    by "+", "(+)" or "=" with nothing else between them form a chain, and every pair in a chain is linked. A chain is
    the note's own fragment's when it holds an own key, when a "+" opens it at the start of a clause ("+ K.6116",
    "..., + Rm-II.119", "(o 20'-23') + 1881,0728.351"), when it follows a join word with only other numbers, "and" and
    initials between ("joins K.12461 [WM], K.10355"; rule "v3b", the default, also parenthesised names: "joins K.7282
    (Eric Schmidtchen), K.19432 (Eric Schmidtchen)"; "v3" is the reader museum_key_twins_v4.json was frozen with), or
    when the clause says the pieces are "transliterated here"."""
    if rule not in NOTE_RULES:
        raise ValueError(f"unknown note rule {rule!r}: known {sorted(NOTE_RULES)}")
    if rule == "v3c":
        return _note_links_v3c(note, own)
    if rule == "v3d":
        return _note_links_v3d(note, own)
    me = min(own) if own else None
    out: list[tuple[str, str, bool, str]] = []
    note = re.sub(r"\n\s*-\s+(?=[A-Z0-9])", " , ", note or "")      # a list continued on "- K.2532" lines
    for cl in _NOTE_SPLIT.split(note):
        if not cl.strip() or _NOTE_DENY.search(cl):
            continue
        hedged = bool(_NOTE_HEDGE.search(cl))
        nums = [(a, b, f"3:{k}") for a, b, k in numbers_v3(cl, mode="note") if k]
        ev = cl.strip()[:160]
        chains: list[list[tuple[int, int, str]]] = []
        for t in nums:
            gap = cl[chains[-1][-1][1]:t[0]] if chains else None
            if gap is not None and (_NOTE_CONNECT.fullmatch(gap) or re.fullmatch(r"\s*=\s*", gap)):
                chains[-1].append(t)
            else:
                chains.append([t])
        jw = _NOTE_JOIN_WORD.search(cl)
        here = bool(_NOTE_HERE.search(cl))
        before = [k for _a, b, k in nums if jw is not None and b <= jw.start()]
        subj = before[-1] if before and before[-1] not in own else me      # "BM.36193 [EJ], joins BM.35892"
        chains_before_jw = [ch for ch in chains if jw is not None and ch[-1][1] <= jw.start()]
        prev_end = 0
        for ch in chains:
            keys = [k for _a, _b, k in ch]
            for i, k1 in enumerate(keys):
                for k2 in keys[i + 1:]:
                    if k1 != k2:
                        out.append((k1, k2, hedged, ev))
            a = ch[0][0]
            joined = jw is not None and jw.end() <= a and NOTE_RULES[rule].fullmatch(_strip_nums(cl, jw.end(), a, nums))
            nothing_after = jw is not None and not any(x >= jw.end() for x, _y, _k in nums)
            own_join = nothing_after and bool(chains_before_jw) and ch is chains_before_jw[-1]   # "N.4415 ... a join"
            if joined and subj is not None and subj != me and subj not in keys:
                out.extend((subj, k, hedged, ev) for k in keys)
            elif me is not None and not (set(keys) & own) and (
                    own_join or here or joined or _NOTE_LEAD.search(cl[prev_end:a])
                    or _NOTE_PAREN_LEAD.search(cl[prev_end:a])):
                out.extend((me, k, hedged, ev) for k in keys)
            prev_end = ch[-1][1]
    return out


def _note_links_v3c(note: str, own: set[str]) -> list[tuple[str, str, bool, str]]:
    """note_links_v3 with rule "v3c" (IDEAS I-309; the comment above NOTE_RULES lists what it adds to v3b). Every link
    v3b makes from the same clause is made here too, unless a new hedge word demotes it to hedged."""
    me = min(own) if own else None
    out: list[tuple[str, str, bool, str]] = []
    note = re.sub(r"\n\s*-\s+(?=[A-Z0-9])", " , ", note or "")      # a list continued on "- K.2532" lines
    lst = _NOTE_LIST_V3C

    def nums_of(cl: str) -> list[tuple[int, int, str]]:
        return [(a, b, f"3:{k}") for a, b, k in numbers_v3(cl, mode="note", rule="v3b") if k]

    def group(keys: Iterable[str], hedged: bool, ev: str) -> None:                     # pieces named together are pieces of one object
        ks = sorted(set(keys))
        out.extend((k1, k2, hedged, ev) for i, k1 in enumerate(ks) for k2 in ks[i + 1:])

    # bare lists: a note's first paragraph, or the paragraph right after a join to a "X+" group (hedged: what the list
    # is, pieces or manuscripts, is not said)
    paras = [p for p in note.split("\n") if p.strip()]
    for j, p in enumerate(paras):
        ns = nums_of(p)
        rest = _strip_nums(p, 0, len(p), ns)
        if len(ns) < 2 or "," not in rest or not _NOTE_BARE.fullmatch(rest):     # a comma list, not a "+" chain
            continue
        prev = paras[j - 1] if j else ""
        pn = nums_of(prev)
        after_group = bool(pn) and bool(_NOTE_JOIN_WORD_V3C.search(prev) or _NOTE_LEAD.search(prev[:pn[0][0]])) \
            and re.match(r"\s*\+\s*(?:\[[^\]]{0,40}\]\s*)*$", prev[pn[-1][1]:]) is not None \
            and not _NOTE_DENY_V3C.search(prev[pn[-1][0]:])
        if j == 0 or after_group:
            keys = [k for _a, _b, k in ns if k not in own] + ([me] if me else []) + ([pn[-1][2]] if j and after_group else [])
            group(keys, True, (f"{prev.strip()[:60]} / " if j else "") + p.strip()[:100])
    parts = re.split(f"({_NOTE_SPLIT_V3C.pattern})", note)
    # a join the note retracts ("the join with K.11304 is wrong", "supposedly joins K.1553+, but this can not be
    # true", "(join with K.8191+ is not correct)") is no link anywhere in it; one it doubts ("does K.3970 really belong
    # to the same tablet?") is hedged everywhere in it
    retracted: set[str] = set()
    doubted: set[str] = set()
    for cl in parts[::2]:
        ns = nums_of(cl)
        for m in _NOTE_RETRACT.finditer(cl):
            near = [k for _a, b, k in ns if b <= m.start() and m.start() - b <= 40 and k not in own]
            retracted.update(near[-1:])
        if _NOTE_DOUBT.search(cl):
            doubted.update(k for _a, _b, k in ns if k not in own)
    for ci in range(0, len(parts), 2):
        cl = parts[ci]
        dup = ci > 0 and parts[ci - 1] == "//"        # a duplicate's clause: v3b's rules only
        if not cl.strip():
            continue
        if _NOTE_DENY_V3C.search(cl):
            # "same tablet, no join": the pieces do not touch, they are not denied to be one object
            if not (_NOTE_SAME_ANY.search(cl) and not re.search(r"\bnot\s+(?:the\s+)?same\s+(?:tablet|object)", cl, re.I)
                    and not _NOTE_DENY_V3C.search(_NOTE_NO_JOIN.sub(" ", cl))):
                continue
        hedged = bool(_NOTE_HEDGE_V3C.search(cl))
        nums = nums_of(cl)
        if not nums:
            continue
        ev = cl.strip()[:160]
        chains: list[list[tuple[int, int, str]]] = []
        for t in nums:
            gap = cl[chains[-1][-1][1]:t[0]] if chains else None
            if gap is not None and (_NOTE_CONNECT.fullmatch(gap) or re.fullmatch(r"\s*=\s*", gap)):
                chains[-1].append(t)
            else:
                chains.append([t])
        jws = list(_NOTE_JOIN_WORD_V3C.finditer(cl))
        first_b = _NOTE_JOIN_WORD.search(cl)            # v3b's join word
        here_own = bool(_NOTE_HERE.search(cl))
        here_next = (                               # "K.4103+ ... + K.9867 [...]. All of them transliterated here"
            ci + 2 < len(parts) and parts[ci + 1] not in ("\n", ";", "//")
            and re.match(r"\s*(?:all|both)\b[^.;]{0,30}\b(?:transliterated|included|incorporated)\s+here",
                         parts[ci + 2], re.I) is not None)
        objs: dict[str, set[str]] = defaultdict(set)       # subject -> the keys this clause links to it
        last = jws[-1] if jws else None
        nothing_after = last is not None and not any(x >= last.end() for x, _y, _k in nums)
        chains_before = [c for c in chains if last is not None and c[-1][1] <= last.start()]
        # "N.4415 ... a join": the last chain before a closing join word, and the chains listed with it ("See K.19702,
        # K.19704, K.19703 for possible joins")
        listed = chains_before[-1:]
        while listed and chains_before.index(listed[0]) > 0:
            c0 = chains_before[chains_before.index(listed[0]) - 1]
            if not lst.fullmatch(cl[c0[-1][1]:listed[0][0][0]]):
                break
            listed.insert(0, c0)
        prev_end = 0
        for ch in chains:
            keys = [k for _a, _b, k in ch]
            for i, k1 in enumerate(keys):
                for k2 in keys[i + 1:]:
                    if k1 != k2:
                        out.append((k1, k2, hedged, ev))
            a = ch[0][0]
            jw = next((w for w in reversed(jws) if w.end() <= a), None)
            joined = jw is not None and lst.fullmatch(_strip_nums(cl, jw.end(), a, nums)) is not None
            subj = me
            if joined:
                before = [(b, k) for _a, b, k in nums if b <= jw.start()]
                # "BM.36193 [EJ], joins BM.35892": the number right before a join word is its subject when only list
                # material or a copula stands between ("Rm.408 is rather part of Sm.502"); not across other words
                # ("K.2467+ and maybe a sandwich join to ...", "W.22307/22 (33rd nishu), join 1879,0708.147, both edited
                # here", "SU-1951.160.A.  Perhaps same tablet as K.11644?"), as v3b's rule for its join word was
                gap = _strip_nums(cl, before[-1][0], jw.start(), nums) if before else ""
                if before and before[-1][1] not in own and (
                        (first_b is not None and jw.start() == first_b.start() and not _NOTE_NO_SUBJ.search(gap))
                        or lst.fullmatch(_strip_nums(cl, before[-1][0], jw.start(), nums))
                        or _NOTE_COPULA.fullmatch(_strip_nums(cl, before[-1][0], jw.start(), nums))):
                    subj = before[-1][1]
            own_join = nothing_after and any(ch is c for c in listed)
            # v3b's links stand; only pieces no duplicate cue precedes are grouped with the others ("// BM.42768+ [...].
            # New join (BM.35047)", "compare K.3436 ... [EJ]. + BM.55060": the duplicate is no piece of the new join)
            cued = dup or bool(_NOTE_DUP_CUE.search(cl[:a]))
            # "cf. K.9653 for obv. All three pieces included here"; "All of them transliterated here, except K.3333+"
            here = (here_own and not _NOTE_EXCEPT.search(cl[:a])) or (here_next and not cued)
            ch_h = hedged or bool(_NOTE_LOCAL_HEDGE.search(cl[prev_end:a]))    # "(+) 2024,0604.13, prob. also (+) BM.41166"
            # a join word closing a duplicate's clause ("// 2023,0603.669 (probable join)", "// HS 1941, joined [EJ]":
            # the duplicate may be the one joined) gives a possible link only
            ch_h = ch_h or (dup and own_join and not (joined or here or _NOTE_LEAD.search(cl[prev_end:a])))
            if joined and subj is not None and subj != me and subj not in keys:
                out.extend((subj, k, ch_h, ev) for k in keys)
                if not cued and ch_h == hedged:
                    objs[subj].update(keys)
            elif me is not None and not (set(keys) & own) and (
                    own_join or here or joined or _NOTE_LEAD.search(cl[prev_end:a])
                    or _NOTE_PAREN_LEAD.search(cl[prev_end:a])):
                out.extend((me, k, ch_h, ev) for k in keys)
                if not cued and ch_h == hedged:
                    objs[me].update(keys)
            prev_end = ch[-1][1]
        # "K.3908 same tablet?": one number before the phrase is the note's fragment's, with the clause's hedge; "K.4416
        # and K.4585b same tablet", "Rm II 121 and 1879,0708.96 might be same tablet": several are one tablet with each
        # other (the clause's hedge), and with the note's fragment only possibly
        st = _NOTE_SAME_TRAIL.search(cl)
        if st and me is not None and not dup:
            ks = [k for _a, b, k in nums if b <= st.start() and k not in own]
            if len(ks) == 1:
                out.append((me, ks[0], hedged, ev))
                objs[me].update(ks)
            elif ks:
                out.extend((me, k, True, ev) for k in ks)
                group(ks, hedged, ev)
        # a list closed by a join mark: "BM.41843, BM.41950, BM.42050, maybe +/(+)?", "Sm.1209(+)?"
        tm = _NOTE_TRAIL_MARK.fullmatch(cl[nums[-1][1]:])
        if me is not None and not dup and tm and (tm.group("c") or tm.group("h") or "(" in tm.group("m")) \
                and _NOTE_BARE.fullmatch(_NOTE_CF_LEAD.sub("", _strip_nums(cl, 0, nums[-1][1], nums))):
            ks = [k for _a, _b, k in nums if k not in own]
            out.extend((me, k, hedged or bool(tm.group("h")), ev) for k in ks)
            objs[me].update(ks)
        for s_, ks in objs.items():
            group(ks - {s_}, hedged, ev)
    return [(a, b, h or a in doubted or b in doubted, ev) for a, b, h, ev in out
            if a not in retracted and b not in retracted]


# v3d (IDEAS I-320): the hedged join statements v3c does not read, from a survey of every eBL note and the CDLI remark
# fields (1ade4ae195:scripts/studies/hedged_joins.py survey; FINDINGS F-0137). The function v3c is not changed. v3d keeps every link
# v3c makes from the same note, firm or hedged, with three exceptions (_v3d_retractions; tests/leakage/test_hedged_joins.py checks
# every eBL note): a link to a number the note calls false ("Join with N 4072 suggested in MSL 8/2, 81 is false") or
# whose join the next sentence denies ("The fragments, however, do not join") is dropped; one whose join the next
# sentence doubts ("Perhaps no join") becomes possible; a record with no museum key gets possible links only (v3c never
# read its note). Every link v3d adds is possible, whatever its wording. What it adds:
#   - "belong(s) to X" (and "belong with", "gehört zu"), with a location or a manuscript word between ("might belong to
#     col. ii of K.2229", "could it belong to K.139+?", "may therefore belong to the same tablet as BM.50399",
#     "probably part of ritual tablet BM.40090+"), and a number before it as its subject ("CBS 14141 may belong to CBS
#     14023+" links the two); "X might / may / probably belong(s)" with nothing after ("BM.98688 might belong": na-test
#     K.9913, I-308), "possibly X belongs to (the) reverse", and "... belong together" in a hedged clause;
#   - "may / might / should go with X" ("May go with BM.33788"); a clause that is only "To K.3859?";
#   - a join word in a clause v3c dropped for a denial of another number ("nearly joins K.16334+? does not join K.2200+");
#   - a hedged join mark or an arrow before a number anywhere in a clause ("-> possibly + K.2351", "--> (+)/+ BM.55419",
#     "(+)? K.2761 OR +? Rm.911",
#     "does not join K.8923, probably (+) K.19249": the denial holds for its own part of the clause only), and a bare
#     list closed by "+?" ("K.250+?", "K.8728, K.11174, Sm. 272, K.5168+?");
#   - "same tablet(s) as / als / with", "(same tablet?)", "(sandwich?)", "(must be the same tablet)" right after a number, also
#     after a duplicate cue ("// 1879,0708.30, same tablet?", "compare Rm.285+ (same tablet?)"), "Sandwich? X",
#     "indirect join of X", "corner / edge of X" in a hedged clause;
#   - "photo belongs to X" (the record's photo shows X: a possible twin for the images);
#   - eBL ids of collections the key rule does not read ("F.129", "NCBT.283"), as "3:EBL|<id>" keys (the twin index
#     gives a record with no key that key), and "@url{X}{Y}" markup read as Y;
#   - denials: v3c's, and "-> no", "no, duplicate", "not the same", "different tablet", "same scribe / hand / text /
#     composition / chapter" (a duplicate or a series is no piece), "Folio", "unrelated"; "not to be confused with" and "mismatch"
#     hold for the whole clause; "(no photo)" is no denial.
_V3D_URL = re.compile(r"@url\{[^{}]*\}\{([^{}]*)\}|@url\{([^{}]*)\}")
_V3D_MARKUP = re.compile(r"@[a-z]+\{([^{}]*)\}")
_V3D_EBL_ID = re.compile(r"(?<![\w.])(F|NCBT|GCBC|Bab|Um|ND|W|U|UET|MMA|ROM|NZK|MS|Erm|Sb|L)\.(\d+(?:\.[A-Za-z0-9]+)?)"
                         r"(?![\w.]*\d)")
_V3D_HEDGE = re.compile(_NOTE_HEDGE_V3C.pattern + r"|\bshould\b|\bwould\b|\bcan\b|\bvielleicht|m[öo]glich|wohl\b", re.I)
_V3D_DENY = re.compile(_NOTE_DENY_V3C.pattern + r"|->\s*no\b|\bno,\s*dup|\bnot\s+(?:from\s+)?(?:the\s+)?same\b"
                       r"|\bdifferent\s+(?:tablet|object|hand)|\bnot\s+(?:a\s+)?(?:join|part)|\bno\s+join"
                       r"|\bcertainly\s+not\b|\bkein\s+Join|\bunrelated\b", re.I)
# denials that hold for the whole clause, whatever its commas ("not to be confused with “BM.35193 (Sp-II.746)”, which is
# part of BM.35056++": the part of is the other record's)
_V3D_DENY_CLAUSE = re.compile(r"\bnot\s+to\s+be\s+confused|\bconfused\s+with|mismatch", re.I)
_V3D_NOT_OBJECT = re.compile(r"\bsame\s+(?:scribe|hand|script|text|composition|chapter|series|edition|dossier|genre|"
                             r"incantation|proverb|ritual\s+text)\b|\bFolio\b", re.I)
# what may stand between "belong(s) to" / "part of" and the number: a location on the object or a word for it
_V3D_WHERE = (r"(?:(?:the\s+)?(?:(?:upper|lower|top|bottom|left|right|broken)\s+)*(?:obv(?:erse)?|rev(?:erse)?|col(?:umn)?|"
              r"edge|corner|side|section|part|half)\.?(?:\s+[ivxIVX]+\.?|\s+\d)?\s+(?:section\s+)?of\s+)?"
              r"(?:(?:the\s+)?(?:same\s+)?(?:(?:ritual|multicolumn|multi-column|clay|inner)\s+)?"
              r"(?:tablets?|fragments?|pieces?|manuscripts?|source|prism|cylinder|object)\s+(?:as\s+|als\s+)?)?")
_V3D_BELONG = re.compile(r"\b(?:belongs?|geh[öo]r(?:t|en)?)\b(?:\s+(?:most\s+|very\s+|quite\s+)?(?:likely|probably"
                         r"|possibly|perhaps|certainly|wohl|vielleicht|m[öo]glicherweise))?\s+(?:to|with|zu)\s+"
                         + _V3D_WHERE, re.I)
_V3D_PART = re.compile(r"\b(?:part|corner|edge|piece|fragment)\s+of\s+(?:(?-i:[A-Z][A-Za-z]*\d[A-Za-z0-9]*)\s*\(\s*|"
                       + _V3D_WHERE + r")"                             # "probably part of NinNA3 (K.5912(+))"
                       + r"|\bsame\s+tablets?\s+(?:as|als|with)\s+(?:[A-Z][A-Za-z]+\.?\s+\d+(?:,\s*no\.\s*\d+)?\s*=\s*)?"
                       r"|\b(?:indirect(?:ly)?\s+join(?:s|ed)?|sandwich(?:\s+join)?)\s*\??\s*(?:of|with|to)?\s*"
                       r"|\braccord\s+possible\s+avec\s+", re.I)
_V3D_PHOTO = re.compile(r"\bphoto(?:graph)?\s+belongs\s+to\s+", re.I)
_V3D_SUBJ_TRAIL = re.compile(r"^\s*(?:\[[^\]]{0,40}\]\s*)?(?:also\s+|too\s+)?(?:might|may|could|would|probably|possibly|"
                             r"perhaps|maybe|likely)\s+(?:also\s+|well\s+)?belongs?\b(?:\s+(?:here|too|as\s+well|"
                             r"to\s+(?:this|it|the\s+same)(?:\s+(?:tablet|fragment|object))?))?\s*(?:\[[^\]]{0,40}\]\s*)?"
                             r"[.!?]?\s*$", re.I)
_V3D_SUBJ_WHERE = re.compile(r"^\s*(?:\[[^\]]{0,40}\]\s*)?belongs?\s+to\s+(?:the\s+)?(?:obv(?:erse)?|rev(?:erse)?|this|it)\b",
                             re.I)
_V3D_NAMED_TEXT = re.compile(r"\s*\+*\s*(?:hymn|text|composition|series|incantation|prayer|ritual|list|lament|omens?)\b",
                             re.I)
_V3D_TOGETHER = re.compile(r"\bbelong\s+together\b|\bzusammen\b", re.I)
# "(+)/+" alone says direct or indirect, so a join either way ("It should be checked whether (+)/+ BM.40511")
_V3D_MARK_BEFORE = re.compile(r"(?:\(\+\s*\?\)|\(\?\s*\+\)|\(\+\)\s*\?|\+\s*\?|\+\s*\(\?\)|\?\s*\(\+\)"
                              r"|\(\+\)\s?/\s?\+|\+\s?/\s?\(\+\)"
                              r"|\b(?:possibly|probably|perhaps|maybe|likely|prob\.|poss\.)\s*"
                              r"(?:\+\s?/\s?\(\+\)|\(\+\)\s?/\s?\+|\(\+\)|\+)"
                              r"|->\s*(?:\+\s?/\s?\(\+\)|\(\+\)\s?/\s?\+|\(\+\)|\+))\s*$", re.I)   # "--> (+)/+ BM.55419"
# "May go with BM.33788", "should go with BM.34218+ and BM.34247", "might go with K.3511"
_V3D_GO = re.compile(r"\b(?:may|might|could|should|would|probably|possibly|perhaps|maybe)\s+(?:also\s+)?go(?:es)?\s+"
                     r"(?:together\s+)?with\s+", re.I)
_V3D_MARK_AFTER = re.compile(r"^\s*(?:\(\+\)\s*\?|\+\s*\(\?\)|\+\s*\?|\(\+\?\))\s*(?:\[[^\]]{0,40}\]\s*)*"
                             r"(?:\([^()]{0,20}\)\s*)?[.;]?\s*$")
_V3D_AFTER_REMARK = re.compile(r"^\s*\+{0,2}\s*(?:\[[^\]]{0,40}\]\s*)?[,(]?\s*(?:(?:must|may|might|could)\s+be\s+(?:the\s+)?"
                               r"same\s+tablet|same\s+tablets?|sandwich|join)\s*\?", re.I)
_V3D_AFTER_SURE = re.compile(r"^\s*(?:\[[^\]]{0,40}\]\s*)?\(\s*must\s+be\s+(?:the\s+)?same\s+tablet\s*\)", re.I)
_V3D_CUE = re.compile(r"//|\bcompare\b|\bcf\b\.?|\bdup|\bsimilar\b|\bparallel|\bsee\b", re.I)


def _v3d_clean(note: str) -> str:
    """eBL markup read as its text ("@url{/fragmentarium/K.235}{K.235}" -> "K.235", "@i{Ḫarra}" -> "Ḫarra"), and the
    remark "(no photo)" dropped (v3c read its "(no" as a denial); "join w X" read as "join with X"."""
    s = _V3D_URL.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), note or "")
    s = _V3D_MARKUP.sub(lambda m: m.group(1), s)
    s = re.sub(r"\bjoin\s+w\s(?=\s*[A-Z])", "join with ", s)          # "possible join w BM.45614"
    return re.sub(r"\(\s*no\s+photo\s*\)", " ", s, flags=re.I)


def _v3d_nums(cl: str) -> list[tuple[int, int, str]]:
    """The numbers v3c reads (key rule v3b), and eBL ids of collections it does not read, as "3:EBL|<id>"."""
    out = [(a, b, f"3:{k}") for a, b, k in numbers_v3(cl, mode="note", rule="v3b") if k]
    taken = [(a, b) for a, b, _k in out]
    for m in _V3D_EBL_ID.finditer(cl):
        if not any(a < m.end() and m.start() < b for a, b in taken):
            out.append((m.start(), m.end(), f"3:EBL|{m.group(1)}.{m.group(2)}"))
    return sorted(out)


def _note_links_v3d(note: str, own: set[str]) -> list[tuple[str, str, bool, str]]:
    """note_links_v3 with rule "v3d" (IDEAS I-320; the comment above lists what it adds to v3c): v3c's links as they
    are, and the hedged ones it adds, on the note as written and with its markup read (_v3d_clean). A record whose only
    own key is its eBL id ("3:EBL|F.178": the twin index gives one to a record the key rule reads no number from) gets
    v3c's links hedged too: v3c never read that record's note, so they are new."""
    base = _note_links_v3c(note, own)
    if own and all(k.startswith("3:EBL|") for k in own):
        base = [(a, b, True, ev) for a, b, _h, ev in base]
    me = min(own) if own else None
    clean = _v3d_clean(note)
    extra: list[tuple[str, str, bool, str]] = []
    if clean != (note or ""):
        extra += [(a, b, True, ev) for a, b, _h, ev in _note_links_v3c(clean, own)]
    text = re.sub(r"\n\s*-\s+(?=[A-Z0-9])", " , ", clean)
    parts = re.split(f"({_NOTE_SPLIT_V3C.pattern})", text)
    retracted, doubted = _v3d_retractions(parts, own)
    for ci in range(0, len(parts), 2):
        cl = parts[ci]
        dup = ci > 0 and parts[ci - 1] == "//"
        nums = [t for t in _v3d_nums(cl) if t[2] not in own]
        if not cl.strip() or not nums or me is None or _V3D_DENY_CLAUSE.search(cl):
            continue
        ev = cl.strip()[:160]
        alone = ci == 0 or "\n" in parts[ci - 1]           # the clause is its paragraph's first
        extra.extend((a, b, True, ev) for a, b in _v3d_clause(cl, nums, me, dup, alone))
    seen = {frozenset((a, b)) for a, b, _h, _ev in base}
    out = [(a, b, h or a in doubted or b in doubted, ev) for a, b, h, ev in base
           if a not in retracted and b not in retracted]
    for a, b, _h, ev in extra:
        p = frozenset((a, b))
        if p in seen or a == b or a in retracted or b in retracted:
            continue
        seen.add(p)
        out.append((a, b, True, ev))
    return out


def _v3d_retractions(parts: list[str], own: set[str]) -> tuple[set[str], set[str]]:
    """(retracted, doubted) keys of a note split as _NOTE_SPLIT_V3C splits it (separators kept): a number the note
    calls wrong or false right after it (v3c's words and "is false"), and the numbers of a clause whose next sentence
    denies the join with no number of its own ("... was joined to BM.38784 by Lambert. The fragments, however, do not
    join"): retracted; doubted when that denial is hedged ("+ BM.42488 [EJ], both transliterated here. Perhaps no join
    [TM]": the link stays, possible). A denial naming any number ("no join to K.5710+") is the clause's own business."""
    retracted: set[str] = set()
    doubted: set[str] = set()
    for cl in parts[::2]:
        ns = _v3d_nums(cl)
        for m in _V3D_RETRACT.finditer(cl):
            near = [k for _a, b, k in ns if b <= m.start() and m.start() - b <= 40 and k not in own]
            retracted.update(near[-1:])
    for ci in range(2, len(parts), 2):
        if _V3D_NEXT_DENY.search(parts[ci]) and not _v3d_nums(parts[ci]):
            ks = {k for _a, _b, k in _v3d_nums(parts[ci - 2]) if k not in own}
            (doubted if _V3D_HEDGE.search(parts[ci]) else retracted).update(ks)
    return retracted, doubted


# a retraction (v3c's, and "... is false": "Join with N 4072 suggested in MSL 8/2, 81 is false")
_V3D_RETRACT = re.compile(_NOTE_RETRACT.pattern + r"|\bis\s+false\b", re.I)


_V3D_NEXT_DENY = re.compile(r"\b(?:do|does|did)\s*(?:not|n't)\s+join|\bnot\s+a\s+join|\bno\s+join", re.I)
_V3D_RETRACT_AFTER = re.compile(r"->\s*no\b|\bNo\s*!|\bno,\s*dup|\bno\s+join|\bnot\s+(?:the\s+)?same\s+tablet"
                                r"|\bnot\s+part\s+of", re.I)


def _v3d_clause(cl: str, nums: list[tuple[int, int, str]], me: str, dup: bool, alone: bool = True
                ) -> list[tuple[str, str]]:
    """The pairs v3d reads in one clause (see _note_links_v3d); `nums` are the clause's numbers less the note's own;
    `alone`: the clause opens its paragraph."""
    out: list[tuple[str, str]] = []

    def denied(a: int, b: int) -> bool:
        """A denial in this number's part of the clause (between the commas or sentence ends around it), a retraction
        anywhere after it ("K.2599+? No!", "-> most probably + BM.39620 [TM], cf. ... -> no, duplicate"), or a
        relation that is no same object ("same scribe as", "the same chapter as", "Folio")."""
        s0 = max(cl.rfind(",", 0, a), cl.rfind(". ", 0, a), cl.rfind("? ", 0, a), cl.rfind("(", 0, a)) + 1
        e0 = min([x for x in (cl.find(",", b), cl.find(". ", b), cl.find("? ", b)) if x >= 0] or [len(cl)])
        return bool(_V3D_DENY.search(cl[s0:a]) or _V3D_DENY.search(cl[b:e0]) or _V3D_RETRACT_AFTER.search(cl[b:])
                    or _V3D_NOT_OBJECT.search(cl[s0:e0]))

    def listed(start: int) -> list[tuple[int, int, str]]:
        """The numbers from `start` on that only list material separates (_NOTE_LIST_V3C)."""
        ls, pos = list[tuple[int, int, str]](), start
        for t in nums:
            if t[0] < start:
                continue
            if not _NOTE_LIST_V3C.fullmatch(_strip_nums(cl, pos, t[0], nums)):
                break
            ls.append(t)
            pos = t[1]
        return ls

    def subject(at: int) -> str:
        """The number right before a phrase at `at` when only a hedge or copula stands between ("CBS 14141 may belong to
        CBS 14023+", "K.9335 gehört zu K.5680+"), else the note's own fragment."""
        before = [t for t in nums if t[1] <= at]
        if before and _NOTE_COPULA.fullmatch(_strip_nums(cl, before[-1][1], at, nums)) and not _V3D_CUE.search(
                cl[max(0, before[-1][0] - 12):before[-1][0]]):
            return before[-1][2]
        return me

    # "belong(s) to X", "part of / corner of / same tablet(s) as X", "photo belongs to X"
    for rx in (_V3D_BELONG, _V3D_GO, _V3D_PART, _V3D_PHOTO):
        for m in rx.finditer(cl):
            ls = listed(m.end())
            if not ls:
                continue
            if rx is _V3D_PART and not (_V3D_HEDGE.search(cl) or re.match(r"(?i)same|indirect|sandwich|raccord",
                                                                          m.group(0))):
                continue                           # "part of" / "corner of" without a hedge: v3c's, or a location
            if rx is _V3D_BELONG and re.search(r"(?i)\b(?:Folio|photo(?:graph)?)\s*$", cl[max(0, m.start() - 12):m.start()]):
                continue                           # a folio is no tablet; a photo is the next pattern's
            s0 = max(cl.rfind(",", 0, m.start()), cl.rfind(". ", 0, m.start()), cl.rfind("(", 0, m.start())) + 1
            if _V3D_DENY.search(cl[s0:m.start() + 4]):
                continue                           # "Not same tablet as K.4840 , K.9303": the denial heads the list
            s = me if rx is _V3D_PHOTO else subject(m.start())
            # "seems to belong to Rm.285 hymn": a composition named after a tablet, not the tablet
            out.extend((s, k) for a, b, k in ls if not denied(a, b) and not _V3D_NAMED_TEXT.match(cl[b:]))
    # a join word whose clause v3c dropped for a denial after it ("nearly joins K.16334+? does not join K.2200+"); not
    # after a denial ("K.6403 wrongly joined w. K.6401", "Not joined (the fragment joined to 1891,0509.69 is ...)")
    if _NOTE_DENY_V3C.search(cl):
        for m in _NOTE_JOIN_WORD_V3C.finditer(cl):
            if _V3D_DENY.search(cl[:m.start()]) or re.search(r"(?i)\b(?:no|not|n't)\s+(?:\w+\s+)?$", cl[:m.start()]):
                continue
            out.extend((subject(m.start()), k) for a, b, k in listed(m.end()) if not denied(a, b))
    # "X might belong", "possibly X belongs to (the) reverse" (not a duplicate's); "+X+ ?" ("Ana ittīšu II? +K.46+ ?");
    # "... belong together" in a hedged clause
    for a, b, k in nums:
        if not dup and not _V3D_CUE.search(cl[:a]) and not denied(a, b) and (
                _V3D_SUBJ_TRAIL.match(cl[b:]) or (_V3D_HEDGE.search(cl[:a]) and _V3D_SUBJ_WHERE.match(cl[b:]))
                or (re.search(r"(?:^|[^\w.\]\)]\s*)\+\s*$", cl[:a]) and re.match(r"\+?\s*\?", cl[b:]))):
            out.append((me, k))
    if _V3D_TOGETHER.search(cl) and _V3D_HEDGE.search(cl) and not _V3D_DENY.search(cl):
        out.extend((me, k) for _a, _b, k in nums)
    # a hedged join mark before a number, anywhere ("(+)? K.2761 OR +? Rm.911", "-> possibly + K.2351"); between two
    # numbers ("Rm.121+(?)K.13633") it joins those two; right after a duplicate, or in a bracket still open after it, the
    # duplicate ("// 1881,1103.2146 [TM] (-> (+) F.129+ ?)", "// BM.41621 o 14'-19' +(?) BM.41961"); after a comma, a
    # sentence end or an arrow the note's fragment ("// K.8006+, probably + BM.34381 [EJ]" on BM.35842: a Kuyunjik
    # tablet joins no Babylon one; "// BM.41267 r -> + K.8825" on K.6956)
    prev_end = 0
    for i, (a, b, k) in enumerate(nums):
        gap = cl[prev_end:a]
        if _V3D_MARK_BEFORE.search(gap) and not denied(a, b):
            between = i > 0 and re.fullmatch(r"\s*(?:\[[^\]]{0,40}\]\s*)?(?:\(\+\s*\?\)|\(\?\s*\+\)|\(\+\)\s*\?|\+\s*\?"
                                              r"|\+\s*\(\?\)|\?\s*\(\+\))\s*", gap)
            remark = dup and i > 0 and (re.search(r"\([^)]*$", re.sub(r"\(\+?\??\+?\)", " ", gap)) is not None
                                        or not re.search(r"[,;]|\.\s|->", gap))
            out.append((nums[i - 1][2] if (between or remark) else me, k))
        prev_end = b
    # a lone number closed by "+?" opening its paragraph ("K.250+?", "to K.6141+ ? [TM]"; not "Script Type B; Cf.
    # K.8131; ...; K.3613+? (NB 4)", a list of the same script; a list "K.8728, K.11174, Sm. 272, K.5168+?" after
    # a "Dup." paragraph lists manuscripts, and v3c reads a note's first paragraph as a possible list already)
    if (len(nums) == 1 and alone and _V3D_MARK_AFTER.match(cl[nums[-1][1]:]) and not dup
            and re.fullmatch(r"\s*(?:(?:joins?|to|\+)\s*)?", cl[:nums[0][0]], re.I)
            and _NOTE_BARE.fullmatch(_strip_nums(cl, nums[0][0], nums[-1][1], nums)) and not _V3D_DENY.search(cl)):
        out.extend((me, k) for _a, _b, k in nums)
    # a clause that is only "To X?" (K.19514's note "To K.3859?", "Tāmītu [EJ]. To BM.36084? [WGL]", "Joins: + K.12391; to
    # Sm.990?, Reiner, 1998: 259")
    if (len(nums) == 1 and not dup and re.fullmatch(r"(?i)\s*to\s+", cl[:nums[0][0]])
            and re.match(r"\s*\+?\s*\?\s*(?:\[[^\]]{0,40}\]\s*)*(?:[.;]\s*$|,|$)", cl[nums[0][1]:])):
        out.append((me, nums[0][2]))
    # a remark right after a number: "(same tablet?)", "(sandwich?)", ", same tablet?", "(must be the same tablet)", also
    # after a duplicate cue ("// 1879,0708.30, same tablet?", "compare Rm.285+ (same tablet?)")
    for _a, b, k in nums:
        if (_V3D_AFTER_REMARK.match(cl[b:]) or _V3D_AFTER_SURE.match(cl[b:])) and not _V3D_DENY.search(cl[b:b + 40]):
            out.append((me, k))
    return out


def _strip_nums(cl: str, a: int, b: int, nums: Iterable[tuple[int, int, str | None]]) -> str:
    """cl[a:b] with the museum numbers in it removed (for 'joins K.1, K.2 and K.3')."""
    s = list(cl[a:b])
    for x, y, _k in nums:
        for i in range(max(x, a), min(y, b)):
            s[i - a] = " "
    return "".join(s)
