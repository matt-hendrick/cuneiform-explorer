"""Museum-number keys: which records are one physical object, by the numbers written on them (IDEAS I-252, FINDINGS §86
items 21, 71, 73, 95). v1 (museum_key, museum_keys) and v2 (museum_key_v2, museum_keys_v2) read the CDLI museum number
and an eBL id; MUSEUM_KEY_RULE (museum_keys_union) matches on either; v3 (numbers_v3, object_keys_v3,
ebl_record_keys_v3) reads a museum number wherever a free text writes it. Pure functions of their text: what the
evaluation sets and builders do with the keys is cuneiform.evalsets', which re-exports these names."""
from __future__ import annotations

import re


def museum_key(m: str) -> str | None:
    """Exact museum-number key, prefix + numeric groups without leading zeros (BM 012345 == BM.12345 == "BM|12345").
    A one-letter suffix stays part of its number (CBS 08416a != CBS 8416; "CBS 8416 a" == "CBS 8416a"): pieces with
    different suffixes are different tablets (FINDINGS §86). eBL ids use dots (CBS.8538): pass them with dots as
    spaces. Used to match CDLI tablets against eBL fragments, which carry no P-number in our face sets."""
    m = re.sub(r"(\d)[ .]?([A-Z])$", r"\1\2", (m or "").strip().upper())
    pre, nums = re.match(r"[A-Z]+", m), re.findall(r"([0-9]+)([A-Z]?)(?![A-Z])", m)
    return ((pre.group(0) if pre else "") + "|" + "-".join(str(int(n)) + x for n, x in nums)) if nums else None


def museum_keys(m: str | None) -> set[str]:
    """museum_key of every piece of a museum number: ";"-separated alternatives and "+"-joined pieces, the prefix
    carried forward ("BM 066902 + 068009" -> {"BM|66902", "BM|68009"}). A join matches any of its pieces (§86 item 21:
    museum_key alone gave one key for the whole join, which matches no single eBL fragment)."""
    out, pre = set(), ""
    for part in re.split(r"[;+]", m or ""):
        part = part.strip()
        if not part:
            continue
        lead = re.match(r"[A-Za-z]+", part)
        pre = lead.group(0) if lead else pre
        k = museum_key(part if lead else f"{pre} {part}")
        if k:
            out.add(k)
    return out


# --- museum numbers, v2 (FINDINGS §86 item 71; 40c19b8c21:scripts/studies/museum_key_v2_impact.py) -------------------------------
# v1 above is kept as it is: every frozen list and build so far used it. v1 reads only the first run of letters as the
# prefix (so "Ist Ni 3515" == "Ist Um 3515", "Bod A 8" == "Bod B 8", "BM unn. 132" == "BM 132"), drops a suffix after a
# separator or a word suffix ("IM 023575,a" == "IM 23575", "IM.6745.bis" == "IM.6745", and "IM 245bis" gives IM|24),
# and in museum_keys carries the previous prefix into a piece that starts with "(" or ")" (CDLI's "(+)" joins: "CBS 07844
# (+) N 5302" gives CBS|5302) and does not split "&" pieces or "(= ...)" / "(cast: ...)" alternatives.
_ROMAN_V2 = {"II": 2, "III": 3, "IV": 4, "VI": 6, "VII": 7, "VIII": 8, "IX": 9}   # not I, V, X: series letters too
_WORD_SUFFIXES_V2 = frozenset({"BIS", "TER", "QUATER"})
# Two spellings of one number series (eBL against CDLI), each checked on the eBL fragments whose CDLI number the
# catalogue confirms (§86 item 71): eBL "Ni.2491" is CDLI "Ist Ni 02491" (243 of 244 linked fragments), "Si.10" is
# "Ist Si 0010" (10 of 10), "ISACM-A.3422" is "OIM A03422" (70 of 70; the Oriental Institute renamed), "Ist-U.136" is
# "Ist Uruk 0136" (6 of 6). Others that look alike ("VA Bab", "VA Ass") have no confirming link and are left apart.
PREFIX_ALIASES_V2 = {"IST NI": "NI", "IST SI": "SI", "ISACM A": "OIM A", "IST URUK": "IST U"}
_CONNECTIVES_V2 = frozenset({"WAS", "FORMERLY", "AND", "OLIM", "ALSO", "EX", "CAST", "CASTS", "SEE", "OR"})


def _norm_v2(m: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFC", m or "").replace("\xad", "").upper()
    s = re.sub(r"^[^\W\d_]+\s*:\s*(?=[^\W\d_])", "", s.strip())     # holding label: "HD: W 20327,08" -> "W 20327,08"
    return re.sub(r"^BM\s+(?=\d{4},\d{4})", "", s)                   # BM registration numbers: eBL writes them bare


def museum_key_v2(m: str) -> str | None:
    """Exact key of ONE museum-number piece (museum_keys_v2 splits joins and alternatives first): "PREFIX|groups".
    The prefix is every word before the first digit, kept whole ("Ist Ni 3515" -> "IST NI|3515", "Bod A 8" -> "BOD A|8",
    "BM unn. 132" -> "BM UNN|132"; eBL's "Ist-Ni.3515" and "Bod-AB.A.89" (dots as spaces) read the same), then
    PREFIX_ALIASES_V2; a final Roman numeral II-IX of a longer prefix becomes the first number group ("Rm-IV.213" and
    "Rm 4, 213" -> "RM|4-213"). Number groups lose leading zeros and separators as in v1 ("BM 012345" == "BM.12345").
    A suffix stays on its number: a letter or two, glued or after a space, dot or comma ("CBS 8416 a" == "CBS 08416a",
    "IM 023575,a" -> "IM|23575A"), and bis/ter/quater ("IM 245bis" -> "IM|245BIS", "CBS 08857abis" -> "CBS|8857ABIS"); a longer word after a number ("frg",
    "unn") is dropped, as are parenthesised words ("BM 124548 (a)", "BM 029850(Egypt)"). None when there is no digit."""
    s = _norm_v2(m)
    s = re.sub(r"\([^)\d]*\)", " ", s).replace("(", " ").replace(")", " ")
    toks = re.findall(r"\d+|[^\W\d_]+", s)
    first = next((i for i, t in enumerate(toks) if t.isdigit()), None)
    if first is None:
        return None
    pre, groups = toks[:first], []
    if len(pre) > 1 and pre[-1] in _ROMAN_V2:
        groups.append(str(_ROMAN_V2[pre.pop()]))
    for t in toks[first:]:
        if t.isdigit():
            groups.append(str(int(t)))
        elif len(t) <= 2 or any(t.endswith(w) and len(t) - len(w) <= 2 for w in _WORD_SUFFIXES_V2):
            groups[-1] += t
    prefix = " ".join(pre)
    return PREFIX_ALIASES_V2.get(prefix, prefix) + "|" + "-".join(groups)


def _letter_list_v2(mt: re.Match[str]) -> str:
    """ "354A, B" -> "354A + 354B"; "287A-C" -> "287A + 287B + 287C" (a range of suffix letters)."""
    n, first, rest = mt.group(1), mt.group(2), mt.group(3)
    letters, out = [first], []
    for sep, x in re.findall(r"\s*([,-])\s*([A-Z])", rest):
        if sep == "-" and x > letters[-1]:
            letters += [chr(c) for c in range(ord(letters[-1]) + 1, ord(x) + 1)]
        else:
            letters.append(x)
    for x in letters:
        out.append(n + x)
    return " + ".join(out)


def _prefix_v2(piece: str) -> str:
    """The words before the first digit of a piece, as written (carried into a following bare number)."""
    return re.split(r"\d", piece, maxsplit=1)[0]


def museum_keys_v2(m: str) -> set[str]:
    """museum_key_v2 of every piece of a museum number. Pieces: ";" alternatives, "+" and "(+)" joins, "&" (tablet and
    envelope, or two pieces: split only where a number follows, so "64a&b" stays one), "=" and the parenthesised
    alternatives "(= UM 30-12-200 ?)" and "(cast: CBS 09768 ?)"; other parenthesised numbers are notes and dropped:
    "(was 1913.14.1064)" names a number since given to another tablet (SMUI, §86 item 71), "(FM 44 )" a plate. A
    parenthesis of digits only, "Ashm 1939-0332 (065)", stays part of its number. Listed suffixes give one key each
    ("HS 0354a, b" -> HS|354A, HS|354B; "MMA 86.11.411a-c" -> three). A prefix carries forward only into a bare number
    ("BM 066902 + 068009" -> BM|66902, BM|68009; "CBS 07844 (+) N 5302" -> CBS|7844, N|5302), never into a piece that has
    its own words, except that a lone series letter after a prefix ending in one keeps the rest ("NMSA A 2784 (+) A 2786"
    -> NMSA A|2784, NMSA A|2786)."""
    s = re.sub(r"\(\s*\+\s*\??\s*\)", " + ", _norm_v2(m))               # "(+)", "( + )", "(+?)"
    s = re.sub(r"(\d+(?:[./,-]\d+)*)[,. ]?([A-Z])((?:\s*[,-]\s*[A-Z](?![A-Z]))+)", _letter_list_v2, s)   # "0354a, b", "287a-c"
    alts: list[str] = []

    def paren(mt: re.Match[str]) -> str:
        c = mt.group(1)
        if not re.search(r"\d", c):
            return " "
        if re.fullmatch(r"[\s\d.,/-]+", c):
            return f" {c} "
        if not (re.match(r"\s*=", c) or re.search(r"\bCASTS?\b", c)):
            return " "             # "(was 1913.14.1064)", "(FM 44 )", "(and BM 089302)": a note, not this object's number
        c = re.sub(r"^.*[:=]", "", c).strip()
        words = c.split()
        while words and words[0].strip("*?") in _CONNECTIVES_V2:
            words.pop(0)
        alts.append(" ".join(words))
        return " "

    s = re.sub(r"\(([^()]*)\)", paren, s)
    out, pre = set(), ""
    for chunk in [s, *alts]:
        for part in re.split(r";|\+|=|&(?=\s*(?:[^\W\d_]+[\s.]*)*\d)", chunk):
            part = re.sub(r"^[^\w]+", "", part.replace("?", " ")).strip()
            if not part or not re.search(r"\d", part):
                continue
            own = _prefix_v2(part).split()
            if part[0].isdigit():
                part = f"{pre} {part}"
            elif len(own) == 1 and len(own[0]) == 1 and len(pre.split()) >= 2 and len(pre.split()[-1]) == 1:
                part = " ".join(pre.split()[:-1]) + f" {part}"      # "NMSA A 2784 (+) A 2786": the series letter only
                pre = _prefix_v2(part)
            else:
                pre = _prefix_v2(part)
            k = museum_key_v2(part)
            if k:
                out.add(k)
    return out


# --- placeholders (IDEAS I-474, the 2026-12-05 review's F7) -------------------------------------------------------------
# CDLI writes a museum_no for records whose museum number is not known: "BM —" (the number only in the designation),
# "AO —", "Anonymous 100895" (its own P-number), "private", "unlocated". They name no object: two records carrying
# them are not "two objects" by their numbers, and no key of them matches another record.
_PLACEHOLDER = re.compile(r"^\s*(anonymous|private|unknown|unlocated|lost|no museum)\b", re.IGNORECASE)


def is_placeholder(m: str | None) -> bool:
    """Whether museum number M names no object: empty, no digit ("BM —", "AO —") or a placeholder word
    ("Anonymous 100895": CDLI's own P-number written as one)."""
    s = (m or "").strip()
    return not re.search(r"\d", s) or bool(_PLACEHOLDER.match(s))


# --- matching by museum number in builds from 2026-11-26 on (FINDINGS §86 item 73) --------------------------------------
# Two numbers are the same object when they share a v1 key OR a v2 key: exclusion only grows over either version (v2
# drops v1's false twins, which only ever removed candidates). The keys are tagged by version, so a v1 key never meets
# a v2 key. Builders record MUSEUM_KEY_RULE in their outputs. Frozen sets built before (ur3_test2, ob_letters_test,
# mb_kassite_val, multicol, mb_splits) used v1 alone and stay as frozen.
MUSEUM_KEY_RULE = "v1|v2"


def museum_keys_union(m: str) -> set[str]:
    """museum_keys (v1) and museum_keys_v2 of a museum number, tagged "1:" and "2:" ("BM 012345" -> {"1:BM|12345",
    "2:BM|12345"}): intersecting two such sets is true exactly when v1 or v2 matches the two numbers."""
    return {f"1:{k}" for k in museum_keys(m)} | {f"2:{k}" for k in museum_keys_v2(m)}


# --- same-object numbers in free text, v3 (IDEAS I-252; FINDINGS §86 item 95) ------------------------------------------
# v1 and v2 read one field, the CDLI museum number, and an eBL id. The I-231 review (§86 item 94) found three blind spots
# they share in every period: (a) 27,237 CDLI rows (2026) have museum_no "BM —" and their number only in the designation
# ("K 09693+", "CT 18, pl. 17, K 10798", "Rm 2, 147", "1879-07-08, 0278"); (b) BM registration numbers are written
# "1881,0204.178" by eBL (its id, its accession, its BM link "W_1881-0204-178") and "1881-02-04, 0178" / "81-2-4, 178" /
# "Bu 1891-05-09, 0831" by CDLI, so no key matched; (c) eBL's notes state joins and equations ("+ K.6116", "(+) Sm.814",
# "1848,0720.121 = K.12398 = BM.139436") that nothing read. v3 reads a museum number wherever it is written, from an
# allow-list of collections whose spelling the data was checked for (scripts/studies/same_object_v3.py validate: eBL
# fragments whose CDLI number the catalogue confirms), and gives one key per piece across both catalogues:
#   K|9693  SM|1427 (Smith: "Sm", never Harvard's "SM")  DT|123  RM|744  RM|2-147 ("Rm 2, 147", "Rm-II.147")
#   SP|545  SP|2-989 ("Sp 2, 0989", "Sp-II.989")  BM|12345  REG|1881,0204.178 (every registration spelling; the
#   Abu Habbah and "A" sub-series keep their tag: REG|1883,0118AH.1354; Budge's "Bu" is dropped)
#   and the museum collections AO, VAT, YBC, NBC, MLC, UM, CBS, N, IM, Ashm as museum_key_v2 spells them.
# Case matters (Sm is not SM, K is not kt), a prefix glued into a longer word or after another collection word is not
# read ("Ist Ki 0621", "DUROM N 2438", "SpTU 4", "UET 6"), "Ki", "Th" and "Bu" count only before a registration date
# (Istanbul's "Ist Ki" is Kish), a range ("K 1234-1240", "BM 34567-34570") gives no key, and "(was ...)" notes are
# dropped (a number since given to another object). Publication numbers ("CT 18, pl. 17", "UET 9, 0274") have no
# collection prefix and are never read. v3 keys are tagged "3:" and never meet a v1 or v2 key.
# a suffix glued to its number ("K 12000d", "BM 093954A", "AO 13872bis") or after a dot (eBL's "K.4347.B")
_V3_SFX = (r"(?:(?<=\d)(?P<sfx>bis|ter|[a-z]{1,2}|[A-Z])(?![A-Za-z])"
           r"|\.(?P<dsfx>bis|ter|[A-Za-z]{1,2})(?![A-Za-z\d]))?")
_V3_LEFT = r"(?<![A-Za-z0-9_])"
_V3_SEP = r"(?:\s?\.\s?|\s)"          # never glued ("MSL 13, 095 K2", "diss. K053" are sigla)
_V3_PATTERNS = [
    # registration numbers. eBL: "1881,0204.178", "1883,0118,AH.1354", and the BM's newer batches "2024,6004.222" (the
    # four digits as written); the BM link "W_1881-0204-178", "W_1888-0512-Bu-132"
    ("reg_ebl", re.compile(r"(?<![\d,.])(?P<y>1[6-9]\d\d|20\d\d),(?P<md>\d{4})(?:,(?P<tag>AH|Bu|A))?\.(?P<n>\d+)"
                           r"(?:\.(?P<dsfx>[A-Za-z]{1,2})(?![A-Za-z\d]))?")),
    ("reg_bmid", re.compile(r"W_(?P<y>\d{4})-(?P<md>\d{4})-(?:(?P<tag>AH|Bu|A)-)?(?P<n>\d+)"
                            r"(?:-(?P<dsfx>[a-z]{1,2}))?(?:_\d+)?$")),
    # CDLI: "1881-02-04, 0178", "81-2-4, 178", "79-07-08,245", "(82-5-22,076)", "Bu 1891-05-09, 0831", "88-5-12 Bu,
    # 598", "Ki 1902-05-10 032", "Th 1905-4-9, 72 + 73", "1883-01-18 AH, 1581"; a day glued to more digits ("CUNES
    # 52-12-024", "UM 29-13-488") is no date
    ("reg_cdli", re.compile(_V3_LEFT + r"(?:(?P<ptag>Bu|Th|Ki|AH)\s?\.?\s?)?(?P<y>1[6-9]\d\d|\d\d)\s?-\s?(?P<m>\d{1,2})"
                            r"\s?-\s?(?P<d>\d{1,2})(?!\d)(?:\s?(?P<tag>AH|Bu))?(?:\s*,\s*|\s+)0*(?P<n>\d+)"
                            r"(?P<sfx>[a-z]{1,2})?(?![\w-])")),
    ("K", re.compile(_V3_LEFT + r"K" + _V3_SEP + r"0*(?P<n>\d+)" + _V3_SFX)),
    ("SM", re.compile(_V3_LEFT + r"Sm" + _V3_SEP + r"0*(?P<n>\d+)" + _V3_SFX)),
    ("DT", re.compile(_V3_LEFT + r"DT" + _V3_SEP + r"0*(?P<n>\d+)" + _V3_SFX)),
    ("RM", re.compile(_V3_LEFT + r"Rm(?:\s?[-.]?\s?(?P<rs>IV|III|II)(?![A-Za-z])\s?[-.,]?\s?|\s?\.?\s?(?P<ds>[234])\s?,\s?"
                      r"|\s?[.-]\s?|\s)0*(?P<n>\d+)" + _V3_SFX)),
    ("SP", re.compile(_V3_LEFT + r"Sp(?:\s?[-.]?\s?(?P<rs>III|II)(?![A-Za-z])\s?[-.,]?\s?"
                      r"|\s?[-.]?\s?(?P<ds>[23])\s?,\s?|\s?[.-]\s?|\s)0*(?P<n>\d+)" + _V3_SFX)),
    ("BM", re.compile(_V3_LEFT + r"BM" + _V3_SEP + r"0*(?P<n>\d+)" + _V3_SFX)),
    # museum collections, keyed as museum_key_v2 keys them (v1 | v2 already match them in the museum-number field; v3
    # adds the designation and the notes). UM and Ashm numbers hold dashes; the others take a sub-number after "," or "."
    ("UM", re.compile(_V3_LEFT + r"UM(?:\s?\.\s?|\s)(?P<num>\d+-\d+-\d+(?:[.,/]\d+)*)" + _V3_SFX + r"(?![\w-])")),
    ("ASHM", re.compile(_V3_LEFT + r"Ashm(?:\s?[-.]\s?|\s)(?P<num>\d{4}[-.]\d+(?:[.,/]\d+)*)" + _V3_SFX + r"(?![\w-])")),
    ("COLL", re.compile(_V3_LEFT + r"(?P<coll>CBS|YBC|NBC|MLC|AO|VAT|IM|N)(?:\s?\.\s?|\s)(?P<num>\d+(?:[,./]\d+)*)"
                        + _V3_SFX + r"(?![\w])")),
]
# Key rule v3b (IDEAS I-309, FINDINGS §95): the spellings v3 misread or dropped, found by the I-231 review (§92) and a
# survey of every eBL note and CDLI museum number / designation for the same prefixes (rule 8):
#   "Rm 2 121", "Rm.2.260", "Rm.2 265", "Rm-2,121", "Sp2.311" (a series digit, then a space or a dot: v3 read Rm.2, a
#   different piece) and "Rm-ii.133", "Rmii260" (the roman numeral in lower case): RM|2-121 ... as "Rm-II.121";
#   "Sp, 0545", "Rm, 0678" (a comma after a prefix with no series); a doubled space ("BM  035879", "CBS  06553",
#   "IM  050057", "Rm  103"); "D.T.40" for DT.40; and a collection prefix of two or more letters glued to a number of
#   three or more digits in a CDLI field ("AO19874", "IM12566", "VAT12269"; never K, N or a lone letter: "K2", "N31"
#   are manuscript sigla). Nothing else changes; the traps of v3 still give no key. Chosen by name (numbers_v3(rule=)):
#   museum twins v6 reads it, SAME_OBJECT_RULE stays v3 for every other caller.
_V3B_SEP = r"(?:\s?\.\s?|\s{1,2})"
_V3B_PATTERNS = _V3_PATTERNS[:3] + [
    ("K", re.compile(_V3_LEFT + r"K" + _V3B_SEP + r"0*(?P<n>\d+)" + _V3_SFX)),
    ("SM", re.compile(_V3_LEFT + r"Sm" + _V3B_SEP + r"0*(?P<n>\d+)" + _V3_SFX)),
    ("DT", re.compile(_V3_LEFT + r"(?:DT" + _V3B_SEP + r"|D\.\s?T\.\s?)0*(?P<n>\d+)" + _V3_SFX)),
    ("RM", re.compile(_V3_LEFT + r"Rm(?:\s?[-.]?\s?(?P<rs>IV|III|II|iv|iii|ii)(?![A-Za-z])\s?[-.,]?\s?"
                      r"|\s?[-.]?\s?(?P<ds>[234])(?:\s?,\s?|\s?\.\s?(?=\d)|\s(?=\d))|\s?,\s?(?=\d{3})|\s?[.-]\s?|\s{1,2})"
                      r"0*(?P<n>\d+)" + _V3_SFX)),
    ("SP", re.compile(_V3_LEFT + r"Sp(?:\s?[-.]?\s?(?P<rs>III|II|iii|ii)(?![A-Za-z])\s?[-.,]?\s?"
                      r"|\s?[-.]?\s?(?P<ds>[23])(?:\s?,\s?|\s?\.\s?(?=\d)|\s(?=\d))|\s?,\s?(?=\d{3})|\s?[.-]\s?|\s{1,2})"
                      r"0*(?P<n>\d+)" + _V3_SFX)),
    ("BM", re.compile(_V3_LEFT + r"BM" + _V3B_SEP + r"0*(?P<n>\d+)" + _V3_SFX)),
    ("UM", re.compile(_V3_LEFT + r"UM(?:\s?\.\s?|\s{1,2})(?P<num>\d+-\d+-\d+(?:[.,/]\d+)*)" + _V3_SFX + r"(?![\w-])")),
    ("ASHM", re.compile(_V3_LEFT + r"Ashm(?:\s?[-.]\s?|\s{1,2})(?P<num>\d{4}[-.]\d+(?:[.,/]\d+)*)" + _V3_SFX
                        + r"(?![\w-])")),
    ("COLL", re.compile(_V3_LEFT + r"(?:(?P<coll>CBS|YBC|NBC|MLC|AO|VAT|IM|N)(?:\s?\.\s?|\s{1,2})"
                        r"|(?P<collg>CBS|YBC|NBC|MLC|AO|VAT|IM)(?=\d{3}))(?P<num>\d+(?:[,./]\d+)*)" + _V3_SFX + r"(?![\w])")),
]
# v3b also reads (I-309 review, rule 8): Istanbul's Nippur and Sippar numbers and Jena's ("Ni 01234", "Ist Ni 01234",
# eBL "Ni.9734"; "Si.117"; "HS 0751", "HS.1326"), Ur and Uruk excavation numbers of four or more digits ("U.32463",
# "W.22669", "W 22660/6"), the Oriental Institute's A-numbers ("OIM A05101", eBL "ISACM-A.5101"), Sultantepe ("SU-1952.15",
# "SU 1952,015") and Budge's dotted registrations ("Bu.89-4-26.123"), each keyed as museum_key_v2 keys the museum-number
# field. Not read: a bare "A 5101" (no collection), "F 187", "BM 92 691", Nippur field numbers ("3N-T255"), Assur's "Ass".
_V3B_PATTERNS += [
    ("reg_budot", re.compile(_V3_LEFT + r"Bu\.(?P<y>\d\d)-(?P<m>\d{1,2})-(?P<d>\d{1,2})\.(?P<n>\d+)(?P<sfx>[a-z]{1,2})?"
                             r"(?![\w-])")),
    ("COLL2", re.compile(_V3_LEFT + r"(?P<coll2>HS|Ni|Si)(?:\s?\.\s?|\s{1,2})(?P<num>\d+(?:[,./]\d+)*)" + _V3_SFX
                         + r"(?![\w])")),
    ("UW", re.compile(_V3_LEFT + r"(?P<coll2>U|W)(?:\s?\.\s?|\s)(?P<num>\d{4,}(?:/\d+)?)" + _V3_SFX + r"(?![\w])")),
    ("OIMA", re.compile(_V3_LEFT + r"(?:OIM\s?A|ISACM-A)(?:\s?\.\s?|\s)?0*(?P<num>\d+)" + _V3_SFX + r"(?![\w])")),
    ("SUY", re.compile(_V3_LEFT + r"SU[-\s](?P<y>19\d\d)\s?[.,]\s?0*(?P<n>\d+)" + _V3_SFX + r"(?![\w])")),
]
SAME_OBJECT_RULES = {"v3": _V3_PATTERNS, "v3b": _V3B_PATTERNS}
_V3_ROMAN = {"II": 2, "III": 3, "IV": 4}
_V3_WAS = re.compile(r"\(\s*(?:was|formerly|olim|ex)\b[^)]*\)", re.I)
# a word right before a prefix that makes it part of another collection's name ("Ist Ki", "DUROM N", "OIM A"); "BM"
# before a registration number is the same object ("BM 1881-02-04, 0178")
_V3_OTHER_WORD = re.compile(r"(?:^|[\s(])(?!BM\s$)(?:[A-Z]{2,}|Ist|Penn|Bod|Erm|Aleppo|New)\s$")   # "New IM 3, 013"
_V3_RANGE = re.compile(r"\s?[-–]\s?(?:[A-Za-z]{1,4}\s?\.?\s?)?\d")
_V3_UNNUMBERED = re.compile(r"\s?\.?\s?(?:unn|unnum|unnumbered|frag)\b", re.I)
# a piece that goes on in a way v3 does not read (a sub-number, a bracketed letter, another bare number): no key
_V3_UNREAD = re.compile(r"[.,/][A-Za-z0-9\[]|\s+\d|\s[A-Za-z]{1,2}[.\s]\d")
SAME_OBJECT_RULE = "v3"


def _v3_reg(y: str, md: str, n: str, tag: str | None = "", sfx: str | None = "") -> str:
    """A registration key. Budge's "Bu" marks the collection, not another number series (CDLI "Bu 1891-05-09, 0025" is
    eBL "1891,0509.25": 169 such pairs), so it is dropped; AH and A stay (83-1-18 AH is a series of its own)."""
    tag = "" if (tag or "").upper() == "BU" else (tag or "").upper()
    return f"REG|{y},{md}{tag}.{int(n)}{(sfx or '').upper()}"


def _v3_cdli_md(y: str, m: str, d: str) -> tuple[str, str] | None:
    """(year, MMDD) of a CDLI registration date ("81-2-4" -> ("1881", "0204")); None for an impossible date."""
    yy, mm, dd = int(y), int(m), int(d)
    if yy < 100:
        yy += 1800 if yy >= 40 else 1900
    return (str(yy), f"{mm:02d}{dd:02d}") if 1 <= mm <= 12 and 1 <= dd <= 31 else None


def numbers_v3(s: str, mode: str = "field", rule: str = SAME_OBJECT_RULE) -> list[tuple[int, int, str | None]]:
    """Every museum number v3 reads in a free text, in order: (start, end, key), key None for a range ("K 1234-1240")
    or an impossible date. Continuations after "+", "(+)" or "&" take the series of the number before ("BM 066902 +
    068009", "Th 1905-4-9, 72 + 73"). mode "field" (a CDLI museum number or designation, an eBL id) also reads a lone
    letter after a space as a suffix where the piece ends there ("CBS 8416 a", as v1 and v2 do); mode "note" (eBL notes,
    where "K.6102 o" is the obverse and "+ 4'-10'" a line range) does not, and continues only numbers of >= 3 digits.
    rule: the key rule (SAME_OBJECT_RULES; "v3", the default, or "v3b", I-309: more spellings of the same numbers)."""
    import unicodedata
    if rule not in SAME_OBJECT_RULES:
        raise ValueError(f"unknown key rule {rule!r}: known {sorted(SAME_OBJECT_RULES)}")
    s = unicodedata.normalize("NFC", s or "").replace("\xad", "")
    s = _V3_WAS.sub(lambda m: " " * len(m.group(0)), s)
    taken = [False] * len(s)
    out: list[tuple[int, int, str | None]] = []
    cont_min = 3 if mode == "note" else 1
    for name, rx in SAME_OBJECT_RULES[rule]:
        for m in rx.finditer(s):
            a, b = m.span()
            if any(taken[a:b]):
                continue
            if name not in ("reg_ebl", "reg_bmid") and _V3_OTHER_WORD.search(s[max(0, a - 12):a]) and not (
                    name == "COLL2" and re.search(r"Ist\s$", s[max(0, a - 4):a])):      # "Ist Ni 01234" is eBL's Ni.1234
                continue
            if name == "COLL" and m.groupdict().get("coll") == "N" and re.search(r"(?:\d\s?|\.)$", s[max(0, a - 3):a]):
                continue                        # "14 N 220", "3N-T": Nippur field numbers; "I.N. 1789": Nimrud
            g = m.groupdict()
            sfx = g.get("sfx") or g.get("dsfx") or ""
            if not sfx and mode == "field" and name not in ("reg_ebl", "reg_bmid"):
                sp = re.match(r"(?:\s?,\s?|\s)([a-zA-Z])(?=\s*(?:$|[+;,&)|]))", s[b:])   # "IM 044539,a", "AO 03271 A"
                if sp:
                    sfx, b = sp.group(1), b + sp.end()
            if name in ("reg_ebl", "reg_bmid", "reg_cdli", "reg_budot"):
                tag = g.get("tag") or (g.get("ptag") if g.get("ptag") in ("AH", "Bu") else "")
                ymd = (g["y"], g["md"]) if name not in ("reg_cdli", "reg_budot") else _v3_cdli_md(g["y"], g["m"], g["d"])
                key = _v3_reg(ymd[0], ymd[1], g["n"], tag, sfx) if ymd else None
                series = ("REG", ymd, tag) if ymd else None       # no key, so no continuation either
            elif name not in ("UM", "ASHM") and (_V3_RANGE.match(s[b:b + 12])
                                                 or re.search(r"\d\s?[-–]\s?$", s[max(0, a - 4):a])):
                key, series = None, None                    # a range ("K 1234-1240", "K 1234 - K 1240"): no key
            elif _V3_UNNUMBERED.match(s[b:b + 12]) or (name in ("RM", "SP") and not (g.get("rs") or g.get("ds"))
                                                        and g["n"] in ("2", "3", "4") and re.match(r"\s?,", s[b:])):
                key, series = None, None                    # "Rm 4 unnum", "Rm 2, II 151": a series with no number
            elif mode == "field" and (s[b:b + 1] == "?" or _V3_UNREAD.match(s[b:])) and not (
                    name == "BM" and re.match(r",\d+(?![\d.,/])", s[b:])):
                key, series = None, None    # "IM 0617??": uncertain; "AO 20001,[b]", "Ashm 1896-1908.O.9", "N 3 3157": unread
            elif name in ("COLL2", "UW", "OIMA"):
                coll = "OIM A" if name == "OIMA" else g["coll2"]
                key, series = museum_key_v2(f"{coll}{'' if name == 'OIMA' else ' '}{g['num']}{sfx}"), ("COLL", coll)
            elif name == "SUY":
                key, series = f"SU|{g['y']}-{int(g['n'])}{sfx.upper()}", None
            elif name in ("UM", "ASHM", "COLL"):
                coll = {"UM": "UM", "ASHM": "Ashm"}.get(name) or g["coll"] or g.get("collg")
                num = g["num"].replace(".", "-") if name == "ASHM" else g["num"]
                lot = re.match(r"\s?\((\d+)\)", s[b:])                     # "Ashm 1939-0332 (065)": one of a lot
                if lot:
                    num, b = f"{num}-{lot.group(1)}", b + lot.end()
                key, series = museum_key_v2(f"{coll} {num}{sfx}"), ("COLL", coll)
            else:
                ser = _V3_ROMAN.get((g.get("rs") or "").upper()) or (int(g["ds"]) if g.get("ds") else None)
                pre = f"{name}|{ser}-" if ser else f"{name}|"
                key, series = f"{pre}{int(g['n'])}{sfx.upper()}", ("SER", pre)
                sub = re.match(r",(\d+)(?![\d.,/])", s[b:]) if mode == "field" and name == "BM" else None
                if sub:                                                 # "BM 141850,08": one of a lot
                    key, b = f"{key}-{int(sub.group(1))}", b + sub.end()
            for i in range(a, b):
                taken[i] = True
            out.append((a, b, key))
            pos = b                                    # bare continuations: "+ 068009", "(+) 73", "& 0123a"
            while key and series and name not in ("reg_bmid", "UM", "ASHM"):
                c = re.match(r"\s*(?:\(\+\)|\+|&)\s*0*(\d+)([a-z]{1,2})?(?![\w.,'′’-]|\s?-\s?\d)", s[pos:])
                if not c or len(c.group(1).lstrip("0") or "0") < cont_min or any(taken[pos + c.start(1):pos + c.end()]):
                    break
                n2, sfx2 = c.group(1), c.group(2) or ""
                if series[0] == "REG":
                    k2 = _v3_reg(series[1][0], series[1][1], n2, series[2], sfx2)
                elif series[0] == "COLL":
                    k2 = museum_key_v2(f"{series[1]} {n2}{sfx2}")
                else:
                    k2 = f"{series[1]}{int(n2)}{sfx2.upper()}"
                a2, b2 = pos + c.start(1), pos + c.end()
                for i in range(a2, b2):
                    taken[i] = True
                out.append((a2, b2, k2))
                pos = b2
    return sorted(out)


def object_keys_v3(s: str, rule: str = SAME_OBJECT_RULE) -> set[str]:
    """The v3 keys of the museum numbers in a free text (a CDLI museum number or designation, an eBL id, accession or
    note), tagged "3:" ("BM —" -> set(); "K 09693+" -> {"3:K|9693"}; "81-2-4, 178" and "1881,0204.178" ->
    {"3:REG|1881,0204.178"}). rule: the key rule (numbers_v3)."""
    return {f"3:{k}" for _a, _b, k in numbers_v3(s, rule=rule) if k}


def ebl_record_keys_v3(rec: dict, rule: str = SAME_OBJECT_RULE) -> set[str]:
    """v3 keys of an eBL export record (data/ext/ebl_api): its museum number (the id), its accession (a registration
    number or a Kuyunjik-collection number: BM.47971 is 1881,1103.680, BM.36041 is Sp-III.586) and its British Museum
    link (externalNumbers.bmIdNumber "W_1881-0701-664", "W_K-9693", "W_Sp-II-331"). An accession without a number
    ("Rm" "unn") gives none. Where two of them give different registration numbers, the id's wins over the accession's
    and the accession's over the link's (eBL "1880,1112.2481" carries BM.32711's accession 1876,1117.2481; BM.42799's
    accession is 1881,0701.553 and its link 1881,0701.563): a registration number is one object, so a second one is a
    typo or a copied field, not a join. rule: the key rule (numbers_v3)."""
    out = object_keys_v3(rec.get("_id") or rec.get("id") or "", rule)
    reg = lambda ks: {k for k in ks if k.startswith("3:REG|")}  # noqa: E731
    acc = rec.get("accession") or {}
    if acc.get("prefix") and re.fullmatch(r"\d+", acc.get("number") or ""):
        ka = object_keys_v3(f"{acc['prefix']}.{acc['number']}" + (f".{acc['suffix']}" if acc.get("suffix") else ""), rule)
        out |= ka - reg(ka) if reg(out) else ka
    bm = ((rec.get("externalNumbers") or {}).get("bmIdNumber") or "").strip()
    if re.match(r"W_\d{4}-\d{4}-", bm):
        kb = object_keys_v3(bm, rule)
        out |= set() if reg(out) and not kb <= out else kb
    elif bm.startswith("W_"):
        mt = re.fullmatch(r"W_(K|SM|DT|Rm|Rm-II|Rm-III|Rm-IV|Sp|SP|Sp-II|Sp-III|BM)-(\d+)(?:-([a-z]{1,2}))?(?:_\d+)?", bm)
        if mt:
            pre = {"SM": "Sm", "SP": "Sp"}.get(mt.group(1), mt.group(1))
            out |= object_keys_v3(f"{pre}.{mt.group(2)}" + (f".{mt.group(3)}" if mt.group(3) else ""), rule)
    return out
