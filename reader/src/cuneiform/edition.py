"""A read written as an ATF edition (IDEAS I-239): a file a specialist opens, checks and corrects in their own tools
(CDLI, Oracc, eBL), one per tablet, in C-ATF (ASCII).

  readings     each line's words as the word layer read them (python -m cuneiform.word_layer, words.json; IDEAS I-293):
               values, determinatives in braces, signs of a word joined by '-', each value written so that it reads
               back as the sign the reader saw (cuneiform.writing.written_value: mu-kux(DU), I-535)
  doubt        '?' after each sign whose confidence is at or below the doubt threshold: the confidence of the lowest
               DOUBT_BUDGET share of the calibration signs (FINDINGS §65's 20% review flag), '{d?}' on a
               determinative; '!' (a correction) is never written: the reader reads no scribal error
  numbering    the edition's surfaces in order (@obverse, @bottom, @reverse, @top, @left, @right; an envelope's after
               @envelope; the seals last, as CDLI writes them after the envelope), @column N when the read split
               columns, lines numbered from 1 on each surface and column.
               No primes: the read records no broken start, so no line is numbered after a break
  unread       what was not read is marked (IDEAS I-240, cuneiform.unread; `$` lines, never signs or numbered lines,
               so the numbering and every score are those of the read lines): a surface the object has that was
               not read (an edge with no scale, a seal the CDLI catalogue records, an envelope its object type
               names that was not read) as its block and `$ (not read)`; the other sides of a prism, cone, barrel or
               cylinder as `$ (other sides not read: a <type>, ...)`; a face read with no line found:
               `$ (no text read)`; rows the reader saw and read no sign on: `$ (n row(s) seen, no signs read)` at
               their place, which states what was seen, not that text is there (on val such a row stood where the
               gold has a line the read missed 11 to 59% of the time, by period and position). Rows are recorded
               only on an obverse or reverse read in one column and one band (the cases measured), and marked
               only at the positions (top,
               between, bottom) where the period's val study (cuneiform.unread_markers, its RULE) found
               them a surer sign of a missed line than its control (unread.ROW_POSITIONS); the rest are counted in
               the header. Edge strips photographed that the period's edge read does not take are named in the
               header only (on val 1 of the 1,053 edges not read, these or unscaled, had gold text), as are
               surfaces with no view in the photo, edges read with no line found, and an id the catalogue does not
               hold; a read that did not record its empty rows and unread edges says so there
  provenance   a header of '#' comment lines: the reader model and its SHA-1, the decode, the word model, the photo,
               the doubt rule and the read it was fitted on, the run, the commit and the date, and each surface's state;
               per-sign confidence and calibrated P(right) go to the sidecar rows (Written.signs), not into the ATF

tablet_atf(...) writes one tablet; round_trip(...) reads the ATF back with cuneiform.atf and says where its signs or
words differ from the read's (an edition that does not read back as written stops its writer). Nothing here reads
files but run_doubt (the doubt rule of a scored read, for edition_atf.py --doubt-from and the portable release, which
ships each period's rule: cuneiform.portable.release): python -m cuneiform.edition_write writes a run's ATF (the portable
read runs it after its words), cuneiform.edition_eval measures it on val."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from . import atf as A, calibration as CAL, reading as Rd, tokenoptions as TO, unread as UR
from .writing import catf_sign, strict_written_value, written_value

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

VERSION = "v1"                      # the writer's conventions; a change of output changes it (v1: I-240's markers)
DOUBT_BUDGET = 0.2                  # FINDINGS §65: the 20% review flag (catches 41-50% of errors)
FACES = ("obverse", "reverse")
ORDER = ("obverse", "bottom", "reverse", "top", "left", "right")    # the edition's order of a tablet's surfaces
NOT_READ = "$ (not read)"
NO_TEXT = "$ (no text read)"
OTHER_SIDES = "other sides"         # unread.surfaces' name for a prism's (cone's, ...) sides beyond the two read

Lines = dict[str, dict[str, list[tuple[int, "Mapping[str, Any]"]]]]   # surface -> column -> [(index, predicted line)]


@dataclass(frozen=True)
class Doubt:
    """When a sign gets '?': confidence <= below. The map confidence -> P(right) (§65's isotonic fit, its bin upper
    edges and P per bin), where both were fitted, and the reader model whose confidences they read (its SHA-1: another
    reader's confidences mean something else)."""
    below: float
    edges: tuple[float, ...]
    p: tuple[float, ...]
    fitted_on: str
    n_signs: int
    reader_sha1: str
    budget: float = DOUBT_BUDGET
    calibration: str = CAL.VERSION      # the method that fitted edges and p (cuneiform.calibration.VERSION)

    def p_right(self, conf: float) -> float:
        return round(CAL.p_right(conf, (self.edges, self.p)), 4)

    def doubtful(self, conf: float) -> bool:
        return conf <= self.below

    def as_dict(self) -> dict[str, Any]:
        return {"below": self.below, "budget": self.budget, "fitted_on": self.fitted_on, "n_signs": self.n_signs,
                "reader_sha1": self.reader_sha1, "edges": list(self.edges), "p": list(self.p), "finding": "§65",
                "calibration": self.calibration}

    @classmethod
    def from_dict(cls, x: Mapping[str, Any]) -> Doubt:
        return cls(x["below"], tuple(x["edges"]), tuple(x["p"]), x["fitted_on"], x["n_signs"], x["reader_sha1"],
                   x["budget"], x.get("calibration", CAL.V1))    # a rule stored without it predates the record: v1


def fit_doubt(hits: Iterable[tuple[float, bool]], fitted_on: str, reader_sha1: str,
              budget: float = DOUBT_BUDGET) -> Doubt:
    """The doubt rule from scored signs HITS (confidence, right, ...: score.Score.hits) of a read by the reader
    READER_SHA1: §65's isotonic map and the BUDGET quantile of their confidences. No sign stops (rule 4)."""
    h = [(float(c), bool(ok)) for c, ok, *_ in hits]
    if not h:
        raise ValueError(f"no scored sign to fit the doubt threshold on ({fitted_on})")
    edges, ps = CAL.fit_isotonic(h, digits=5)
    return Doubt(doubt_below([c for c, _ in h], budget), tuple(round(float(e), 5) for e in edges),
                 tuple(round(float(p), 4) for p in ps), fitted_on, len(h), reader_sha1, budget)


def doubt_below(confs: Sequence[float], budget: float = DOUBT_BUDGET) -> float:
    """The doubt threshold: the BUDGET quantile of the scored signs' confidences CONFS (fit_doubt's, and the drafts
    release's, cuneiform.release)."""
    if not confs:
        raise ValueError("no scored sign to fit the doubt threshold on")
    return round(float(np.quantile(list(confs), budget)), 5)


def run_doubt(run: str, runs: Path | None = None) -> Doubt:
    """The doubt rule fitted on every scored sign of RUN (a scored read under RUNS), for the reader its config.json
    names (model_sha1); a run whose config names no reader stops (rule 4). The one function here that reads files."""
    from . import ondisk as OD, runs as RU, score as S
    d = RU.run_dir(run, runs)
    sha = OD.RunConfig.read(d / "config.json").as_dict().get("model_sha1")
    if not sha:
        raise ValueError(f"{run}: config.json names no reader model_sha1, so no doubt rule can name its reader")
    tabs, _no_gold = RU.scored_tablets(run, runs)
    G = RU.RunGold(d)
    return fit_doubt([h for pid, pr, gp in tabs for h in S.calibration_hits(G(pid, gp), pr, G.version)], run, sha)


@dataclass(frozen=True)
class Header:
    """What the header says, one '#' line each."""
    reader: str                       # the reader model, with its SHA-1
    decode: str                       # how the lines were decoded
    words: str                        # the word model, with its SHA-1
    run: str                          # the read (run) this edition is written from
    written: str                      # the date and commit of the writing
    doubt: str                        # the '?' rule, or why there is none
    unread: str | None = None         # what is marked not read, where the catalogue facts came from (unread_text;
    #                                   the run's: dataclasses.replace)
    photo: str = "not recorded"       # the tablet's photo (one per tablet: dataclasses.replace)
    catalogue: Mapping[str, str] | None = None   # {surface: why} the catalogue says the object has and the read did
    #                                   not read (unread.surfaces; the tablet's: dataclasses.replace)
    positions: str | None = None      # why the photo's positions are left out (the release's positions_withheld,
    #                                   I-705: no record identifies the photo); None: no such line

    gold_parse: str | None = None  # None preserves the historical edition format

    def lines(self) -> list[str]:
        if self.unread is None or self.catalogue is None:
            raise ValueError("the header has no unread rule or no catalogue surfaces: dataclasses.replace(header, "
                             "unread=unread_text(...), catalogue=unread.surfaces(...))")
        rows = [("reader", self.reader), ("decode", self.decode), ("words", self.words), ("photo", self.photo),
                *([("positions", self.positions)] if self.positions is not None else []), ("read", self.run),
                ("written", self.written), ("doubt", self.doubt), ("unread", self.unread)]
        if self.gold_parse is not None:
            A.gold_parse_options(self.gold_parse)
            rows.append(("ATF parser", self.gold_parse))
        return [comment(f"# {k}: {v}") for k, v in rows]


def unread_text(catalogue: str) -> str:
    """The header's unread line: what is marked, CATALOGUE where the seals and object types came from (or why they
    are not known)."""
    return (f"marked with '$' lines (markers {UR.VERSION}): rows the reader saw and read no sign on, where the "
            f"period's val study found them a sign of a missed line; edges it could not read (no scale, or too "
            f"large); and from {catalogue} the seals, envelopes and other sides not read")


def doubt_text(doubt: Doubt | None, why_none: str | None = None, *, cite: bool = True) -> str:
    """The header's doubt line: the rule and where it was fitted, or why no sign is marked (a reason is required).
    CITE: name the finding the rule comes from (a public model version's edition states the rule in plain words)."""
    if doubt is None:
        if why_none is None or why_none.strip() == "":
            raise ValueError("an edition with no doubt rule says why")
        return f"no sign marked '?': {why_none}"
    return (f"'?' after a sign of confidence <= {doubt.below:.4g}, the lowest {doubt.budget:.0%} of the "
            f"{doubt.n_signs:,} scored signs of {doubt.fitted_on}{' (FINDINGS §65)' if cite else ''}; each sign's "
            "P(right) on that map "
            "is in the sidecar")


def writer_version(parser: str | None) -> str:
    """v2 names the parser and checks raw word labels. Unversioned words keep the v1 format."""
    return VERSION if parser is None else "v2"


def word_parser(record: Mapping[str, Any]) -> str | None:
    """The prediction parser on a checked words record. A historical record has no binding."""
    binding = record.get("reader_parse")
    return None if binding is None else str(binding["version"])


def run_header(cfg: Mapping[str, Any], run: str, words: Mapping[str, Any], written: str, doubt: str) -> Header:
    """The header of a tablet read by RUN, whose config.json is CFG (face_infer.py's: model, model_sha1, scale,
    decoding, lm, written, commit), with the words of the word model WORDS names (model, model_sha1). A config with no
    reader model stops (rule 4). Its unread rule (the run's), photo and catalogue surfaces (the tablet's) are set by
    dataclasses.replace(header, unread=..., photo=..., catalogue=...)."""
    if not cfg.get("model") or not cfg.get("model_sha1"):
        raise ValueError(f"{run}: config.json names no reader model (model, model_sha1)")
    lm = cfg.get("lm") or {}
    dec = [str(cfg.get("decoding") or "decode not recorded"), f"scale {cfg.get('scale') or 'not recorded'}"]
    if lm:
        dec.append(f"LM {lm.get('path')} (SHA-1 {str(lm.get('sha1'))[:10]}), alpha {lm.get('alpha')}, beta "
                   f"{lm.get('beta')}, blank penalty {lm.get('blank')}")
    return Header(reader=f"{cfg['model']} (SHA-1 {cfg['model_sha1'][:10]})", decode="; ".join(dec),
                  words=f"{words['model']} (SHA-1 {str(words['model_sha1'])[:10]})",
                  run=f"{run}, read {cfg.get('written') or 'at a time not recorded'} at commit "
                      f"{cfg.get('commit') or 'not recorded'}",
                  written=written, doubt=doubt, gold_parse=word_parser(words.get('record', {})))


def comment(s: str) -> str:
    """One '#' comment line: no line break inside it."""
    return " ".join(s.split())


def surface_key(surface: str) -> tuple[int, int, str]:
    """Edition order: the tablet's surfaces (ORDER), any other, its other sides, then the envelope (an unread one,
    then its faces in ORDER), then the seals: CDLI writes a tablet & envelope's seals after `@envelope` (2,399 texts
    of its 2026 ATF, 13 before), and they read back as the envelope's, where they are rolled."""
    env = surface.startswith("envelope")
    base = surface.removeprefix("envelope ")
    if base.startswith("seal "):
        return (2, 0, base)
    rest = {OTHER_SIDES: 1, "envelope": -1}.get(base, 0)
    return (int(env), ORDER.index(base) if base in ORDER else len(ORDER) + 1 + rest, base)


def at_line(surface: str) -> str:
    """A surface's `@` line: @seal 1, else its last word (@obverse of 'envelope obverse', @envelope)."""
    return "@" + (surface if surface.startswith("seal ") else surface.split()[-1])


def not_read(n: int) -> str:
    """The marker of N rows the reader saw and read no sign on: what was seen, not a claim that text is there."""
    return f"$ ({n} row{'s' * (n != 1)} seen, no signs read)"


def column_key(column: str) -> tuple[int, str]:
    """Columns in number order (2 before 10)."""
    return len(column), column


def text_id(pid: str) -> tuple[str, str]:
    """(ATF text id, designation) of a tablet id: a CDLI P-number is its own id; any other (an eBL museum number) gets
    the placeholder X000000, the id C-ATF gives a text with no CDLI number, its own id the designation."""
    if len(pid) == 7 and pid[0] == "P" and pid[1:].isdigit():
        return pid, pid
    return "X000000", pid


def line_signs(atf: str, *, gold_parse: str | None = None) -> list[str]:
    """The sign names of a predicted line (its ATF of sign names), as add_words.py reads them."""
    if gold_parse is None:
        options = {}
    else:
        from .score import token_options
        options = token_options(gold_parse)
    return [t.sign for t in A.tokenize(atf, **options) if isinstance(t, A.Sign)]


def sign_confs(atf: str, conf: Sequence[float], where: str, *, gold_parse: str | None = None) -> list[float]:
    """One confidence per sign of a predicted line ATF (line_signs): readers write one per space-separated token, and
    a token the tokenizer splits (a count of 10-59 disz is its tens and units, gold parse v5) gives each of its signs
    the token's, as the scorer reads them (score.load_prediction). A list that fits neither stops."""
    return [float(c) for c in per_sign(atf, conf, where, "sign confidences", gold_parse=gold_parse)]


def per_sign[T](atf: str, values: Sequence[T], where: str, what: str, *, gold_parse: str | None = None) -> list[T]:
    """VALUES (one per space-separated token of a predicted line ATF, or one per sign) as one per sign (line_signs): a
    token the tokenizer splits gives each of its signs the token's value (a reader's sign_conf and sign_xy are per
    token). WHAT names the values in the error when they fit neither."""
    n = len(line_signs(atf, gold_parse=gold_parse))
    toks = atf.split()
    if len(values) == len(toks):
        out = [v for t, v in zip(toks, values) for _ in line_signs(t, gold_parse=gold_parse)]
        if len(out) == n:
            return out
    if len(values) == n:
        return list(values)
    raise ValueError(f"{where}: {len(values)} {what} fit neither its {len(toks)} tokens nor its signs")


def word_text(signs: Sequence[str], parts: Sequence[Sequence[Any]], doubt: Sequence[bool]) -> str:
    """A word in C-ATF from its PARTS (separator, value, determinative, sign index; reading.sign_words), each value
    written for its sign (written_value), a '?' after each doubtful one ('{d?}' on a determinative). With no doubt it
    is reading.sign_words' 'w' (words.json written before I-535 wrote the bare value: its parts are the same)."""
    return _word_text(signs, parts, doubt, written_value)


def _word_text(signs: Sequence[str], parts: Sequence[Sequence[Any]], doubt: Sequence[bool],
               spell: Callable[[str, str], str]) -> str:
    out = ""
    for sep, v, det, k in parts:
        s = spell(v, signs[k]) + ("?" if doubt[k] else "")
        out += f"{sep}{{{s}}}" if det else f"{sep}{s}"
    return out


def strict_word_line(
    signs: Sequence[str], words: Sequence[Mapping[str, Any]], doubt: Sequence[bool], *, gold_parse: str,
) -> str:
    """Write one nonempty line from sign identities and reading.sign_words parts for an explicit parser.

    Ignore the legacy display spelling 'w'. Check against the input labels in order, including the
    indices of repeated signs, determinatives and word boundaries. Use the same parser on reimport.
    """
    options = A.gold_parse_options(gold_parse)
    if not signs or len(signs) != len(doubt):
        raise ValueError("expected a nonempty line with one doubt flag per sign")
    expected = []
    for i, word in enumerate(words):
        parts = word["parts"]
        if not parts or list(word["k"]) != [k for _, _, _, k in parts]:
            raise ValueError(f"word {i}: missing parts or inconsistent sign indices")
        for sep, value, det, k in parts:
            if k != len(expected) or k >= len(signs) or sep not in ("", "-"):
                raise ValueError(f"word {i}: invalid separator or sign index {k}")
            expected.append((A.Sign(value, signs[k], det=det), i))
    if len(expected) != len(signs):
        raise ValueError("words do not cover the line")

    def spell(value: str, sign: str) -> str:
        return strict_written_value(value, sign, gold_parse=gold_parse)

    body = " ".join(_word_text(signs, w["parts"], doubt, spell) for w in words)
    lines = A.parse("1. " + body, **options).lines
    if (len(lines) != 1 or lines[0].raw != body
            or [(t, t.word) for t in lines[0].tokens] != expected):
        raise ValueError(f"{gold_parse}: written line does not preserve its signs and word labels")
    return body


def _export_label(value: str, sign: str, gold_parse: str) -> str:
    """Allow a compound's own class case and the v5 parser's single tens spelling only."""
    if value.startswith("|") and value.endswith("|") and value.upper() == sign:
        # v7 reads a compound's ATF x as X in the reading, but × in its class.
        return catf_sign(sign).upper() if gold_parse == "v7" else sign
    if gold_parse == "v5" and len(parts := TO.split_value(value)) == 1:
        return parts[0]
    return value


def export_words(signs: Sequence[str], words: Sequence[Mapping[str, Any]], doubt: Sequence[bool],
                 *, gold_parse: str) -> tuple[list[str], list[str]]:
    """Return checked word spellings and unmarked sidecar readings. Leave raw model parts untouched."""
    canonical = [{**w, "parts": [(sep, _export_label(v, signs[k], gold_parse), det, k)
                                  for sep, v, det, k in w["parts"]]} for w in words]
    body = strict_word_line(signs, canonical, doubt, gold_parse=gold_parse)
    readings = []
    for word in canonical:
        for _, v, det, k in word["parts"]:
            token = strict_written_value(v, signs[k], gold_parse=gold_parse)
            readings.append("{" + token + "}" if det else token)
    return body.split(" "), readings


@dataclass
class Written:
    """One tablet's edition: the ATF text, one sidecar row per sign, its lines and its signs marked '?'."""
    atf: str = ""
    signs: list[dict[str, Any]] = field(default_factory=list)
    lines: int = 0
    doubtful: int = 0
    markers: int = 0                  # rows decoded empty marked between the read lines


def unread_of(pred: Mapping[str, Any], catalogue: Mapping[str, str]) -> dict[str, str]:
    """{surface: why} of every surface marked not read: the edges the read could not scale, the edge strips the
    period's edge read does not take (the read's unread record), and CATALOGUE's (unread.surfaces)."""
    rec = UR.recorded(pred) or {}
    both = {**(rec.get("edges_not_read") or {}), **dict(pred.get("edges_unread") or {}), **catalogue,
            **dict(pred.get("faces_unread") or {})}
    return {str(k): str(v) for k, v in both.items()}


def place(b: int, last: int) -> str:
    """Where a row with B read lines above it stands on a face of LAST read lines: top, between or bottom."""
    return "top" if b == 0 else "bottom" if b >= last else "between"


def marked_rows(pred: Mapping[str, Any], by: Lines) -> dict[tuple[str, str], dict[int, int]]:
    """The empty rows the edition marks: {(surface, column): {read lines above: rows}}, at the positions the read's
    period marks (unread.marked_positions), on a face with a read line."""
    rec = UR.recorded(pred) or {}
    where = UR.marked_positions(rec)[0]
    out: dict[tuple[str, str], dict[int, int]] = {}
    for s, cs in (rec.get("rows_empty") or {}).items():
        for c, v in cs.items():
            last = len(by.get(s, {}).get(c, []))
            out[(s, c)] = {b: k for b, k in UR.runs(v) if last and place(b, last) in where}
    return out


def rows_state(pred: Mapping[str, Any], by: Lines) -> str:
    """The header's line on the rows decoded empty: how many, how many are marked, or that the read did not record
    them."""
    rec = UR.recorded(pred)
    if rec is None:
        return comment(f"# rows decoded empty, edges not taken: {UR.NOT_RECORDED}")
    n = sum(len(v) for cs in rec["rows_empty"].values() for v in cs.values())
    m = sum(sum(v.values()) for v in marked_rows(pred, by).values())
    why = UR.marked_positions(rec)[1]
    return comment(f"# rows seen, no signs read (obverse and reverse read in one column and band): {n}; marked: {m}, "
                   f"{why}")


def surface_states(pred: Mapping[str, Any], by: Lines, unread: Mapping[str, str]) -> list[str]:
    """The header's line for each surface the read looked at or that is marked: lines read, read with no line found,
    not read (UNREAD: unread_of, and why), or no view in the photo (why); then the rows decoded empty. An envelope
    photo that is not there is not named: it says nothing about the tablet (most have no envelope)."""
    absent = {**(pred.get("faces_absent") or {}), **(pred.get("edges_absent") or {})}
    out = []
    for s in sorted({*(pred.get("faces_read") or []), *(pred.get("edges_read") or {}), *unread, *absent, *by},
                    key=surface_key):
        n = sum(len(v) for v in by.get(s, {}).values())
        state = (unread[s] if s == UR.NOT_KNOWN else f"not read ({unread[s]})" if s in unread else f"no view in the photo ({absent[s]})" if s in absent
                 else f"{n} line{'s' * (n != 1)} read" if n else "read, no line found")
        out.append(comment(f"# {s}: {state}"))
    return [*out, rows_state(pred, by)]


def word_index_problem(words: Sequence[Mapping[str, Any]], n_signs: int) -> str | None:
    """Each word must point to exactly its own parts, in the order the line presents them."""
    start = 0
    for j, word in enumerate(words):
        indices = list(word["k"])
        if not indices or indices != [k for _, _, _, k in word["parts"]]:
            return f"word {j + 1}: inconsistent sign indices and parts"
        if indices != list(range(start, start + len(indices))):
            return f"word {j + 1}: expected consecutive signs from {start}, got {indices}"
        start += len(indices)
    if start != n_signs:
        return f"words cover {start} signs, the line has {n_signs}"
    return None


def edition_line(where: str, L: Mapping[str, Any], words: Mapping[str, Any], doubt: Doubt | None,
                 *, gold_parse: str | None = None) -> tuple[str, list[dict[str, Any]], int]:
    """(the line's words in C-ATF, a sidecar row per sign without its place, its signs marked '?') of predicted line
    L and its WORDS (words.json's line). Words that do not cover the line's signs once each stop."""
    signs = line_signs(L["atf"], gold_parse=gold_parse)
    conf = sign_confs(L["atf"], L.get("sign_conf") or [], where, gold_parse=gold_parse)
    w = words["words"]
    if (problem := word_index_problem(w, len(signs))) is not None:
        raise ValueError(f"{where}: {problem}: add the words again")
    flag = [i in words.get("literal_slots", ()) or (doubt.doubtful(x) if doubt else False)
            for i, x in enumerate(conf)]
    if gold_parse is None:
        plain = [False] * len(signs)
        reading = [word_text(signs, [("", v, det, k)], plain) for x in w for _sep, v, det, k in x["parts"]]
        spellings = [word_text(signs, x["parts"], flag) for x in w]
    else:
        try:
            spellings, reading = export_words(signs, w, flag, gold_parse=gold_parse)
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from e
    rows = [{"sign": k, "name": sg, "reading": reading[k], "conf": round(conf[k], 4),
             "p_right": doubt.p_right(conf[k]) if doubt else None, "doubt": flag[k]} for k, sg in enumerate(signs)]
    return " ".join(spellings), rows, sum(flag)


def _display_header(header: Header, by: Lines, words: Sequence[Mapping[str, Any]]) -> list[str]:
    head = header.lines()
    if by and all(surface.startswith("envelope ") for surface in by):
        head.append(A.SEPARATE_ENVELOPE)
    if any(line.get("literal_slots") for line in words):
        head = [row.replace("no sign marked '?':", "no confidence threshold:") for row in head]
        head.append("# Sign-only readings: ? also marks a sign whose word reading could not be verified.")
    return head


def tablet_atf(pid: str, pred: Mapping[str, Any], words: Sequence[Mapping[str, Any]], header: Header,
               doubt: Doubt | None) -> Written:
    """PID's edition from its prediction PRED (score.py's format: lines with surface, column, atf, sign_conf) and its
    words WORDS (words.json's lines for PID, one per predicted line, in the same order). DOUBT None: no '?' (the header
    says why). The header's catalogue surfaces are marked not read; a header without them stops (Header.lines).
    A words line that does not cover its line's signs once each stops (the predictions changed since the words were
    added), as does a line whose sign confidences do not match its signs."""
    lines = pred["lines"]
    if len(words) != len(lines):
        raise ValueError(f"{pid}: {len(lines)} predicted lines, {len(words)} lines of words: add the words again")
    gold_parse = header.gold_parse
    by: Lines = {}
    for i, L in enumerate(lines):
        if line_signs(L["atf"], gold_parse=gold_parse):                      # a line of no sign is not in the edition
            by.setdefault(L["surface"], {}).setdefault(str(L.get("column", "0")), []).append((i, L))
    head = _display_header(header, by, words)
    unread = unread_of(pred, header.catalogue or {})
    rows = marked_rows(pred, by)
    blocks = set(unread) - set((UR.recorded(pred) or {}).get("edges_not_read") or {}) - {UR.NOT_KNOWN}   # header only
    tid, name = text_id(pid)
    out = Written()
    text = [f"&{tid} = {name}", *head, *surface_states(pred, by, unread), "@tablet"]
    on_env = False
    for s in sorted(set(by) | {f for f in pred.get("faces_read") or [] if f.split()[-1] in FACES} | blocks,
                    key=surface_key):
        if s == OTHER_SIDES:
            text.append(comment(f"$ (other sides not read: {unread[s]})"))
            continue
        if s.startswith("envelope ") and not on_env:
            text.append("@envelope")
            on_env = True
        text.append(at_line(s))
        on_env = on_env or s == "envelope"
        if s in unread or s not in by:
            text.append(NOT_READ if s in unread else NO_TEXT)
            continue
        for c in sorted(by[s], key=column_key):
            text += [f"@column {c}"] if c != "0" else []
            marks = rows.get((s, c)) or {}
            for n, (i, L) in enumerate(by[s][c], 1):
                text += [not_read(marks[n - 1])] if n - 1 in marks else []
                atf, sg, nd = edition_line(f"{pid} line {i}", L, words[i], doubt, gold_parse=gold_parse)
                text.append(f"{n}. {atf}")
                out.signs += [{"id": pid, "surface": s, "column": c, "line": str(n), **r} for r in sg]
                out.lines += 1
                out.doubtful += nd
            text += [not_read(k) for b, k in marks.items() if b >= len(by[s][c])]
            out.markers += sum(marks.values())
    out.atf = "\n".join(text) + "\n"
    return out


def read_back(value: str, sign: str) -> str:
    """The reading cuneiform.atf gives VALUE as the edition writes it for SIGN (written_value): the value itself, or
    the parser's own spelling of it (30(disz), the class 3(U) under gold parse v5, reads back as 3(u)). A written value
    that is not one sign is left as it is: the round trip's sign check reports it."""
    s = [t for t in A.tokenize(written_value(value, sign)) if isinstance(t, A.Sign)]
    return s[0].reading if len(s) == 1 else value


def word_numeric_problem(words: Sequence[Mapping[str, Any]], readings: Iterable[str]) -> str | None:
    """Check public word spellings independently of the marked ATF edition."""
    values = [v for x in words for _, v, _, _ in x["parts"]]
    tokens = A.tokenize(" ".join(readings))
    return _numeric_problem(values, [s for s in tokens if isinstance(s, A.Sign)])


def public_words(signs: Sequence[str], words: Sequence[Mapping[str, Any]], *, gold_parse: str | None) -> list[str]:
    """Render the unmarked words for the public index with the same checks as the edition."""
    plain = [False] * len(signs)
    if gold_parse is not None:
        return export_words(signs, words, plain, gold_parse=gold_parse)[0]
    spellings = [word_text(signs, x["parts"], plain) for x in words]
    if (problem := word_numeric_problem(words, spellings)) is not None:
        raise ValueError(problem)
    return spellings


def _place_value(value: str) -> bool:
    """In v5 a comma-separated number is a single label. Do not split it into v6 signs."""
    return "," in value and TO.PLACE_VALUE.fullmatch(value.lower()) is not None


def _numeric_problem(values: Sequence[str], got: Sequence[A.Sign]) -> str | None:
    """Check v5 numerical readings against model parts independently of written_value's sign fallback.
    Allow the parser's own tens spelling (30(disz) -> 3(u)), never a substitution inferred from the glyph.
    """
    if len(values) != len(got):
        if (any(TO.NUMERAL.match(v.lower()) or _place_value(v) for v in values)
                or any(TO.NUMERAL.match(s.reading) or _place_value(s.reading) for s in got)):
            return f"cannot align numeric readings: {len(values)} values, {len(got)} signs"
        return None
    for i, (value, s) in enumerate(zip(values, got, strict=True)):
        if value == s.reading:
            continue
        count = TO.NUMERAL.match(value.lower()) or TO.NUMERAL.match(s.reading)
        if (_place_value(value) or _place_value(s.reading)
                or (count and TO.split_value(value.lower()) != [s.reading])):
            return f"sign {i + 1} ({s.sign}): numeric reading changed from {value!r} to {s.reading!r}"
    return None


def round_trip(atf: str, pred: Mapping[str, Any], words: Sequence[Mapping[str, Any]],
               *, gold_parse: str | None = None) -> list[str]:
    """Where the edition ATF, read back by cuneiform.atf.parse, differs from the read it was written from: per line,
    its surface, column, sign names and words against the prediction's and words.json's (each value as the parser
    spells it: read_back), checking numeric readings directly against the parts. Lines of no sign are omitted."""
    t = A.parse(atf, **(A.gold_parse_options(gold_parse) if gold_parse is not None else {}))
    stamps = [s for s in atf.splitlines() if s.startswith("# ATF parser:")]
    if stamps != ([f"# ATF parser: {gold_parse}"] if gold_parse is not None else []):
        return [f"expected ATF parser {gold_parse}, found {stamps}"]
    want = []
    for i, L in enumerate(pred["lines"]):
        signs = line_signs(L["atf"], gold_parse=gold_parse)
        if not signs:
            continue
        parts = sorted((k, v, det) for x in words[i]["words"] for _sep, v, det, k in x["parts"])
        ends = {x["k"][-1] for x in words[i]["words"]}
        labels = [(_export_label(v, signs[k], gold_parse) if gold_parse is not None else read_back(v, signs[k]),
                   det, k in ends) for k, v, det in parts]
        want.append((L["surface"], str(L.get("column", "0")), signs, Rd.words(labels), [v for _, v, _ in parts]))
    want.sort(key=lambda x: (surface_key(x[0]), column_key(x[1])))
    got = [(L.surface, L.column, [s.sign for s in L.signs],
            [Rd.words([(s.reading, s.det, j == len(w) - 1) for j, s in enumerate(w)])[0] for w in Rd.line_words(L)])
           for L in t.lines]
    out = []
    if len(got) != len(want):
        out.append(f"{len(want)} lines written, {len(got)} read back")
    for j, (a, b) in enumerate(zip(want, got)):
        if (problem := _numeric_problem(a[4], t.lines[j].signs)) is not None:
            out.append(f"line {j + 1} ({a[0]}): {problem}")
        for what, x, y in (("surface", a[0], b[0]), ("column", a[1], b[1]), ("signs", a[2], b[2]),
                           ("words", a[3], b[3])):
            if x != y:
                out.append(f"line {j + 1} ({a[0]}): {what} {x!r} read back as {y!r}")
    return out
