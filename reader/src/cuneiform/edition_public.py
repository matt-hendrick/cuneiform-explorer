"""An edition's header in plain words (IDEAS I-540, I-560, I-710): a public edition (a release's, or a public model
version's portable read, edition_write --public) names nothing of this repository (no card id, code name, research
model name or version tag) and none of its jargon.

The editions are written by cuneiform.edition, whose header quotes what the read recorded (face_infer.py's reasons:
"segment_faces found no reverse view in the photo", "the obverse has < 3 DETR boxes: no scale for the strip", a
guard's card id, the reader's research name). For a public edition each '#' line is rewritten here (REWRITES, one
plain sentence per recorded reason), then checked (LEAKS): a line that still holds a research term stops the write,
naming it, so a reason a later read records gets its plain wording here before any public edition shows it (rule 4,
never silently passed through). Only comment lines change: the lines read, and so the round trip, are untouched.

decode() is the plain line for how a read was decoded; UNREAD the header's line on what the '$' lines mark. The module
is in the portable reader's closure (portable.source_build), so the release and the portable writer share it."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from cuneiform.errors import ConfigError, GuardError
from cuneiform import readcounts as RCN

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

# (pattern, plain wording) for each reason a read records, applied in order to every '#' line of an edition
REWRITES: tuple[tuple[re.Pattern[str], str], ...] = tuple((re.compile(p), r) for p, r in (
    (r"segment_faces found no separate view \(the photo is (?:read as )?one undivided view\)",
     "the photo shows the tablet as one undivided view"),
    (r"segment_faces found no (\w+) view in the photo", r"no \1 view was found in the photo"),
    (r"segment_faces found no (\w+) view next to the obverse", r"no \1 edge view was found beside the obverse"),
    (r"segment_faces found a (\w+) view only beside the reverse, none beside the obverse",
     r"a \1 edge view was found only beside the reverse, none beside the obverse"),
    (r"\w+: a face view, not an edge \(I-\d+\): ([\d.]+) of the obverse's (\w+) \(face-shaped at >= [\d.]+\)",
     r"the view beside the obverse is a face, not an edge (\1 of the obverse's \2)"),
    (r"\w+: a face view, not an edge \(I-\d+\): the (\w+) read again \(likeness [\d.]+ >= [\d.]+\)",
     r"the view beside the obverse is the \1 again, not an edge"),
    (re.escape(RCN.EDGE_NO_SCALE), "fewer than 3 signs were detected on the obverse, so the edge could not be sized"),
    (re.escape(RCN.EDGE_TOO_LARGE), "the image of the edge is too large to read"),
    (r": no view in the photo \(", ": no view found in the photo ("),
    (r"none: row markers not measured for [^;]+$", "none: no rule for marking them applies to this read"),
    (r"\(where the period's val study found them a sign of a missed line\)",
     "(where, on held-out tablets, such a row was measured to be a sign of a missed line)"),
    (r"none \(no position was a surer sign of a missed line than its control on val\)",
     "none (on held-out tablets, no place was measured where such a row was a sign of a missed line)"),
))
# research terms no public line may hold (beside the period's own research names, which atf() is given)
LEAKS = re.compile(r"(?:\b|_)[Ii]-?\d{3,}|\bF-\d{4}\b|FINDINGS|IDEAS|segment_faces|DETR|\bdetr\b|FACE_MAX_CELLS|NSCALE|"
                   r"\bsignlm|bilstm|\bLM\b|\bval\b|markers v\d|mp-face|§|\bq\d\d\b|heuristic|oracle|\bCTC\b|decode_witness")

UNREAD = ("marked with '$' lines: rows the reader saw and read no sign on, where a rule measured on held-out tablets "
          "marks them (the rows line below says how many it marked); edges it could not read (too few signs "
          "detected to size them, or too large); and, from {catalogue}, the seals, envelopes and other sides not "
          "read")

# how a read was decoded (config.json's decoding and scale), in plain words
DECODING = {"beam + sign LM": "beam search with a model of likely sign sequences",
            "greedy": "the most likely sign at each step"}
SCALE = {"detr": "each face scaled by the signs a detector found on it, or by an estimate of its line spacing where "
                 "it found fewer than three",
         "est": "each face scaled by an estimate of its line spacing",
         "nsel": "each face scaled by a model's count of its lines",
         "self": "each face read at the scale the reader was surest of"}


def decode(c: Mapping[str, object] | None) -> str:
    """The header's decode line from a read's config.json (C; None for a read before it): its decoding and scale in
    plain words; a value with no plain wording here stops."""
    if c is None:
        return "not recorded"
    out = []
    for key, words in (("decoding", DECODING), ("scale", SCALE)):
        v = c.get(key)
        if v is None:
            out.append(f"{key} not recorded")
        elif v in words:
            out.append(words[str(v)])
        else:
            raise ConfigError(reason=f"config.json {key} {v!r} has no plain wording for a public edition: add it to "
                                     f"cuneiform.edition_public ({sorted(words)})", setting=key)
    return ", ".join(out)


def line(s: str) -> str:
    """One '#' line with every recorded reason in plain words (REWRITES)."""
    for pat, plain in REWRITES:
        s = pat.sub(plain, s)
    return s


def leak(s: str, names: Iterable[str]) -> str | None:
    """The first research term in S (LEAKS, or one of NAMES), or None."""
    m = LEAKS.search(s)
    return m.group(0) if m else next((n for n in names if n and n in s), None)


def record(value: object, where: str, key: str = "") -> None:
    """Check every string in VALUE (a public edition's record, atf.json: nested dicts and lists) as atf checks a
    header line: one that holds a research term (LEAKS) stops, naming WHERE and its KEY."""
    if isinstance(value, dict):
        for k, v in value.items():
            record(v, where, f"{key}.{k}" if key else str(k))
    elif isinstance(value, list | tuple):
        for i, v in enumerate(value):
            record(v, where, f"{key}[{i}]")
    elif isinstance(value, str) and (bad := leak(value, ())) is not None:
        raise GuardError(subject=f"{where} {key}", reason=f"a public edition record names {bad!r}, not for a public "
                                                          f"edition: say it in plain words\n  {value}",
                         guard="public-release")


def atf(text: str, where: str, names: Iterable[str]) -> str:
    """TEXT (an edition) with its '#' lines in plain words, each checked: one that still holds a research term
    (LEAKS, or one of NAMES: the period's run, model and set names) stops, naming it and WHERE. Other lines are
    returned byte for byte."""
    names = [n for n in names if n]
    out = []
    for raw in text.split("\n"):
        s = line(raw) if raw.startswith("#") else raw
        bad = leak(s, names) if raw.startswith("#") else None
        if bad is not None:
            raise GuardError(subject=where, reason=f"an edition header line names {bad!r}, not for a public edition: "
                                                  f"give its reason plain words in cuneiform.edition_public.REWRITES"
                                                  f"\n  {s}", guard="public-release")
        out.append(s)
    return "\n".join(out)
