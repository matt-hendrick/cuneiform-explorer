"""The release row base, nested tablet records and downloadable edition rows."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from . import credits as CR


class Strict(BaseModel):
    """A release model: strict types, no unknown field, frozen."""
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


# ---- tablets.parquet ----------------------------------------------------------------------------------------------
def is_envelope(surface: str) -> bool:
    return surface == "envelope" or surface.startswith("envelope ")


class EnvelopePhoto(Strict):
    """The separate photograph read for envelope surfaces. Unlocated text only. A missing credit
    means no caption was verified for this image. The tablet photograph has its own attribution. display, its basis
    and the caption's licence (with its link) as for the tablet photograph (TabletRow.photo_display)."""
    url: str
    page_url: str
    source: Literal["CDLI"]
    credit: str | None
    sha256: str
    bytes: int
    width: int
    height: int
    display: Literal["inline", "link"]
    display_basis: str
    licence: str | None = None
    licence_url: str | None = None

    def check(self, pid: str) -> None:
        if (not re.fullmatch(r"P[0-9]{6}", pid) or self.url != f"https://cdli.earth/dl/photo/{pid}_e.jpg"
                or self.page_url != f"https://cdli.earth/artifacts/{int(pid[1:])}"
                or not re.fullmatch(r"[a-f0-9]{64}", self.sha256) or min(self.bytes, self.width, self.height) <= 0):
            raise ValueError(f"{pid}: invalid envelope photo")
        if (fault := CR.display_fault(self.display, self.display_basis, self.licence, self.licence_url,
                                      cdli_bytes=self.source == "CDLI" and self.sha256 != "")) is not None:
            raise ValueError(f"{pid}: envelope photo: {fault}")


class Face(Strict):
    """A face's region in the photo's pixels: x, y the top left corner, w, h its size."""
    surface: str
    x: float
    y: float
    w: float
    h: float

    @model_validator(mode="after")
    def _tablet(self) -> Face:
        if is_envelope(self.surface):
            raise ValueError("envelope region on tablet photo")
        return self


EDGE_CANDIDATE = "Candidate region in edge selection"


class SurfaceRow(Strict):
    """A recorded or inferred surface role, not proof of a separate view. Lines count all nonempty draft
    lines before filtering. text: returned lines; partial: returned lines but a column was skipped; empty:
    attempted with no lines; skipped: a strip or column was not read; unavailable: no usable view recorded;
    catalogue: suggested by the catalogue only. None of these states establishes whether the object bears text."""
    surface: str
    state: Literal["text", "empty", "skipped", "unavailable", "catalogue", "partial"]
    lines: int

    @model_validator(mode="after")
    def _role(self) -> SurfaceRow:
        if self.surface == EDGE_CANDIDATE:
            if self.state != "skipped":
                raise ValueError("a candidate region can only record a skipped selection")
        elif not re.fullmatch(r"(?:envelope )?(?:obverse|reverse|top|bottom|left|right|seal [1-9][0-9]*)|envelope|other sides",
                              self.surface):
            raise ValueError("unknown surface role")
        if self.lines < 0 or (self.lines > 0) != (self.state in ("text", "partial")):
            raise ValueError("surface state disagrees with line count")
        return self


class SurfaceCoverage(Strict):
    """Evidence about the reader's input, even when the displayed photo is reference only. Unlisted roles
    are unknown. Edges describes the inventory of strips not taken: recorded (possibly empty), not_assessed
    (the reader did not check strips), unknown (no record). An inventory need not cover every view."""
    edges: Literal["recorded", "not_assessed", "unknown"]
    surfaces: list[SurfaceRow]


class AdvisoryEvidence(Strict):
    """What an advisory's status rests on. repeat: tokens, the reading's tokens on the surface ('x', an unidentified
    sign, included), and top_share, the share of the most frequent one. missing_text: boxes, the boxes the sign
    detector kept on the surface at score_threshold or above; signs, the identified signs the draft holds there ('x'
    not counted, so a surface read only as 'x' has none); min_boxes, the boxes that flag a surface with no sign. unchecked: why the status is unchecked (no_detector_report: no detector record for the surface;
    surface_not_covered: the check covers the obverse and reverse only). Fields a status does not use are null."""
    tokens: int | None = None
    top_share: float | None = None
    boxes: int | None = None
    signs: int | None = None
    min_boxes: int | None = None
    score_threshold: float | None = None
    unchecked: Literal["no_detector_report", "surface_not_covered"] | None = None


class SurfaceAdvisory(Strict):
    """A review cue for one surface: check it against the photo. It never changes the reading and never says a
    surface is blank. kind repeat: one sign makes up the whole reading of the surface (repetition can be genuine);
    missing_text: no signs read here, though the detector kept min_boxes or more boxes on the surface; check the photo
    (the boxes do not show that the surface bears writing). status flagged
    or clear: the check ran on its evidence; unchecked: it could not run, which is not a pass."""
    surface: str
    kind: Literal["repeat", "missing_text"]
    status: Literal["flagged", "clear", "unchecked"]
    evidence: AdvisoryEvidence

    @model_validator(mode="after")
    def _evidence(self) -> SurfaceAdvisory:
        e = self.evidence
        if (self.status == "unchecked") != (e.unchecked is not None):
            raise ValueError("an unchecked advisory names why, and only an unchecked one")
        if self.status == "unchecked":
            if any(v is not None for k, v in e.model_dump().items() if k != "unchecked"):
                raise ValueError("an unchecked advisory carries no measured evidence")
        elif self.kind == "repeat":
            if e.tokens is None or e.boxes is not None or e.signs is not None:
                raise ValueError("a checked repeat advisory gives its tokens only")
            if (self.status == "flagged") != (e.tokens >= 2 and e.top_share == 1.0):
                raise ValueError("repeat status disagrees with its evidence")
        else:
            boxes, signs, least = e.boxes, e.signs, e.min_boxes
            if boxes is None or signs is None or least is None or e.score_threshold is None or e.tokens is not None:
                raise ValueError("a checked missing-text advisory gives its boxes, signs, threshold and score")
            if (self.status == "flagged") != (boxes >= least and signs == 0):
                raise ValueError("missing-text status disagrees with its evidence")
        return self


# the withheld tablets whose read produced no line and that still carry advisories (TabletRow.advisories, I-712): a
# missing-text cue matters most where the draft is empty
ADVISED_WITHHELD = frozenset({"photo_small", "few_signs_detected", "no_lines"})


def surface_fault(withheld: str | None, n_lines: int, coverage: SurfaceCoverage | None,
                  advisories: list[SurfaceAdvisory] | None) -> str | None:
    """What is wrong with a tablet row's per-surface records (None: nothing): a surface coverage on a withheld tablet,
    with a surface twice or lines other than the tablet's; advisories on a tablet withheld for another reason than an
    empty read (ADVISED_WITHHELD), or two of one kind on one surface."""
    if coverage is not None:
        rows = coverage.surfaces
        if withheld is not None or len({r.surface for r in rows}) != len(rows) or sum(r.lines for r in rows) != n_lines:
            return "inconsistent surface coverage"
    if advisories is not None:
        if withheld is not None and withheld not in ADVISED_WITHHELD:
            return f"advisories on a tablet withheld as {withheld}"
        if len({(a.surface, a.kind) for a in advisories}) != len(advisories):
            return "two advisories of one kind on one surface"
    return None


# ---- editions.parquet ---------------------------------------------------------------------------------------------
class EditionRow(Strict):
    """A drafted tablet's draft edition, a file to open in ATF tools: atf, in C-ATF (ASCII), its readings from
    words.parquet, '?' after each sign lines.parquet marks doubtful, the surfaces in the edition's order with the
    lines numbered from 1 on each, and a header of '#' comment lines (model, word model, photo, doubt rule); lines,
    the numbered lines; doubtful, the signs marked '?'. A tablet whose words are withheld has no edition."""
    # Written by cuneiform.edition (IDEAS I-239) with a public header; it reads back as written (edition.round_trip).
    tid: int
    atf: str
    lines: int
    doubtful: int
