"""Apply a pinned CDLI photo caption inventory without shipping the private audit columns, and decide each
photograph's display (I-689): inline only where the verified caption of that exact image (matching SHA-256) carries
a licence label the release config lists (ReleaseConfig.inline_licences); every other photograph is a link to its
source page (LINK_BASIS). The caption's licence label and link ship either way."""
from __future__ import annotations

import csv
import hashlib
import io
import re
from typing import TYPE_CHECKING, NamedTuple

from cuneiform.errors import ConfigError

if TYPE_CHECKING:
    from pathlib import Path

    from .config import PhotoCredits
    from .files import TabletRow


# the licence labels CDLI captions print -> the licence's canonical page
LICENCE_URLS = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-PDM-1.0": "https://creativecommons.org/publicdomain/mark/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-NC-4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
    "CC-BY-NC-SA-4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
}
CDLI = "CDLI"   # TabletRow.photo_source of a CDLI photograph
LINK_BASIS = "No verified caption of this exact image carries a licence this release lists for inline display."


def inline_basis(label: str) -> str:
    return f"The source's verified caption of this exact image carries the licence label {label}."


def display_fault(display: str, basis: str, licence: str | None, licence_url: str | None, *, cdli_bytes: bool) -> str | None:
    """What is wrong with a photograph's display fields (TabletRow, EnvelopePhoto), None when they hold the rule: a
    licence names its canonical page; inline only for a CDLI photograph of known bytes (CDLI_BYTES) with a licence
    and its basis; a link with LINK_BASIS."""
    if (licence is None) != (licence_url is None) or (licence is not None and LICENCE_URLS.get(licence) != licence_url):
        return "a caption licence names its canonical page"
    if display == "inline" and (not cdli_bytes or licence is None or basis != inline_basis(licence)):
        return "an inline photograph is a CDLI photograph of known bytes whose caption carries a listed licence"
    if display == "link" and basis != LINK_BASIS:
        return "a linked photograph gives the link basis"
    return None


def apply(tablets: list[TabletRow], base: Path, spec: PhotoCredits, inline: frozenset[str] = frozenset(), *,
          envelope: bool = False) -> list[TabletRow]:
    """Keep existing provenance where the audit has no verified caption for that image. INLINE: the licence labels
    shown inline (ReleaseConfig.inline_licences)."""
    return credit(tablets, captions(base, spec, envelope=envelope), inline, envelope=envelope)


def credit(tablets: list[TabletRow], rows: dict[str, dict[str, str]], inline: frozenset[str] = frozenset(), *,
           envelope: bool = False) -> list[TabletRow]:
    """apply with the verified caption ROWS already read (captions)."""
    if envelope:
        return [_envelope(t, rows, inline) for t in tablets]
    return [_credited(t, rows.get(t.photo_url or ""), inline) for t in tablets]


class Coverage(NamedTuple):
    """What the CDLI photographs of a built release (tablet and envelope views) are credited with (coverage):
    captioned, the caption CDLI prints for that exact image (a pinned caption inventory's verified row); source_only,
    the source name only ('Photo via CDLI': no caption, and no holder recorded at download, or an inferred record's,
    which provenance.credit_line never prints); recorded, a holder from the record written when the photograph was
    downloaded; uncredited, nothing (an envelope photograph without a verified caption)."""
    captioned: int
    source_only: int
    recorded: int
    uncredited: int


SOURCE_ONLY = frozenset({f"Photo via {CDLI}", f"Line art via {CDLI}"})   # provenance.credit_line of a CDLI record
#                                                                         without a holder (or an inferred one)


def coverage(tablets: list[TabletRow], photo: dict[str, dict[str, str]],
             envelope: dict[str, dict[str, str]]) -> Coverage:
    """Coverage of TABLETS as credited from PHOTO and ENVELOPE (captions of each kind; {} when the config pins
    none)."""
    n = {"captioned": 0, "source_only": 0, "recorded": 0, "uncredited": 0}

    def count(*, captioned: bool, text: str | None) -> None:
        n["captioned" if captioned else "uncredited" if text is None else
          "source_only" if text in SOURCE_ONLY else "recorded"] += 1
    for t in tablets:
        if t.photo_source == CDLI and t.photo_url is not None:
            count(captioned=t.photo_url in photo, text=t.photo_credit)
        if t.envelope_photo is not None:
            count(captioned=t.envelope_photo.url in envelope, text=t.envelope_photo.credit)
    return Coverage(**n)


def captions(base: Path, spec: PhotoCredits, *, envelope: bool = False) -> dict[str, dict[str, str]]:
    """The verified captions of SPEC's inventory (under BASE, checked against its pinned SHA-256) by image URL: the
    tablet photographs' (main and detail views), or with ENVELOPE the envelope photographs'."""
    path = base / spec.path
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec.sha256:
        raise ConfigError(subject=str(path), reason="photo credit inventory SHA-256 mismatch")
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    fields = {"credit_status", "image_url", "page_url", "caption", "caption_heading", "kind", "sha256", "licence_label"}
    if fields.difference(rows.fieldnames or ()):
        raise ConfigError(subject=str(path), reason="missing photo credit inventory columns")
    kinds = {"_e": ("envelope", "Photo (envelope)")} if envelope else {"": ("main", "Photo"), "_d": ("detail", "Photo (detail)")}
    captions: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["credit_status"] == "unverified":
            continue
        url = row["image_url"]
        match = re.fullmatch(r"https://cdli\.earth/dl/photo/P(\d{6})(_[de])?\.jpg", url or "")
        if (row["credit_status"] != "verified" or not match or url in captions
                or kinds.get(match[2] or "") != (row["kind"], row["caption_heading"])
                or row["page_url"] != f"https://cdli.earth/artifacts/{int(match[1])}"
                or not (row["caption"] or "").strip() or (row["licence_label"] or None) not in {None, *LICENCE_URLS}):
            raise ConfigError(subject=str(path), reason=f"invalid or duplicate photo credit on line {rows.line_num}")
        captions[url] = row
    return captions


def _display(row: dict[str, str], sha256: str | None, inline: frozenset[str]) -> dict[str, str | None]:
    """The display fields a verified caption ROW gives the image of SHA256: its licence label and link, and inline
    only for a listed label on the image's recorded bytes."""
    label = row["licence_label"] or None
    shown = label is not None and label in inline and bool(row["sha256"]) and row["sha256"] == sha256
    return {"display": "inline" if shown else "link", "display_basis": inline_basis(str(label)) if shown else LINK_BASIS,
            "licence": label, "licence_url": LICENCE_URLS[label] if label is not None else None}


def _credited(tablet: TabletRow, row: dict[str, str] | None, inline: frozenset[str]) -> TabletRow:
    if row is None or tablet.photo_source != "CDLI":
        return tablet
    if row["sha256"] and row["sha256"] != tablet.photo_sha256:
        raise ConfigError(subject=tablet.id, reason="photo credit refers to different image bytes")
    d = _display(row, tablet.photo_sha256, inline)
    return tablet.model_copy(update={"photo_credit": row["caption"], "photo_page_url": row["page_url"],
                                     "photo_display": d["display"], "photo_display_basis": d["display_basis"],
                                     "photo_licence": d["licence"], "photo_licence_url": d["licence_url"]})


def _envelope(tablet: TabletRow, captions: dict[str, dict[str, str]], inline: frozenset[str]) -> TabletRow:
    photo = tablet.envelope_photo
    if photo is None or photo.url not in captions:
        return tablet
    row = captions[photo.url]
    if row["sha256"] and row["sha256"] != photo.sha256:
        raise ConfigError(subject=tablet.id, reason="envelope credit refers to different image bytes")
    return tablet.model_copy(update={"envelope_photo": photo.model_copy(
        update={"credit": row["caption"], **_display(row, photo.sha256, inline)})})
