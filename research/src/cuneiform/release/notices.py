"""Sources, credits and terms notices for the Explorer release and the portable reader bundles (IDEAS I-687, F-0704).

One record per source group (notice_terms.TERMS) says what a bundle holds or links from that source, the credit,
the source's own words quoted exactly, the licence only where the source itself states one, the changes made, and
the questions still open. The quoted words are the source's. Our own sentences never grant or claim a permission
(check_own_words), open questions are rendered as open and never as terms, and nothing public names this repository
or a private path (check_public). Each record's evidence (saved copies, their SHA-256 and retrieval dates, the
decisions still open) is private: notice_terms.EVIDENCE, written to the release's provenance file only.

Scopes: release (the Explorer release files), models (the model archive's files read by either engine: sign LMs,
backoff word models, the sign list), onnx (its ONNX exports), torch (the files only PyTorch reads: the reader's
face.pt, the detector checkpoint, word taggers) and source (the portable source ZIP). Bundles, each NOTICE.md holding
only what that bundle contains: the Explorer release folder (release; NOTICE.md is one of its hashed files), the model
archive (models with onnx, or with torch for a release without ONNX files), the PyTorch pack (torch), and the source
ZIP (source, with THIRD_PARTY.md: python_packages(), read at build time from the locked portable group and the
installed packages' own metadata, then torch_packages(): PyTorch, which no archive includes, as uv.lock pins it
in each of its groups). The website's own dependencies (fonts, styles, scripts) are noticed by the
Explorer's build, not here.

Beside each NOTICE.md its machine-readable equivalent (NOTICES.json beside NOTICE.md, NOTICES-torch.json beside
NOTICE-torch.md: json_name) is written from the same Notices object (notice_json), so the two never come from
different lists. It holds the format, the scopes, every public field of the notices and the SHA-256 of each licence
text NOTICE.md includes in full; nothing private (check_public covers it as it covers NOTICE.md).

This project's own material (OwnTerms, notice_terms.own_records; the owner's decisions of 2026-12-18 and 2026-12-19):
the licence chosen, with its condition where it has one (the trained weights': the rights the project controls and the
unresolved upstream conditions), by SPDX identifier and canonical URL. A licence
text is included in full only from a saved copy (LICENCES), once per bundle however many entries share it; without
one the record says so (text_unset). A field the owner has not approved is null with the reason, never filled in.
The public contact (CONTACT) is the owner's choice of 2026-12-18: the GitHub handle, no email."""
from __future__ import annotations

import hashlib
import importlib.metadata as MD
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field, model_validator

from cuneiform.errors import CheckFailedError, GuardError, MissingInputError
from cuneiform.paths.data_root import REPO
from .rows import Strict

if TYPE_CHECKING:
    from collections.abc import Iterable

Scope = Literal["release", "models", "onnx", "torch", "source"]
RELEASE: tuple[Scope, ...] = ("release",)
SOURCE: tuple[Scope, ...] = ("source",)
PACK: tuple[Scope, ...] = ("torch",)


def archive_scopes(*, onnx: bool) -> tuple[Scope, ...]:
    """The model archive's scopes: its ONNX files with them, else the PyTorch files it then holds itself."""
    return ("models", "onnx") if onnx else ("models", "torch")
NOTICE = "NOTICE.md"
NOTICES_JSON = "NOTICES.json"
JSON_FORMAT = "cuneiform-notices-1"
THIRD_PARTY = "THIRD_PARTY.md"


def json_name(notice: str) -> str:
    """The machine-readable notices' file name beside the notice NOTICE: NOTICE.md -> NOTICES.json,
    NOTICE-torch.md -> NOTICES-torch.json."""
    if not (notice.startswith("NOTICE") and notice.endswith(".md")):
        raise CheckFailedError(reason=f"{notice}: not a notice file name (NOTICE*.md)", check="invariant")
    return "NOTICES" + notice.removeprefix("NOTICE").removesuffix(".md") + ".json"
LICENCES = REPO / "docs" / "reference" / "licences"   # the licence texts as saved from their sources (LICENCE_TEXTS)

STATEMENT = ("This notice lists what this release holds or links from each source, the credit given, and each "
             "source's own words on reuse, quoted exactly as read on the dates shown; each source's own page "
             "gives its current terms. Open items are listed as open. This notice does not state how any "
             "source's terms apply. The terms chosen for this project's own material are listed under their "
             "own heading.")

# our own words never grant or claim a permission (quotes are the sources' words and are exempt)
PERMISSION = re.compile(r"\byou may\b|\bmay (?:be )?(?:freely )?(?:use|used|reuse|reused|copy|copied|share|shared|"
                        r"redistribut\w*|modif\w*)\b|\bpermitted\b|\bpermission is\b|\bfree to\b|\bis allowed\b|"
                        r"\bare allowed\b|\bwe grant\b|\blicensed to\b|\bcleared\b|\bauthori[sz]ed\b", re.IGNORECASE)
# public text never names this repository, its people-facing ids or a private path
PRIVATE = re.compile(r"cuneiform[_-]pipeline|cuneiform-explorer|\blogs/|terms_raw|\bclaude\b|\bopenai\b|"
                     r"(?<![\w/])[A-Za-z]:[/\\]|\bI-\d{3}\b|\bF-\d{4}\b|\bD\d{1,2}\b|\bQ\d{1,2}\b|provenance\.json|"
                     r"\bdata/(?:ref|ext|derived)\b|\bbenchmark/records\b|\.claude\b|mp-face|FINDINGS|IDEAS",
                     re.IGNORECASE)


class Quote(Strict):
    """A source's own words, exactly as published: the page they are on, the date they were read, and, where they were
    read from another copy of that page (a site's public source code, a file's metadata), which."""
    text: str
    url: str
    retrieved: str
    via: str | None


class StatedLicence(Strict):
    """A licence the source itself names: its name and link as the source gives them, and what the source says it
    covers ("of"). Never a conclusion of ours about this release."""
    name: str
    url: str
    of: str


class Shipped(Strict):
    """What one scope of the bundle holds or links from the source, in plain words, and the questions about it that
    are still open; display: the project's policy for showing the photographs it links, where it has one."""
    scope: Scope
    what: str
    open: list[str]
    display: str | None = None


class Terms(Strict):
    """One source group: its name and link, the credit given (in the form the source asks for, where it asks), the
    licence it states, if it states one, its own words quoted, what each scope holds or links from it, the changes made,
    the questions open for every scope, and the licence text included in full (a file of the notice), if any."""
    key: str
    source: str
    url: str | None
    credit: str | None
    licence: StatedLicence | None
    quotes: list[Quote]
    ships: list[Shipped]
    changes: str | None
    open: list[str]
    licence_text: str | None

    @model_validator(mode="after")
    def _own_words(self) -> Terms:
        check_own_words(self)
        return self


class OwnTerms(Strict):
    """This project's own material in some scopes and the terms the owner chose for it: the licence by its SPDX
    identifier, name and canonical URL; status "chosen", or "target" (not settled) with the condition it is subject to
    (a chosen licence may carry a condition too, such as "where applicable"); not_covered: what in those scopes the
    licence does not cover. holder: the rights holder named with it, None while none is approved, with holder_unset
    giving the reason. licence_text: a file of LICENCES included in full, None when no saved copy is held, with
    text_unset giving the reason."""
    key: str
    what: str
    scopes: list[Scope]
    spdx: str
    name: str
    url: str
    status: Literal["chosen", "target"]
    condition: str | None
    not_covered: str | None
    holder: str | None
    holder_unset: str | None
    licence_text: str | None
    text_unset: str | None

    def words(self) -> list[str]:
        """The record's sentences that are ours (the licence's name and URL are its publisher's)."""
        return [self.what, self.condition or "", self.not_covered or "", self.holder or "", self.holder_unset or "",
                self.text_unset or ""]

    @model_validator(mode="after")
    def _complete(self) -> OwnTerms:
        if self.status == "target" and (self.condition is None or not self.condition.strip()):
            raise ValueError(f"own terms {self.key}: a target licence states the condition it is subject to")
        if (self.holder is None) == (self.holder_unset is None):
            raise ValueError(f"own terms {self.key}: either a holder or the reason none is given")
        if (self.licence_text is None) == (self.text_unset is None):
            raise ValueError(f"own terms {self.key}: either a saved licence text or the reason none is included")
        if not self.scopes:
            raise ValueError(f"own terms {self.key}: no scope")
        for s in self.words():
            if (m := PERMISSION.search(s)) is not None:
                raise ValueError(f"own terms {self.key}: our own words read as a permission ({m.group(0)!r}); the "
                                 f"licence named states the terms\n  {s}")
        check_public(" ".join([*self.words(), self.name, self.url]), self.key)
        return self


class OpenItem(Strict):
    """A question open for the whole bundle (not one source's), with the scopes it concerns."""
    text: str
    scopes: list[Scope]


class Notices(Strict):
    """One bundle's notices: the statement that heads NOTICE.md, its file name, every source group's record (only the
    entries of the bundle's scopes), the project's own material in those scopes, the questions open for the bundle as
    a whole, and its contact: None while none is approved, with contact_unset giving the reason."""
    statement: str
    file: str
    terms: list[Terms]
    own: list[OwnTerms]
    open: list[str]
    contact: str | None
    contact_unset: str | None

    @model_validator(mode="after")
    def _contact(self) -> Notices:
        if (self.contact is None) == (self.contact_unset is None):
            raise ValueError("notices: either a contact or the reason none is given")
        return self


class Evidence(Strict):
    """Private: one saved copy behind a public statement (supports: "quote N", "credit", "licence", "ships",
    "changes", "licence text"), its path (relative to the research checkout unless absolute), SHA-256 and the date
    it was retrieved or read."""
    supports: str
    saved: str
    sha256: str | None
    retrieved: str


class TermsProvenance(Strict):
    """Private: a record's evidence, the decisions still open for it (the I-687 decision file's numbers) and what the
    Explorer must add to render or keep it."""
    evidence: list[Evidence]
    decisions: list[str]
    explorer: list[str]


class NoticesProvenance(Strict):
    """Private: the provenance file's `notices`: per record, and the bundle-wide open items' decisions; per
    own-material record its evidence (own; absent from provenance files written before it)."""
    terms: dict[str, TermsProvenance]
    open: dict[str, list[str]]
    own: dict[str, list[Evidence]] = Field(default_factory=dict)


def own_words(t: Terms) -> list[str]:
    """T's sentences that are ours, not quoted from a source."""
    out: list[str] = [t.source, t.credit or "", t.changes or "", *t.open]
    for s in t.ships:
        out += [s.what, s.display or "", *s.open]
    if t.licence is not None:
        out.append(t.licence.of)
    return out


def check_own_words(t: Terms) -> None:
    """Stop when a sentence of ours in T reads as a permission, or a public string names something private."""
    for s in own_words(t):
        if (m := PERMISSION.search(s)) is not None:
            raise ValueError(f"notice {t.key}: our own words read as a permission ({m.group(0)!r}); quote the "
                             f"source instead\n  {s}")
    for q in t.quotes:
        check_public(q.text + " " + q.url + " " + (q.via or ""), t.key)
    check_public(" ".join(own_words(t)), t.key)


def check_public(text: str, where: str) -> None:
    """Stop when TEXT names this repository, a private path or a research id (PRIVATE). edition_public.LEAKS is for edition
    headers: a notice quotes file names such as the detector's detr-173-classes-10-2025.tar.gz."""
    bad = PRIVATE.search(text)
    if bad is not None:
        raise GuardError(subject=f"notice {where}", reason=f"public text names {bad.group(0)!r}, not for a public "
                                                           "release", guard="public-release")


def licence_text(name: str, sha256: str) -> str:
    """The licence text NAME as saved from its source, checked against its pinned SHA-256 (line endings normalized)."""
    path = LICENCES / name
    if not path.is_file():
        raise MissingInputError(reason="licence text missing", path=str(path))
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise CheckFailedError(reason=f"{path}: SHA-256 differs from the saved copy's", check="agreement")
    return raw.decode("utf-8")


def in_scope(terms: Iterable[Terms], scopes: tuple[Scope, ...]) -> list[Terms]:
    """The records with something in SCOPES, each keeping only those scopes' entries."""
    out = []
    for t in terms:
        ships = [s for s in t.ships if s.scope in scopes]
        if ships:
            out.append(t.model_copy(update={"ships": ships}))
    return out


CONTACT = "The project's author on GitHub: matt-hendrick, https://github.com/matt-hendrick"   # owner, 2026-12-18


def notices(terms: Iterable[Terms], items: Iterable[OpenItem], scopes: tuple[Scope, ...],
            own: Iterable[OwnTerms] = (), file: str = NOTICE) -> Notices:
    """The notices of a bundle holding SCOPES, written as FILE; each own-material record keeps only its scopes among
    SCOPES. Its contact is CONTACT."""
    mine = [o.model_copy(update={"scopes": [s for s in o.scopes if s in scopes]}) for o in own
            if set(o.scopes) & set(scopes)]
    return Notices(statement=STATEMENT, file=file, terms=in_scope(terms, scopes), own=mine,
                   open=[i.text for i in items if set(i.scopes) & set(scopes)], contact=CONTACT,
                   contact_unset=None)


OWN_HEADING = "## This project's own material"
SCOPE_HEADING = {"release": "In the release files", "models": "In the model files",
                 "onnx": "In the ONNX files", "torch": "In the PyTorch files", "source": "In the reader's source code"}
OPEN_HEADING = "Open items (not settled):"


def _record(t: Terms) -> list[str]:
    """One source's section of NOTICE.md: credit, stated licence, what each scope holds, changes, quotes (each run of
    quotes from one page followed by that page once) and open items, under their own heading."""
    out = [f"## {t.source}", ""] + ([t.url, ""] if t.url is not None else []) + ([f"Credit: {t.credit}", ""] if t.credit is not None else [])
    if t.licence is not None:
        out += [f"Licence as the source states it: {t.licence.name} ({t.licence.url}), for {t.licence.of}.", ""]
    for s in t.ships:
        out += [f"{SCOPE_HEADING[s.scope]}: {s.what}", ""]
        out += [f"Display: {s.display}", ""] if s.display is not None else []
    out += [f"Changes made: {t.changes}", ""] if t.changes is not None else []
    out += ["The source's own words:", ""] if t.quotes else []
    for q, nxt in zip(t.quotes, [*t.quotes[1:], None][:len(t.quotes)], strict=True):
        out += [f"> {q.text}", ""]
        if nxt is None or (nxt.url, nxt.via, nxt.retrieved) != (q.url, q.via, q.retrieved):
            out += [f"({q.url}{f', read from {q.via}' if q.via is not None else ''}; read {q.retrieved})", ""]
    questions = t.open + [o for s in t.ships for o in s.open]
    out += [OPEN_HEADING, "", *(f"- {o}" for o in questions), ""] if questions else []
    return out + ([f"The licence text is included in full below ({t.licence_text}).", ""] if t.licence_text is not None else [])


def _own(o: OwnTerms) -> list[str]:
    """One own-material record of NOTICE.md: what it covers, the licence (SPDX identifier and URL), chosen or target,
    its condition, what it does not cover, the holder or why none is stated, and the licence text or why none is
    included."""
    status = "Licence chosen" if o.status == "chosen" else "Target licence, not settled"
    out = [f"### {o.what}", "", f"{status}: {o.name} (SPDX {o.spdx}, {o.url}).", ""]
    out += [f"Condition: {o.condition}", ""] if o.condition is not None else []
    out += [f"Not covered: {o.not_covered}", ""] if o.not_covered is not None else []
    out += [f"Rights holder: {o.holder if o.holder is not None else o.holder_unset}", ""]
    out += [f"The licence text is included in full below ({o.licence_text})." if o.licence_text is not None
            else f"Licence text: {o.text_unset}", ""]
    return out


def included_texts(n: Notices) -> list[tuple[str, str]]:
    """(file, whose) of every licence text N's NOTICE.md includes in full, each once (the first entry naming it): the
    sources' records, then its own."""
    named = [(t.licence_text, t.source) for t in n.terms if t.licence_text is not None] + [
        (o.licence_text, o.what) for o in n.own if o.licence_text is not None]
    return [(name, whose) for i, (name, whose) in enumerate(named) if name not in {k for k, _ in named[:i]}]


def render(n: Notices, texts: dict[str, str]) -> str:
    """NOTICE.md for N: each source's section (_record), the project's own material (_own), the bundle's open items,
    its contact field, then the licence texts in full (TEXTS: file name -> text, one for each included_texts). Open
    items are never among the quotes."""
    out = ["# Sources, credits and terms", "", n.statement, ""]
    for t in n.terms:
        out += _record(t)
    if n.own:
        out += [OWN_HEADING, ""]
        for o in n.own:
            out += _own(o)
    if n.open:
        out += ["## Open items for this release as a whole", "", *(f"- {o}" for o in n.open), ""]
    out += ["## Contact", "", n.contact if n.contact is not None else str(n.contact_unset), ""]
    for name, whose in included_texts(n):
        out += [f"## Licence text: {name} ({whose})", "", "```text", texts[name].rstrip("\n"), "```", ""]
    text = "\n".join(out)
    check_public(text, n.file)
    return text


def notice_json(n: Notices, scopes: tuple[Scope, ...], texts: dict[str, str]) -> str:
    """The machine-readable equivalent of N's NOTICE.md (json_name): the format, the bundle's SCOPES, every field of N
    (its `file` names the NOTICE.md beside it), and the SHA-256 (UTF-8, LF line endings) of each licence text
    NOTICE.md includes in full (TEXTS, as render takes them). Unset fields stay null beside their reasons. Nothing
    private (check_public)."""
    if set(texts) != {name for name, _ in included_texts(n)}:
        raise CheckFailedError(reason="the licence texts differ from those the notices include", check="agreement")
    doc = {"format": JSON_FORMAT, "scopes": list(scopes), **n.model_dump(mode="json"),
           "licence_texts": {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in sorted(texts.items())}}
    text = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    check_public(text, json_name(n.file))
    return text


# ---- Python packages (the source ZIP's THIRD_PARTY.md) ----------------------------------------------------------------
class Package(Strict):
    """A locked package of the portable install: name, pinned version, the platforms uv installs it on (the lock's
    marker, None for all) and the licence its own installed metadata declares (None: it declares none); installed: the
    build whose metadata was read when it is not the pin itself (the same release, another local label, as PyTorch's
    +cu128 for a +cpu pin), None when it is the pin or nothing was read; groups: the uv.lock dependency groups
    that pin it (PyTorch's rows only)."""
    name: str
    version: str
    marker: str | None
    licence: str | None
    read: bool
    installed: str | None = None
    groups: str | None = None


EXPORT = ("uv", "export", "--locked", "--no-default-groups", "--no-hashes", "--no-emit-project", "--no-header",
          "--no-annotate")
PORTABLE_GROUP = "portable"      # the slim install the guide's `uv sync` takes
TORCH_GROUPS = ("reader", "research")   # the dependency groups uv.lock pins PyTorch in


def locked(pyproject: bytes, lock: bytes, group: str = PORTABLE_GROUP) -> list[tuple[str, str, str | None]]:
    """(name, version, marker) of every package dependency GROUP takes from these committed bytes, by uv export."""
    with tempfile.TemporaryDirectory(prefix="portable-lock-") as d:
        Path(d, "pyproject.toml").write_bytes(pyproject)
        Path(d, "uv.lock").write_bytes(lock)
        res = subprocess.run([*EXPORT, "--group", group, "--project", d], capture_output=True, text=True,
                             check=False, stdin=subprocess.DEVNULL)
    if res.returncode != 0:
        raise MissingInputError(reason=f"uv export of the {group} group failed: {res.stderr.strip()}")
    out = []
    for line in res.stdout.splitlines():
        if not line.strip() or line.startswith(("#", "-")):
            continue
        spec, _, marker = line.partition(";")
        name, sep, version = spec.strip().partition("==")
        if not sep:
            raise CheckFailedError(reason=f"uv export line without a pinned version: {line!r}", check="invariant")
        out.append((name, version, marker.strip() or None))
    return out


def declared_licence(meta: MD.PackageMetadata) -> str | None:
    """The licence a package's metadata declares: License-Expression, else a one-line License field, else its licence
    classifiers."""
    expr = meta.get("License-Expression")
    if expr is not None and str(expr).strip():
        return str(expr)
    field = str(meta.get("License") or "").strip()
    if field and "\n" not in field and len(field) <= 80:
        return field
    classifiers = [str(c).split("::")[-1].strip() for c in meta.get_all("Classifier") or []
                   if str(c).startswith("License ::")]
    return "; ".join(classifiers) if classifiers else None


def python_packages(pins: list[tuple[str, str, str | None]]) -> list[Package]:
    """Each pinned package with its declared licence from the installed metadata. An installed version other than the
    pin stops; a package not installed here is listed as not read only when its marker limits it to other platforms."""
    from packaging.markers import Marker
    out = []
    for name, version, marker in pins:
        try:
            meta = MD.metadata(name)
        except MD.PackageNotFoundError:
            if marker is None or Marker(marker).evaluate():
                raise MissingInputError(reason=f"{name} {version} is locked for this platform but not installed: "
                                               "uv sync --group portable first", path=name) from None
            out.append(Package(name=name, version=version, marker=marker, licence=None, read=False))
            continue
        if meta["Version"] != version:
            raise CheckFailedError(reason=f"{name}: installed {meta['Version']}, locked {version}", check="agreement")
        out.append(Package(name=name, version=version, marker=marker, licence=declared_licence(meta), read=True))
    return out


def torch_packages(pins: dict[str, list[tuple[str, str, str | None]]]) -> list[Package]:
    """PyTorch as uv.lock pins it in each dependency group of PINS (group -> its pins; TORCH_GROUPS), one row per pin
    with the groups that pin it, its declared licence read where the installed package is that release: the pin
    itself, or the same public version under another local label (installed names it). Not installed, or another
    release: not read, and said so. No pin stops the build: an environment holds one PyTorch build, the lock several."""
    from packaging.version import Version
    groups: dict[tuple[str, str | None], list[str]] = {}
    for group, ps in pins.items():
        for name, version, marker in ps:
            if name == "torch":
                groups.setdefault((version, marker), []).append(group)
    try:
        meta: MD.PackageMetadata | None = MD.metadata("torch")
    except MD.PackageNotFoundError:
        meta = None
    got = None if meta is None else str(meta["Version"])
    out = []
    for (version, marker), gs in groups.items():
        if meta is None or got is None or Version(got).public != Version(version).public:
            out.append(Package(name="torch", version=version, marker=marker, groups=", ".join(gs), licence=None,
                               read=False, installed=got))
            continue
        out.append(Package(name="torch", version=version, marker=marker, groups=", ".join(gs),
                           licence=declared_licence(meta), read=True, installed=None if got == version else got))
    return out


def _licence(p: Package) -> str:
    if p.read:
        return (p.licence or "none declared") + (f" (read from the installed {p.installed})"
                                                 if p.installed is not None else "")
    if p.installed is not None:
        return f"not read: {p.installed} was installed where this archive was built"
    return "not read: not installed where this archive was built"


def third_party(packages: list[Package], torch: list[Package]) -> str:
    """THIRD_PARTY.md: the packages `uv sync` installs, with what each one's metadata declares; then PyTorch (TORCH,
    torch_packages), which that install leaves out and no archive includes, as uv.lock pins it in each group."""
    rows = [f"| {p.name} | {p.version} | {_licence(p)} | {p.marker or 'all'} |" for p in packages]
    trows = [f"| {p.name} | {p.version} | {_licence(p)} | {p.marker or 'all'} | {p.groups} |" for p in torch]
    text = "\n".join([
        "# Python packages", "",
        ("`uv sync` installs these packages, pinned in uv.lock, from PyPI on your computer. They are not included in "
        "this archive. The licence column is what each package's own metadata declares, read from the installed "
        "package when this archive was built; each package's own files give its terms."), "",
        "| Package | Version | Licence declared in its metadata | Platforms (uv.lock marker) |", "|---|---|---|---|",
        *rows, "",
        "## PyTorch", "",
        ("The PyTorch pack's files are read with PyTorch (`--engine torch`). The `uv sync` above does not install it, "
         "and no archive of this release includes it. uv.lock pins these PyTorch builds in the dependency groups "
         "named; each brings packages of its own, also pinned in uv.lock. The licence column is read as above."), "",
        "| Package | Version | Licence declared in its metadata | Platforms (uv.lock marker) | uv.lock groups |",
        "|---|---|---|---|---|", *trows, ""])
    check_public(text, THIRD_PARTY)
    return text
