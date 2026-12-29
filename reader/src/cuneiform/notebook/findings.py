"""Findings as records (IDEAS I-304): one result per file, with front matter that the tools validate and join.

Layout of notebook/findings/:
  F-NNNN.md       one finding (one result): front matter, then the text. `nb.py finding new` picks the number and
                  writes the file; FINDINGS.md lists every finding with the numbers rendered from its records.
  NNN.md          a legacy section `## N. headline` (§N), written before 2026-11-30. They stay where they are and are
                  still cited as §N; a new result never goes into one (the guards below).
  _head.md        the notebook's preamble.
  _legacy.json    the size and the count of result blocks of each legacy section when the migration last ran
                  (scripts/docs/migrate_findings.py); a section that gained a result block, or grew by more than
                  LEGACY_GROWTH bytes, fails tests/repo/test_findings.py.
  records/        copies of job records that a finding's numbers come from (logs/ is not in git): the job library's
                  verdicts, `records/<job>.verdict.json` (`nb.py finding new --verdict logs/<job>.verdict.json`).

Front matter (one `key: value` per line; a value is JSON, or a bare word or date):
  id            F-NNNN, the file name; never reused
  title         the result in one line
  date          YYYY-MM-DD, when the result was written
  cards         ["I-NNN", ...] the cards it answers (each must exist)
  periods       subset of PERIODS
  sets          frozen set codes (benchmark/current_recipe.json "sets")
  models        model names (data/models/<name>)
  runs          committed runs (runs/<run>/about.json or summary.json)
  decision      what was decided, in words; null only on a migrated item (its text holds the decision)
  status        current | superseded
  superseded_by null, or the F-NNNN that replaces it (status superseded)
  sources       the records its numbers come from: runs/<run>/summary.json, notebook/findings/records/<job>.verdict.json,
                jobs/specs/<spec>.py, jobs/data/<file>, benchmark/... (each must exist in the repository), or code that
                no longer runs at a pinned commit, <commit>:jobs/specs/<spec>.py, <commit>:jobs/archive/<m>/<job>.sh
                (cuneiform.paths.pinned_code, I-493, I-525)
  replaces      (optional) "§86 item N": the legacy item this finding holds verbatim (the redirect map)

References and how they resolve (resolve() and problems()):
  F-NNNN                  notebook/findings/F-NNNN.md
  §N (§12b), §§30–31      the legacy section(s) notebook/findings/NNN.md
  §N item K, §N items K, L, K-M, K and L, K to L, K & L, 103–5 (= 103-105); item K-L, item K and L;
  "[§86](...086.md) item K" (a link); "FINDINGS 86 item K"
                          the finding whose `replaces` is "§N item K" (the §86 items: item K of §86 is the finding of
                          the same number, item 12 is F-0012), else item K still numbered in NNN.md ("K. **" at a line
                          start: a section not migrated)
A four-digit item number, or a range that runs backwards, is a problem. Inside a finding migrated from §86, a bare
"item K" means §86 item K (the finding of the same number), and check() resolves it."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from cuneiform import periods as PER
from cuneiform.paths import repo_files as AR
from cuneiform.paths.data_root import REPO
from cuneiform.paths.pinned_code import PINNED

ROOT = REPO
FDIR = Path("notebook") / "findings"
RECORDS = FDIR / "records"
LEGACY_PINS = FDIR / "_legacy.json"
REQUIRED = ["id", "title", "date", "cards", "periods", "sets", "models", "runs", "decision", "status",
            "superseded_by", "sources"]
OPTIONAL = ["replaces"]
LIST_FIELDS = ("cards", "periods", "sets", "models", "runs", "sources")
STATUSES = ("current", "superseded")
PERIODS = PER.PRESENT      # the periods with a reader (cuneiform.periods), in their order
# sections whose numbered items were moved into findings, with the line after which the items stood
MIGRATED_ITEMS = {86: "*Problems, with what we did or will do:*"}
MAX_FINDING_BYTES = 24 * 1024      # one result; §86's largest item is 18.8 KB
MAX_SECTION_BYTES = 40 * 1024      # a legacy section (the largest, §66, is 18.6 KB; 086.md as an index ~35 KB)
LEGACY_GROWTH = 2048               # bytes a legacy section may grow by (a dated correction) without a new block
SOURCE_PREFIXES = ("runs/", "notebook/findings/records/", "jobs/", "benchmark/")
ID_RE = re.compile(r"F-(\d{4})")
FILE_RE = re.compile(r"F-(\d{4})\.md")
SECTION_RE = re.compile(r"(\d{3})\.md")
HEADING = re.compile(r"^## (\d+)\.\s*(.*)$", re.M)
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*")
CARD_RE = re.compile(r"I-\d{3}")
REPLACES_RE = re.compile(r"§(\d+) item (\d+)")
# a result block of a legacy section: a numbered item, a bold-led paragraph, a sub-heading
BLOCK_RE = re.compile(r"^(?:\d+\. |\*\*[^*\n]+\*\*|#{2,4} )", re.M)
_NUM = r"\d{1,3}(?!\d)[a-z]?"
_SEP = r"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*|\s*[-–]\s*|\s+to\s+)"    # items 3, 4 and 7-9; items 5 to 8
_SEP1 = r"(?:\s*[-–]\s*|\s+and\s+|\s*&\s*)"                                # item 12-13, item 7 and 8 (no comma:
#                                                                            "item 7, 2026-11-28" is one item)
_LINK = r"(?:\]\([^)\s]*\))?"                                              # [§86](notebook/findings/086.md) item 80
_ITEMS = rf"(?:\s+(?:(?P<one>item)\s+(?P<k>{_NUM}(?:{_SEP1}{_NUM})*)|(?P<many>items)\s+(?P<list>{_NUM}(?:{_SEP}{_NUM})*)))?"
REF_RE = re.compile(r"(?<![\w-])(?P<fid>F-\d{4})(?!\d)"
                    r"|§§(?P<s1>\d+)\s*[-–]\s*(?P<s2>\d+)"                     # §§30–31
                    rf"|(?:§|\bFINDINGS\s+(?=\d+\s+items?\s))(?P<sec>\d+)(?P<sub>[a-z])?{_LINK}{_ITEMS}")
TOO_LONG_RE = re.compile(r"§\d+[a-z]?\s+items?\s+\d{4,}")                  # an item number no section has


class FindingsError(Exception):
    pass


# ---- front matter ----------------------------------------------------------------------------------------------------
def parse_value(raw: str) -> Any:            # a front-matter value: as json.loads reads it, or the bare word
    raw = raw.strip()
    if raw in ("", "null", "~"):
        return None
    if raw[0] in '"[{' or re.fullmatch(r"-?\d+", raw):
        return json.loads(raw)
    return raw


def fmt(v: object) -> str:
    """A front-matter value as written: bare words and dates bare; other text, lists and null as JSON."""
    if isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9-]+", v) and v not in ("null", "true", "false") \
            and not re.fullmatch(r"-?\d+", v):
        return v
    return json.dumps(v, ensure_ascii=False)


def split(text: str, name: str = "?") -> tuple[dict[str, Any], str]:
    """(front matter, body) of a finding file; the body is the text after the closing `---` and one blank line."""
    m = re.match(r"---\n(.*?)\n---\n\n?", text, flags=re.S)
    if not m:
        raise FindingsError(f"{name}: no front matter (--- ... ---) at the top")
    meta = {}
    for ln in m.group(1).split("\n"):
        k, sep, v = ln.partition(":")
        if not sep or not re.fullmatch(r"[a-z_]+", k):
            raise FindingsError(f"{name}: front-matter line is not `key: value`: {ln!r}")
        if k in meta:
            raise FindingsError(f"{name}: {k} given twice")
        try:
            meta[k] = parse_value(v)
        except json.JSONDecodeError as e:
            raise FindingsError(f"{name}: {k}: {e}") from None
    return meta, text[m.end():]


def render(meta: dict[str, Any], body: str) -> str:
    keys = REQUIRED + [k for k in OPTIONAL if meta.get(k) is not None]
    return "---\n" + "\n".join(f"{k}: {fmt(meta.get(k))}" for k in keys) + "\n---\n\n" + body.rstrip("\n") + "\n"


def lead(text: str, limit: int = 200) -> str:
    """The bold lead of a text (after a leading "N. "), clipped to LIMIT characters."""
    s = re.sub(r"^\d+\.\s+", "", text.lstrip())
    m = re.match(r"\*\*(.+?)\*\*", s, flags=re.S)
    s = " ".join((m.group(1) if m else s.split("\n", 1)[0]).split())
    return s if len(s) <= limit else s[:limit - 1].rstrip() + "…"


def num(x: float, places: int, sign: bool = False) -> str:
    """A number as the notebook writes it: no leading zero (.4837, +.012, −.003)."""
    s = f"{abs(x):.{places}f}"
    s = s[1:] if s.startswith("0.") else s
    return ("−" if x < 0 else "+" if sign else "") + s


# ---- references ------------------------------------------------------------------------------------------------------
@dataclass
class Ref:
    text: str
    fid: str | None = None
    section: int | None = None
    items: list[int] = field(default_factory=list)
    start: int = 0

    @property
    def sec(self) -> int:
        """The section of a reference that names no finding (refs gives each reference a finding or a section)."""
        if self.section is None:
            raise FindingsError(f"{self.text!r}: a reference with neither a finding nor a section")
        return self.section


def _expand(lst: str) -> list[int]:
    out: list[int] = []
    toks = re.findall(r"\d+|[-–]|to", lst)
    i = 0
    while i < len(toks):
        n = int(toks[i])
        if i + 2 < len(toks) and toks[i + 1] in ("-", "–", "to"):
            m = int(toks[i + 2])
            if m < n and len(toks[i + 2]) < len(toks[i]):          # 103–5 is 103 to 105
                m = int(toks[i][:len(toks[i]) - len(toks[i + 2])] + toks[i + 2])
            if m < n:
                raise FindingsError(f"item range {n}-{m} runs backwards")
            out += list(range(n, m + 1))
            i += 3
        else:
            out.append(n)
            i += 1
    return out


def refs(text: str) -> list[Ref]:
    """Every finding reference in TEXT: F-NNNN; §N (§12b); §§30–31; §N item K (K-L, K and L); §N items K, L, M-N
    (also "103–5", "K to L", "K & L"); the link form "[§86](...086.md) item K"; "FINDINGS 86 item K". A backwards
    range raises FindingsError."""
    out, text, end = [], text or "", 0
    # REF_RE tried only where a reference can start (each of its branches begins with an F or a §), past the last
    # match: REF_RE.finditer's matches, not a try at every character (a whole-repository scan: 5 s, so 0.4 s)
    for at in re.finditer(r"[F§]", text):
        if at.start() < end or not (m := REF_RE.match(text, at.start())):
            continue
        end = m.end()
        if m.group("fid"):
            out.append(Ref(m.group(0), fid=m.group("fid"), start=m.start()))
            continue
        if m.group("s1"):
            a, b = int(m.group("s1")), int(m.group("s2"))
            out += [Ref(m.group(0), section=n, start=m.start()) for n in range(a, max(a, b) + 1)]
            continue
        lst = m.group("k") if m.group("one") else m.group("list") if m.group("many") else None
        out.append(Ref(m.group(0), section=int(m.group("sec")), items=_expand(lst) if lst else [], start=m.start()))
    return out


BARE_RE = re.compile(rf"(?<![\w§])items?\s+(?P<list>{_NUM}(?:{_SEP}{_NUM})*)")


def bare_items(text: str) -> list[Ref]:
    """The bare "item K" / "items K, L" of TEXT that no "§N" precedes (inside a migrated §86 item they mean §86's)."""
    out = []
    for m in BARE_RE.finditer(text or ""):
        if re.search(r"§\d+[a-z]?(?:\]\([^)]*\))?\s*$", text[max(0, m.start() - 60):m.start()]):
            continue
        out.append(Ref(m.group(0), items=_expand(m.group("list")), start=m.start()))
    return out


def _is_date(s: str) -> bool:
    import datetime
    try:
        datetime.date.fromisoformat(s)
        return True
    except ValueError:
        return False


# ---- the notebook ----------------------------------------------------------------------------------------------------
class Notebook:
    """The findings folder of a checkout: legacy sections, findings and the redirect map, loaded once."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root or ROOT)
        self.dir = self.root / FDIR
        self._sections: dict[int, tuple[str, str]] | None = None
        self._findings: dict[str, dict[str, Any]] | None = None
        self._items: dict[int, set[int]] = {}
        self._redirects: dict[tuple[int, int], str] | None = None

    _CACHE: ClassVar[dict] = {}

    @classmethod
    def cached(cls, root: Path | str | None = None) -> Notebook:
        """One Notebook per checkout, re-read when a file of notebook/findings/ changes (its names, sizes and mtimes),
        for callers that resolve many references (recipe.citation_problems)."""
        root = Path(root or ROOT)
        d = root / FDIR
        sig = tuple(sorted((p.name, s.st_size, s.st_mtime_ns) for p in d.glob("*.md") for s in [p.stat()])) \
            if d.is_dir() else ()
        hit = cls._CACHE.get(str(root))
        if hit is None or hit[0] != sig:
            hit = (sig, cls(root))
            cls._CACHE[str(root)] = hit
        return hit[1]

    # legacy sections
    @property
    def sections(self) -> dict[int, tuple[str, str]]:
        """{N: (headline, text)} of every NNN.md (unchecked: check() reports bad headings and gaps)."""
        if self._sections is None:
            out: dict[int, tuple[str, str]] = {}
            for p in sorted(AR.committable(self.dir.glob("[0-9][0-9][0-9].md"))):
                text = p.read_text(encoding="utf-8")
                heads = HEADING.findall(text)
                out[int(p.stem)] = (heads[0][1].strip() if heads else "", text)
            self._sections = out
        return self._sections

    def section_items(self, n: int) -> set[int]:
        """The items still numbered in section N's file ("K. **" at a line start, as recipe.py always required)."""
        if n not in self._items:
            text = self.sections[n][1] if n in self.sections else ""
            self._items[n] = {int(k) for k in re.findall(r"^(\d+)\. \*\*", text, flags=re.M)}
        return self._items[n]

    # findings
    @property
    def findings(self) -> dict[str, dict[str, Any]]:
        """{F-NNNN: front matter + _body, _file, _bytes} of every F-NNNN.md, by id (parse errors raise)."""
        if self._findings is None:
            out: dict[str, dict[str, Any]] = {}
            for p in sorted(AR.committable(self.dir.glob("F-*.md"))):
                text = p.read_text(encoding="utf-8")
                meta, body = split(text, p.name)
                meta.update(_body=body, _file=p.name, _bytes=len(text.encode("utf-8")))
                out[p.stem] = meta
            self._findings = out
        return self._findings

    @property
    def redirects(self) -> dict[tuple[int, int], str]:
        """{(section, item): F-NNNN} from the findings' `replaces`."""
        if self._redirects is not None:
            return self._redirects
        out: dict[tuple[int, int], str] = {}
        for fid, f in self.findings.items():
            m = REPLACES_RE.fullmatch(str(f.get("replaces") or ""))
            if m:
                out[(int(m.group(1)), int(m.group(2)))] = fid
        self._redirects = out
        return out

    def next_id(self) -> str:
        nums = [int(f.removeprefix("F-")) for f in self.findings]     # F-NNNN (a name that is not stops)
        return f"F-{max(nums, default=0) + 1:04d}"

    # resolving
    def target(self, ref: Ref) -> list[str]:
        """The files REF points to (relative to notebook/findings/), one per item; raises FindingsError if one is
        missing."""
        if ref.fid:
            if ref.fid not in self.findings:
                raise FindingsError(f"{ref.text}: no notebook/findings/{ref.fid}.md")
            return [f"{ref.fid}.md"]
        n = ref.section
        if n not in self.sections:
            raise FindingsError(f"§{n}: no notebook/findings/{n:03d}.md")
        if not ref.items:
            return [f"{n:03d}.md"]
        out, red, left = [], self.redirects, None
        for k in ref.items:
            if (n, k) in red:
                out.append(f"{red[(n, k)]}.md")
                continue
            left = self.section_items(n) if left is None else left
            if k not in left:
                raise FindingsError(f"§{n} item {k}: not an item of notebook/findings/{n:03d}.md, and no finding "
                                    f"replaces it")
            out.append(f"{n:03d}.md")
        return out

    def resolve(self, ref: str) -> list[str]:
        """The files a reference written as text resolves to ("§86 item 12" -> ["F-0012.md"])."""
        rs = refs(ref)
        if not rs:
            raise FindingsError(f"{ref!r} is no finding reference (F-NNNN, §N, §N item K)")
        return [t for r in rs for t in self.target(r)]

    def problems(self, text: str) -> list[str]:
        """Each reference in TEXT that does not resolve, with why."""
        out = [f"{m.group(0)}: no section has a four-digit item" for m in TOO_LONG_RE.finditer(text or "")]
        try:
            rs = refs(text)
        except FindingsError as e:
            return out + [str(e)]
        for r in rs:
            try:
                self.target(r)
            except FindingsError as e:
                out.append(str(e))
        return out

    # checking
    def check(self, set_codes: set[str] | None = None) -> list[str]:
        """Every problem of the folder: legacy section headings and numbering, stray files, items left in a migrated
        section, each finding's front matter, links, size and references. Empty when sound."""
        errs = []
        for p in sorted(AR.committable(self.dir.iterdir())):
            if p.is_dir():
                if p.name != "records":
                    errs.append(f"unexpected folder notebook/findings/{p.name}/ (only records/)")
                continue
            if not (SECTION_RE.fullmatch(p.name) or FILE_RE.fullmatch(p.name)
                    or p.name in ("_head.md", LEGACY_PINS.name)):
                errs.append(f"unexpected file notebook/findings/{p.name} (findings are F-NNNN.md, legacy "
                            f"sections NNN.md)")
        for n, (_title, text) in self.sections.items():
            heads = HEADING.findall(text)
            if len(heads) != 1 or not text.startswith("## ") or int(heads[0][0]) != n:
                errs.append(f"{n:03d}.md: must start with its one `## {n}. headline` line (found "
                            f"{[h[0] for h in heads]})")
            if len(text.encode("utf-8")) > MAX_SECTION_BYTES:
                errs.append(f"{n:03d}.md: {len(text.encode('utf-8')):,} bytes, over {MAX_SECTION_BYTES:,}: a legacy "
                            f"section takes no new results (nb.py finding new)")
            if n in MIGRATED_ITEMS:
                tail = text.split(MIGRATED_ITEMS[n], 1)
                if len(tail) != 2:
                    errs.append(f"{n:03d}.md: marker line {MIGRATED_ITEMS[n]!r} not found")
                else:
                    left = re.findall(r"^(\d+)\. ", tail[1], flags=re.M)
                    if left:
                        errs.append(f"{n:03d}.md: item(s) {', '.join(left)} still numbered in §{n}, whose items are "
                                    f"findings now: run `uv run python scripts/docs/migrate_findings.py --apply` "
                                    f"(a new result is `nb.py finding new`)")
        if self.sections and sorted(self.sections) != list(range(len(self.sections))):
            errs.append(f"section numbers are not 0..{len(self.sections) - 1}: missing "
                        f"{sorted(set(range(max(self.sections) + 1)) - set(self.sections))}")
        errs += self.legacy_problems()
        try:
            fs = self.findings
        except FindingsError as e:
            return errs + [str(e)]
        seen_replaces: dict[str, str] = {}
        for fid, f in fs.items():
            errs += [f"{f['_file']}: {m}" for m in self.check_one(fid, f, set_codes)]
            r = f.get("replaces")
            if r:
                if r in seen_replaces:
                    errs.append(f"{f['_file']}: replaces {r}, as {seen_replaces[r]} does")
                seen_replaces[r] = fid
        for fid in fs:                                                  # supersession chains end
            seen, cur = [], fid
            while cur and cur in fs and fs[cur].get("superseded_by"):
                if cur in seen:
                    errs.append(f"{fid}.md: superseded_by forms a cycle: {' -> '.join(seen + [cur])}")
                    break
                seen.append(cur)
                cur = fs[cur]["superseded_by"]
        return errs

    def legacy_problems(self) -> list[str]:
        """Legacy sections against their pins (_legacy.json, written by migrate_findings.py): a section not pinned (a
        new legacy section), one that gained a result block (a numbered item, a bold-led paragraph, a sub-heading) or
        grew by more than LEGACY_GROWTH bytes. No pins file: nothing to compare (a checkout before the migration)."""
        p = self.dir / LEGACY_PINS.name
        if not p.is_file():
            return []
        pins = json.loads(p.read_text(encoding="utf-8"))
        errs = []
        how = ("new results are findings (`nb.py finding new`); if this text is legitimate (a merge that brings a "
               "branch's section), re-pin it with `migrate_findings.py --apply --repin NNN.md`")
        for n, (_t, text) in self.sections.items():
            name = f"{n:03d}.md"
            if name not in pins:
                errs.append(f"{name}: a legacy section that is not pinned in {LEGACY_PINS.name}: {how}")
                continue
            b, k = len(text.encode("utf-8")), legacy_blocks(text)
            if k > pins[name]["blocks"]:
                errs.append(f"{name}: {k - pins[name]['blocks']} result block(s) added since it was pinned: {how}")
            if b > pins[name]["bytes"] + LEGACY_GROWTH:
                errs.append(f"{name}: grew by {b - pins[name]['bytes']:,} bytes since it was pinned (more than "
                            f"{LEGACY_GROWTH:,}): {how}")
        return errs

    def source_problem(self, s: str) -> str | None:
        """What is wrong with one of a finding's sources, or None."""
        # code at a pinned commit (I-493) passes: tests/repo/test_docs.py checks that git holds it
        return (None if (pin := PINNED.fullmatch(s)) and pin["path"].startswith(SOURCE_PREFIXES)
                else f"sources: {s} is no file of the repository under {', '.join(SOURCE_PREFIXES)}"
                if not s.startswith(SOURCE_PREFIXES) or ".." in s or not AR.resolve(s, self.root).is_file()
                else None if not s.startswith("runs/") or re.fullmatch(r"runs/[^/]+/(about|summary)\.json", s)
                else f"sources: {s}: of a run, a finding's sources name its about.json or summary.json (what the "
                     f"pre-commit hook builds from); cite the run itself in runs:")

    def check_one(self, fid: str, f: dict[str, Any], set_codes: set[str] | None = None) -> list[str]:
        """The problems of one finding's front matter, links, size and references."""
        errs = []
        keys = [k for k in f if not k.startswith("_")]
        missing = [k for k in REQUIRED if k not in keys]
        extra = [k for k in keys if k not in REQUIRED and k not in OPTIONAL]
        if missing:
            errs.append(f"missing field(s) {missing}")
        if extra:
            errs.append(f"unknown field(s) {extra} (fields: {REQUIRED + OPTIONAL})")
        if f.get("id") != fid or not ID_RE.fullmatch(fid):
            errs.append(f"id {f.get('id')!r} is not the file name {fid}")
        if not isinstance(f.get("title"), str) or not f["title"].strip() or "\n" in f["title"]:
            errs.append("title: one line of text")
        if not isinstance(f.get("date"), str) or not DATE_RE.fullmatch(f["date"]) or not _is_date(f["date"]):
            errs.append(f"date {f.get('date')!r}: a date, YYYY-MM-DD")
        for k in LIST_FIELDS:
            v = f.get(k)
            if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
                errs.append(f"{k}: a list of names ([] for none)")
            elif len(set(v)) != len(v):
                errs.append(f"{k}: {v} has a name twice")
        if errs:
            return errs
        for c in f["cards"]:
            if not CARD_RE.fullmatch(c) or not AR.card_path(c, self.root).is_file():
                errs.append(f"cards: {c} is no card (notebook/ideas/{c}.md)")
        for p in f["periods"]:
            if p not in PERIODS:
                errs.append(f"periods: {p!r} is not one of {PERIODS}")
        for s in f["sets"]:
            if set_codes is not None and s not in set_codes:
                errs.append(f"sets: {s!r} is no frozen set of benchmark/current_recipe.json")
        for m in f["models"]:
            if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", m):
                errs.append(f"models: {m!r} is no model name")
        for r in f["runs"]:     # a `_*` run (a local diagnostic) only with an about.json: a run of record (I-444)
            d = AR.run_dir(r, self.root)
            if not NAME_RE.fullmatch(r.removeprefix("_")) or not ((d / "about.json").is_file() or (
                    not r.startswith("_") and (d / "summary.json").is_file())):
                errs.append(f"runs: {r} is no committed run (runs/{r}/about.json or summary.json)")
        errs += [e for s in f["sources"] if (e := self.source_problem(s))]
        if f["status"] not in STATUSES:
            errs.append(f"status {f['status']!r}: one of {STATUSES}")
        sb = f.get("superseded_by")
        if f["status"] == "superseded":
            if not (isinstance(sb, str) and ID_RE.fullmatch(sb) and sb in self.findings and sb != fid):
                errs.append(f"superseded_by {sb!r}: a superseded finding names the finding that replaces it")
        elif sb is not None:
            errs.append(f"superseded_by {sb!r} on a {f['status']} finding (status superseded with it)")
        dec = f.get("decision")
        if dec is None and not f.get("replaces"):
            errs.append("decision: say what was decided (null only on an item migrated from a legacy section)")
        elif dec is not None and (not isinstance(dec, str) or not dec.strip()):
            errs.append("decision: text, or null on a migrated item")
        r = f.get("replaces")
        if r is not None:
            m = REPLACES_RE.fullmatch(str(r))
            if not m or int(m.group(1)) not in MIGRATED_ITEMS:
                errs.append(f"replaces {r!r}: \"§N item K\" of a migrated section ({sorted(MIGRATED_ITEMS)})")
            elif fid != f"F-{int(m.group(2)):04d}":
                errs.append(f"replaces {r}: a migrated §86 item K is the finding of the same number, not {fid}")
        if not f["_body"].strip():
            errs.append("no text")
        if f["_bytes"] > MAX_FINDING_BYTES:
            errs.append(f"{f['_bytes']:,} bytes, over {MAX_FINDING_BYTES:,}: one result per finding (split it)")
        errs += [f"reference {m}" for m in self.problems(f["title"] + "\n" + f["_body"]
                                                          + "\n" + str(f.get("decision") or ""))]
        m = REPLACES_RE.fullmatch(str(f.get("replaces") or ""))
        if m:                               # inside a migrated item a bare "item K" is an item of the same section
            sec = int(m.group(1))
            try:
                bare = bare_items(f["_body"])
            except FindingsError as e:
                return errs + [f"reference: {e}"]
            for r in bare:
                for k in r.items:
                    if (sec, k) not in self.redirects and k not in self.section_items(sec):
                        errs.append(f"reference {r.text!r} (§{sec} item {k} in a migrated item): no such item")
        return errs

    # numbers from records
    def numbers(self, f: dict[str, Any]) -> list[str]:
        """One line per source with numbers: a run's P / R / F1 from its summary.json, a verdict's line and pairs."""
        out = []
        for s in f.get("sources") or []:
            p = AR.resolve(s, self.root)          # a run or a job wherever filed (IDEAS I-369)
            if s.startswith("runs/") and s.endswith("/summary.json"):
                run = s.split("/")[1]
                d = json.loads(p.read_text(encoding="utf-8")).get("sign") or {}
                if not all(k in d for k in ("precision", "recall", "f1")):
                    raise FindingsError(f"{s}: no sign precision / recall / f1")
                gp = json.loads(p.read_text(encoding="utf-8")).get("gold_parse")
                out.append(f"`{run}`: P / R / F1 {num(d['precision'], 3)} / {num(d['recall'], 3)} / {num(d['f1'], 4)}, "
                           f"{d.get('n_tablets', '?')} tablets" + (f", gold parse {gp}" if gp else ""))
            elif s.endswith(".verdict.json"):
                v = json.loads(p.read_text(encoding="utf-8"))
                out.append(f"verdict `{v.get('job')}`: {v.get('verdict')}"
                           + (f" (numbers alone: {v['provisional']})" if v.get("provisional") not in
                              (None, v.get("verdict")) else ""))
                for kind in ("question", "record"):
                    for code, pairs in (v.get(kind) or {}).items():
                        for q in pairs:
                            out.append(f"  {kind} {code}{'' if q.get('seed') is None else ' seed ' + str(q['seed'])}: "
                                       f"`{q['b']}` − `{q['a']}` {num(q['d'], 4, sign=True)} ±{num(q['half'], 4)} (σ {q['sigma']})")
        return out

    def citing(self, fid: str) -> dict[str, list[str]]:
        """What cites a finding: the cards whose `findings` list it, and the findings it supersedes."""
        cards = []
        for p in AR.card_files(self.root):
            m = re.search(r"^findings: (.*)$", p.read_text(encoding="utf-8"), flags=re.M)
            if m and fid in (parse_value(m.group(1)) or []):
                cards.append(p.stem)
        return {"cited_by": cards, "supersedes": [k for k, f in self.findings.items() if f.get("superseded_by") == fid]}


def set_codes(root: Path | str | None = None) -> set[str]:
    """The frozen set codes of benchmark/current_recipe.json's "sets" (repository only: no data needed)."""
    return {c for codes in sets_by_period(root).values() for c in codes}


def sets_by_period(root: Path | str | None = None) -> dict[str, list[str]]:
    from cuneiform.paths import repo_files as BF
    from cuneiform import ondisk_files as ODF
    return ODF.Recipe.read(BF.benchmark_path("current_recipe.json", root)).as_dict()["sets"]


def period_of_name(name: str, sets_by_period: dict[str, list[str]] | None = None) -> str | None:
    """The period of a set code (the recipe's "sets") or of a model / run name (its prefix: ur3-, ob-, ...)."""
    for p, codes in (sets_by_period or {}).items():
        if name in codes:
            return p
    toks = name.split("-")
    for t in toks[:2]:
        if t in PERIODS:
            return t
    return None


def legacy_blocks(text: str) -> int:
    return len(BLOCK_RE.findall(text))
