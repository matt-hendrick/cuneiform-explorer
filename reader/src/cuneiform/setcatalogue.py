"""The evaluation-set catalogue (IDEAS I-441, the first step of I-420's report): benchmark/records/set_catalogue_v0.json,
one record per set code, the one place a set's status, purpose, period, successor, lineage guard and frozen file are
written down. Everything else that used to list sets by hand is derived from it:

  cuneiform.evalsets      base_frozen_sets (the frozen files of the sets that are no forward version), FORWARD_OF,
                          FORWARD_SETS, SUBSET_OF, CARVED_OUT_SETS, RELEASED_SETS_GUARDED, LINEAGE_GUARDED,
                          EXTERNAL_SETS
  cuneiform.lineage_plans PURPOSE (the catalogue's roles: whether lineage plan v2 keeps new models clean of a role)
  benchmark/current_recipe.json  its per-period set lists ("sets"), written by `setcatalogue_checks recipe-sets` (the
                          test holds them equal), and its record_set, checked to be the period's one decision val

The record (SetEntry; the file's "about" names every field): period, role (test / val / dev), status (STATUSES:
decision, stratum, training-split, comparison-test, fresh-test, held-out, history; a history set says why:
superseded-unread, superseded-read, retired), superseded_by, purpose, external, source (its frozen file), forward_of / subset_of, guard
(carved-out / released / guarded / none), lineages (which model lineages may read it), photos, sigma (the
training spread, widened_pairs.SIGMA_BY_SET), power (I-420's detectable effects), revision (a forward version's release
revision), changes (the decisions that moved its fields: SetChange), note. Typed in the style of
cuneiform.ondisk (pydantic, strict, every field named: a misspelt field stops the read); the models live here because
this module is a leaf of the package (it imports no cuneiform module), so evalsets can derive its lists from it at
import without an import cycle.

Adding a set (one record): freeze its file and register it in benchmark/index.json; add its record at the end of
"sets" (registration order is frozen_sets' order; a forward version goes after the sets of earlier forward files) and
run `recipe-sets`; put its file in evalsets.SPLITS, or give it a carved-out exclusion, so eval_pids /
training_exclusions hold its tablets (tests/leakage checks every frozen set is excluded); when a set supersedes
another, move the other's status to history with superseded_by in the same commit; when a decision val changes, move
both statuses and the recipe's record_set together. Its reads of record, sigma and reference pair follow as they are
measured.

MEASUREMENT CORRECTIONS (IDEAS I-448 (a), owner 2026-12-03; the file's "corrections" and "revisions"): batched into
one revision per release, every period at once, never a forward version per finding between releases. A forward
version frozen since the policy names its revision (correction_problems stops one that names none, a revision spread
over two forward files, or two open revisions); the eleven made before it, one per finding, are listed in
corrections.before. A decision that moves a set's fields (status, role, purpose, ...) is written in its
record's changes with the date, who decided, the card, the old values (before) and why (change_problems). A change
recorded before a field was removed may name it (RETIRED_FIELDS).

NO READ LIMIT (IDEAS I-505, owner 2026-12-05): models are chosen on val only; a test set is read to report, never to
choose, as often as reports need, and every read is recorded (its run under runs/, reads_of_record). The field
single_use and the test-once guards that counted reads are gone; a test's tablets stay out of training as before.

HELD-OUT BENCHMARK SETS (IDEAS I-460; owner 2026-12-05): a public, versioned held-out benchmark per period, carved
from the corpus. A held-out set is carved out of the training pool (guard carved-out, so LINEAGE_GUARDED holds it):
its tablets and their twins and near-copies leave every training build, LM and dev set, and a model trained on them
does not read it (cuneiform.sealedsets, derived from the status). It has no read limit: models are chosen on val, each
release reports on it, and its reads are recorded like any other set's.

rules(rec) are the record's own (load stops on any); cuneiform.setcatalogue_checks holds it against reads_of_record,
the recipe, frozen_sets, lineage_plans, paired_ci's sigma and power's reference pairs, and is the
command line (list, check, recipe-sets)."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

from pydantic import BaseModel, ConfigDict, ValidationError

if TYPE_CHECKING:
    from typing import Any
    from pathlib import Path

FILE = "set_catalogue_v0.json"
Status = Literal["decision", "stratum", "training-split", "comparison-test", "fresh-test", "held-out", "history"]
History = Literal["superseded-unread", "superseded-read", "retired"]
Guard = Literal["carved-out", "released", "guarded", "none"]
STATUSES: tuple[str, ...] = get_args(Status)
HISTORY: tuple[str, ...] = get_args(History)
GUARDS: tuple[str, ...] = get_args(Guard)
TESTS = ("comparison-test", "fresh-test")   # the statuses of a test set
SEALED = "held-out"          # a held-out benchmark set (IDEAS I-460): out of all training, no read limit
_CLOSED = ConfigDict(strict=True, extra="forbid", frozen=True)
# fields a set record no longer has, which a change recorded before their removal may still name in "before"
RETIRED_FIELDS = {"single_use": "removed 2026-12-05 (IDEAS I-505, owner): no read limit on a test set"}


class SetSource(BaseModel):
    """Where a set's tablet ids are frozen: FILE (benchmark/<stable name> or data/<name> under the data root); KEY, the
    dotted path of the id list in a JSON file; FORMAT id-list for a .txt list with a '#' header (evalsets.id_list);
    WITHIN, the set whose tablets it must lie inside. A forward version names only its forward file."""
    model_config = _CLOSED
    file: str
    key: str | None = None
    format: Literal["id-list"] | None = None
    within: str | None = None


class SetPower(BaseModel):
    """I-420's approximate smallest detectable pooled-F1 difference on a set (cuneiform.power's formula)."""
    model_config = _CLOSED
    head2: int | float
    cheap_r: int | float
    measured: bool


class SetRole(BaseModel):
    """A set role (frozen_sets' test / val / dev) and whether lineage plan v2 keeps new models clean of its sets."""
    model_config = _CLOSED
    what: str
    lineage_clean: bool
    lineage_why: str


class SetChange(BaseModel):
    """A decision that moved fields of a set's record (IDEAS I-448): the day, who decided, the card, the fields' values
    before it (BEFORE: {field: old value}; the record holds the new ones) and why."""
    model_config = _CLOSED
    date: str
    by: str
    card: str
    before: dict[str, str | bool | None]
    why: str


class Revision(BaseModel):
    """A release revision of the measurement (IDEAS I-448, policy (a)): the one revision per release that batches the
    measurement corrections of every period (CORRECTIONS); RELEASE names the release, STATUS open (collecting) or
    frozen (its forward versions frozen, all periods at once, on DATE)."""
    model_config = _CLOSED
    release: str
    status: Literal["open", "frozen"]
    date: str | None = None
    what: str


class CorrectionsPolicy(BaseModel):
    """The catalogue's rule for measurement corrections (IDEAS I-448 (a), owner 2026-12-03): TEXT the rule; SINCE the
    day it binds; BEFORE the forward versions frozen before it, one per finding (exempt; each names no revision)."""
    model_config = _CLOSED
    text: str
    since: str
    card: str
    before: list[str]


class SetEntry(BaseModel):
    """One set code's record (the module docstring names the fields; rules holds them together)."""
    model_config = _CLOSED
    period: str
    role: str
    status: Status
    history: History | None = None
    superseded_by: str | None = None
    purpose: str
    external: bool = False
    source: SetSource
    forward_of: str | None = None
    subset_of: str | None = None
    guard: Guard
    lineages: str
    photos: str
    sigma: int | float | None = None
    power: SetPower | None = None
    revision: str | None = None
    changes: list[SetChange] = []
    note: str | None = None


class SetCatalogue(BaseModel):
    model_config = _CLOSED
    about: str
    version: str
    statuses: dict[str, str]
    history: dict[str, str]
    roles: dict[str, SetRole]
    corrections: CorrectionsPolicy
    revisions: dict[str, Revision]
    sets: dict[str, SetEntry]

    @classmethod
    def read(cls, path: Path) -> SetCatalogue:
        """The catalogue in PATH, typed; a missing file, bad JSON or a bad shape stops (rule 4)."""
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: the evaluation-set catalogue (IDEAS I-441)")
        try:
            return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, ValidationError) as e:
            raise ValueError(f"{path}: not a valid set catalogue:\n{e}") from None


def stable(file: str) -> str:
    """A benchmark file's stable name ("benchmark/x.json" -> "x.json"), as cuneiform.paths.repo_files names it."""
    return file.removeprefix("benchmark/")


@dataclass(frozen=True)
class Catalogue:
    """The catalogue as read, its rules held (rules), with the derived lists."""
    rec: SetCatalogue

    @property
    def sets(self) -> dict[str, SetEntry]:
        return self.rec.sets

    def codes(self, external: bool | None = None) -> list[str]:
        """Every code in registration order; EXTERNAL True / False: only the external / the frozen ones."""
        return [c for c, e in self.sets.items() if external is None or e.external == external]

    # ---- what evalsets, lineage_plans and the recipe derive ---------------------------------------------------------
    def base(self) -> list[str]:
        """The frozen sets that are no forward version (evalsets.base_frozen_sets), in order."""
        return [c for c in self.codes(external=False) if not self.sets[c].forward_of]

    def forward_of(self) -> dict[str, str]:
        return {c: e.forward_of for c, e in self.sets.items() if e.forward_of}

    def forward_files(self) -> tuple[str, ...]:
        """The forward-version files in order (evalsets.FORWARD_SETS: stable names)."""
        return tuple(dict.fromkeys(stable(e.source.file) for e in self.sets.values() if e.forward_of))

    def subset_of(self) -> dict[str, str]:
        return {c: e.subset_of for c, e in self.sets.items() if e.subset_of}

    def guarded(self, *kinds: str) -> tuple[str, ...]:
        """The frozen sets whose guard is one of KINDS, in order."""
        return tuple(c for c in self.codes(external=False) if self.sets[c].guard in kinds)

    def lineage_guarded(self) -> tuple[str, ...]:
        """evalsets.LINEAGE_GUARDED: every set with a lineage guard, the frozen ones first, then the external ones."""
        return self.guarded("carved-out", "guarded", "released") + tuple(
            c for c in self.codes(external=True) if self.sets[c].guard != "none")

    def external_files(self) -> dict[str, str]:
        """evalsets.EXTERNAL_SETS: {code: the stable name of its file}."""
        return {c: stable(self.sets[c].source.file) for c in self.codes(external=True)}

    def purposes(self) -> dict[str, tuple[bool, str]]:
        """lineage_plans.PURPOSE: {role: (whether lineage plan v2 keeps new models clean of its sets, why)}."""
        return {r: (x.lineage_clean, x.lineage_why) for r, x in self.rec.roles.items()}

    def sets_by_period(self) -> dict[str, list[str]]:
        """The recipe's "sets": {period: every set code of it, in registration order}."""
        out: dict[str, list[str]] = {}
        for c, e in self.sets.items():
            out.setdefault(e.period, []).append(c)
        return out

    def base_sets(self, bench: Callable[[str], Path], data: Path) -> list[tuple[str, str, list[str], str]]:
        """(code, role, ids, source file) of every base set (evalsets.base_frozen_sets), its ids read from its frozen
        file: BENCH finds a benchmark file by its stable name, DATA is the data root (for data/<name>)."""
        out: list[tuple[str, str, list[str], str]] = []
        docs: dict[str, dict[str, Any]] = {}
        for code in self.base():
            e = self.sets[code]
            p = data / e.source.file[len("data/"):] if e.source.file.startswith("data/") else bench(e.source.file)
            ids = read_ids(code, e, p, docs)
            w = e.source.within
            if w and not set(ids) <= set(next(i for c, _r, i, _s in out if c == w)):
                raise ValueError(f"{e.source.file}: {code} holds tablets outside {w}")
            out.append((code, e.role, ids, e.source.file))
        return out

    # ---- status ------------------------------------------------------------------------------------------------------
    def active(self, period: str | None = None) -> list[str]:
        """The sets read for new work (every status but history), of PERIOD or of every period."""
        return [c for c, e in self.sets.items() if e.status != "history" and period in (None, e.period)]

    def decision(self, period: str) -> str:
        """PERIOD's decision val (the recipe's record_set)."""
        out = [c for c, e in self.sets.items() if e.status == "decision" and e.period == period]
        if len(out) != 1:
            raise KeyError(f"period {period!r} has {len(out)} decision vals in benchmark/{FILE}: {out}")
        return out[0]

    def sealed(self) -> tuple[str, ...]:
        """The held-out benchmark sets (status held-out), in order (IDEAS I-460)."""
        return tuple(c for c, e in self.sets.items() if e.status == SEALED)

    def successor(self, code: str) -> str:
        """The set a set's superseded_by chain ends at (CODE itself for a set superseded by nothing); a loop or an
        unknown set stops."""
        seen = [code]
        while (nxt := self.sets[seen[-1]].superseded_by):
            if nxt in seen or nxt not in self.sets:
                raise ValueError(f"superseded_by: {' -> '.join([*seen, nxt])} loops or names no set")
            seen.append(nxt)
        return seen[-1]


def read_ids(code: str, e: SetEntry, path: Path, docs: dict[str, dict[str, Any]]) -> list[str]:
    """The ids of set CODE from its frozen file PATH: a .txt list (an id-list with a '#' header, sorted), or the list
    at the source's KEY of a JSON file, whose "roles" must name the catalogue's role for a subset (multicol_splits_v1).
    DOCS caches the JSON files read in one pass."""
    if not path.exists():
        raise FileNotFoundError(f"frozen evaluation list missing: {path} (see benchmark/README.md)")
    if path.suffix == ".txt":
        text = path.read_text(encoding="utf-8")
        if e.source.format == "id-list":
            return sorted(s.strip() for s in text.splitlines() if s.strip() and not s.lstrip().startswith("#"))
        return text.split()
    if str(path) not in docs:
        docs[str(path)] = json.loads(path.read_text(encoding="utf-8"))
    d = docs[str(path)]
    if e.subset_of and d["roles"][code] != e.role:
        raise ValueError(f"{path}: {code} has role {d['roles'][code]}, the set catalogue {e.role}")
    for k in (e.source.key or "").split("."):
        d = d[k]
    return list(d)


# ---- the rules (load stops on any) -------------------------------------------------------------------------------------
# (problem, when): each holds for one record E alone; _context_problems has the rules that read the other records
_Rule = tuple[str, Callable[[SetEntry], bool]]
_FILE_OK = ("benchmark/", "data/")
ENTRY_RULES: list[_Rule] = [
    ("history names why, and only for status history", lambda e: (e.status == "history") != bool(e.history)),
    ("superseded without superseded_by",
     lambda e: e.history in ("superseded-unread", "superseded-read") and not e.superseded_by),
    ("an active set superseded by another", lambda e: e.status != "history" and bool(e.superseded_by)),
    ("both a forward version and a subset", lambda e: bool(e.forward_of and e.subset_of)),
    ("a forward version names only its forward file",
     lambda e: bool(e.forward_of) and bool(e.source.key or e.source.format or e.source.within)),
    ("an external set is guarded and no version or subset",
     lambda e: e.external and bool(e.forward_of or e.subset_of or e.guard == "none")),
    ("a comparison or fresh test whose role is not test", lambda e: e.status in TESTS and e.role != "test"),
    ("decision, stratum or training-split for a test", lambda e: e.status in ("decision", "stratum", "training-split")
     and e.role == "test"),
    ("a held-out benchmark set is a test", lambda e: e.status == SEALED and e.role != "test"),
    ("a held-out benchmark set is carved out and lineage guarded (guard carved-out)",
     lambda e: e.status == SEALED and e.guard != "carved-out"),
    ("decision or training-split for a set that is no val",
     lambda e: e.status in ("decision", "training-split") and e.role != "val"),
    ("source: benchmark/<name> or data/<name>, .txt or .json",
     lambda e: not e.source.file.startswith(_FILE_OK) or not e.source.file.endswith((".txt", ".json"))),
    ("a .txt list has no key", lambda e: e.source.file.endswith(".txt") and bool(e.source.key)),
    ("format id-list is for a .txt list", lambda e: bool(e.source.format) and not e.source.file.endswith(".txt")),
    ("a JSON file needs the key of its id list",
     lambda e: e.source.file.endswith(".json") and not (e.source.key or e.forward_of or e.external)),
]


def _context_problems(e: SetEntry, sets: dict[str, SetEntry], seen: list[str]) -> list[str]:
    """The rules of record E that read the others: SETS every record, SEEN the codes registered before it."""
    out = []
    if e.superseded_by and e.superseded_by not in sets:
        out.append("superseded_by names no set")
    if any(v and v not in seen for v in (e.forward_of, e.subset_of, e.source.within)):
        out.append("forward_of, subset_of or within is no set registered before it")
    if e.forward_of in sets and sets[e.forward_of].role != e.role:
        out.append("a forward version keeps its base's role")
    return out


def _successor_problems(cat: Catalogue) -> list[str]:
    """A superseded set's chain ends at an active set of its period; every earlier version of an active forward
    version is history, superseded towards it."""
    out, sets = list[str](), cat.sets
    for c, e in sets.items():
        to = cat.successor(c)
        if e.superseded_by and (sets[to].status == "history" or sets[to].period != e.period):
            out.append(f"{c}: superseded by {e.superseded_by}, whose chain ends at {to} ({sets[to].status}, "
                       f"{sets[to].period}): not an active set of {e.period}")
        b = e.forward_of if e.status != "history" else None
        while b in sets:
            if sets[b].status != "history" or cat.successor(b) != c:
                out.append(f"{c}: active, but {b}, an earlier version, is {sets[b].status} towards {cat.successor(b)}")
            b = sets[b].forward_of
    return out


def rules(rec: SetCatalogue) -> list[str]:
    """Every way REC breaks the catalogue's own rules (empty = well formed); nothing outside the file is read."""
    out: list[str] = []
    if tuple(rec.statuses) != STATUSES or tuple(rec.history) != HISTORY:
        out.append(f"statuses / history: exactly {list(STATUSES)} / {list(HISTORY)}, each with its meaning")
    seen: list[str] = []
    for c, e in rec.sets.items():
        out += [f"{c}: {why}" for why, bad in ENTRY_RULES if bad(e)]
        out += [f"{c}: {why}" for why in _context_problems(e, rec.sets, seen)]
        out += [f"{c}: role {e.role!r} is none of {sorted(rec.roles)}"] if e.role not in rec.roles else []
        seen.append(c)
    if out:
        return out                                   # the chains below assume well-formed records
    cat = Catalogue(rec)
    try:
        out += _successor_problems(cat)
    except ValueError as err:
        out.append(str(err))
    for p in sorted({e.period for e in rec.sets.values()}):
        d = [c for c, e in rec.sets.items() if e.period == p and e.status == "decision"]
        out += [f"period {p}: {len(d)} decision vals {d} (exactly one)"] if len(d) != 1 else []
    files = [stable(e.source.file) for e in rec.sets.values() if e.forward_of]
    if files != sorted(files, key=cat.forward_files().index):
        out.append(f"forward versions out of file order: {files}")
    return out + correction_problems(rec) + change_problems(rec)


_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def correction_problems(rec: SetCatalogue) -> list[str]:
    """The corrections policy (IDEAS I-448 (a), owner 2026-12-03): measurement corrections are batched into one
    revision per release, every period at once, so a forward version frozen since the policy names its release
    revision (REVISIONS), the versions of one revision share one forward file (one freeze for every period) that no
    other revision or earlier version uses, and at most one revision is open. The forward versions frozen before it
    (BEFORE, one per finding) name none."""
    out: list[str] = []
    pol, fwd = rec.corrections, {c: e for c, e in rec.sets.items() if e.forward_of}
    out += [f"corrections.before: {c} is no forward version" for c in pol.before if c not in fwd]
    out += [] if _DATE.match(pol.since) else [f"corrections.since {pol.since!r} is not a date"]
    by_rev: dict[str, set[str]] = {}
    for c, e in rec.sets.items():
        if e.revision and not e.forward_of:
            out.append(f"{c}: revision {e.revision} on a set that is no forward version")
        elif c in pol.before and e.revision:
            out.append(f"{c}: frozen before the corrections policy (corrections.before), yet names revision "
                       f"{e.revision}")
        elif e.forward_of and c not in pol.before and e.revision not in rec.revisions:
            out.append(f"{c}: a forward version frozen since {pol.since} names its release revision (one revision "
                       f"per release, every period at once: the catalogue's corrections policy, IDEAS I-448); "
                       f"{e.revision!r} is none of {sorted(rec.revisions)}")
        if e.revision in rec.revisions:
            by_rev.setdefault(e.revision, set()).add(stable(e.source.file))
    before_files = {stable(fwd[c].source.file) for c in pol.before if c in fwd}
    for r, fs in by_rev.items():
        if len(fs) != 1 or fs & before_files or any(fs & o for q, o in by_rev.items() if q != r):
            out.append(f"revision {r}: its forward versions are in {sorted(fs)}: one forward file per revision, "
                       "shared with no other revision or earlier version")
    out += [f"revision {r}: frozen without a date" for r, v in rec.revisions.items()
            if v.status == "frozen" and not (v.date and _DATE.match(v.date))]
    opened = [r for r, v in rec.revisions.items() if v.status == "open"]
    return out + ([f"revisions {opened} are open: one at a time (the next release's)"] if len(opened) > 1 else [])


def change_problems(rec: SetCatalogue) -> list[str]:
    """Each recorded change names a date and the fields it moved, by their names, with their old values."""
    out: list[str] = []
    for c, e in rec.sets.items():
        for ch in e.changes:
            out += [] if _DATE.match(ch.date) else [f"{c}: change dated {ch.date!r}, not a date"]
            out += [f"{c}: change of {ch.date} names {k!r}, no field of a set record" for k in ch.before
                    if (k not in SetEntry.model_fields and k not in RETIRED_FIELDS) or k == "changes"]
            out += [] if ch.before else [f"{c}: change of {ch.date} moved nothing"]
    return out


_CACHE: dict[tuple[str, float], Catalogue] = {}


def load(path: Path) -> Catalogue:
    """The catalogue in PATH (repo_files finds it: evalsets.bench(FILE)), checked (SetCatalogue, rules); read once
    per file version. A missing file stops (rule 4)."""
    key = (str(path), path.stat().st_mtime if path.is_file() else 0.0)
    if key not in _CACHE:
        rec = SetCatalogue.read(path)
        bad = rules(rec)
        if bad:
            raise ValueError(f"{path}: the set catalogue breaks its rules:\n  " + "\n  ".join(bad))
        _CACHE[key] = Catalogue(rec)
    return _CACHE[key]
