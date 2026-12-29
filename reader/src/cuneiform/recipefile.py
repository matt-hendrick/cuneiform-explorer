"""The recipe file, benchmark/current_recipe.json (IDEAS I-265; cuneiform.recipe is what reads runs and models
against it): its keys (KEYS), its loader and validation, and the resolved settings of one period and side
(resolved, env_lines, show_lines, table_rows). cuneiform.recipe re-exports these names.

The file:
  sets          {period: [set codes]}: every set of reads_of_record (and every frozen set) in exactly one period
  periods       {period: {name, record_set, read: {KEY: entry}, train: {KEY: entry} | null, train_why}}: record_set
                is the set whose read of record names the model of record (MODEL must equal its model, or be per_job
                while the set is pending its first read)
  exceptions    {id: {periods, side, set: {KEY: value}, reason, finding, since, jobs}}: a paired comparison that
                holds an older setting on both arms names its exception (env / check --except ID); removed when
                its comparison has finished (its jobs archived, I-506)
An entry is {value, finding, since[, note][, sha1][, per_job][, by_set: {set: entry}]}: value null = unset (off);
per_job = no recipe value (value null): the job sets it, the text is the policy; finding = the §N / §N item M / I-NNN
that adopted it (at least one, each must exist); since = the adoption date (YYYY-MM-DD); sha1 = the LM file's SHA-1.
The keys of each side are KEYS below, exactly (an unknown or missing key is a malformed recipe; RETIRED_KEYS, the guard
versions among them since I-506, are read only in an earlier commit's file, at_commit): each names the
variable `env` prints (RECIPE_* where it is not a face_infer / train_face variable: an argument, a step, the scorer,
code) and how `check` reads it from a run's config.json / summary.json or a model's meta.json.

No defaults: an unknown period, set, key or exception stops (ValueError / KeyError)."""
from __future__ import annotations

import functools
import hashlib
import re
import shlex
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

from cuneiform import periods as PER
from cuneiform.paths import repo_files as AR
from cuneiform.paths import repo_files as _BF
from . import ondisk as OD
from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    from collections.abc import Iterable

ROOT = REPO
FILE = PurePosixPath("benchmark/current_recipe.json")   # its stable name; repo_files finds the file (IDEAS I-287)
SIDES = ("read", "train")
UNKNOWN = object()          # a setting a run or model did not record (printed "?": never a match, never a default)


@dataclass(frozen=True)
class Key:
    side: str
    var: str                # what env assigns (a face_infer / train_face variable, else RECIPE_<KEY>)
    kind: str               # str | float | bool
    in_env: bool            # passed to the script through the environment (RECIPE_READ_ENV / RECIPE_TRAIN_ENV)
    exact: bool = False     # numerically identical option: a difference is printed, never a deviation
    what: str = ""
    build: bool = False     # a data-build or guard setting, not recorded by the model: unknown is printed, not counted


KEYS: dict[str, Key] = {
    # read: face_infer.py (and the scorer)
    "MODEL": Key("read", "RECIPE_MODEL", "str", False, what="the model of record (face_infer's model argument)"),
    "LM_PATH": Key("read", "LM_PATH", "str", True, what="the sign LM (path; sha1 pins the file)"),
    "LM_VERSION": Key("read", "RECIPE_LM_VERSION", "str", False, what="the LM's version (the _vN of its file name)"),
    "LM_ALPHA": Key("read", "LM_ALPHA", "float", True),
    "LM_BETA": Key("read", "LM_BETA", "float", True),
    "LM_BLANK": Key("read", "LM_BLANK", "float", True, what="the CTC blank penalty"),
    "NSCALE": Key("read", "NSCALE", "str", True),
    "DETR_K": Key("read", "DETR_K", "float", True),
    "DETR_DEVICE": Key("read", "RECIPE_DETR_DEVICE", "str", False, build=True,
                       what="the eBL detector's device (scripts/ext/ebl_detr_hf.py --device cpu|cuda; I-187)"),
    "REDETECT_DEVICE": Key("read", "RECIPE_REDETECT_DEVICE", "str", False, build=True,
                           what="the sparse re-detection's device (sparse_redetect.py run --device cpu|cuda; the same "
                                "in every period; I-310); redetect.json records it since I-310"),
    "COLUMNS": Key("read", "COLUMNS", "str", True),
    "GOLD_PARSE": Key("read", "RECIPE_GOLD_PARSE", "str", False, what="the scorer's gold parse (atf.GOLD_PARSE)"),
    "GOLD_REVISION": Key("read", "RECIPE_GOLD_REVISION", "str", False, build=True,
                         what="the revision of the gold files scored (runs.GOLD_REVISION; summary.json gold_revision)"),
    "CROP_ROUTE": Key("read", "RECIPE_CROP_ROUTE", "str", False,
                      what="how faces reach the reader: saved crops (FACES_DIR) or cut live (LIVE_CROP v0 | v1); "
                           "config crop_route (I-269), inferred from FACES_DIR before it"),
    # train: train_face.py and the face builders
    "KEEP": Key("train", "KEEP", "str", True),
    "TRAIN_SEED": Key("train", "TRAIN_SEED", "str", True),
    "BLANK_INIT": Key("train", "BLANK_INIT", "str", True),
    "FUSED_ADAMW": Key("train", "FUSED_ADAMW", "str", True),
}
# Keys that left the recipe, each with why (`what`). Since I-506 (2026-12-06) the guard versions: not choices, each
# guard runs unconditionally in the code at its current version and every run records the version it ran under; the
# recipe holds only real choices. The current file may not name them (validate); a recipe file of an earlier commit
# (at_commit: the recipe a finished job ran with) still does, and is read with them, as it ran.
RETIRED_KEYS: dict[str, Key] = {
    "NEAR_COPIES": Key("read", "NEAR_COPIES", "str", True, what="I-506: the LM guard's near-copy list, "
                       "evalsets.DEFAULT_NEAR_COPIES when unset, recorded in config.json env by face_infer (an LM read "
                       "without it was guarded under v1: cuneiform.nearcopyflip)"),
    "LM_SAME_OBJECT": Key("read", "LM_SAME_OBJECT", "str", True, what="I-506: the LM guard's same-object check, "
                          "evalsets.DEFAULT_SAME_OBJECT when unset, recorded in config.json env by face_infer (an LM "
                          "read without it was checked under none: nearcopyflip)"),
    "TRAIN_NEAR_COPIES": Key("train", "RECIPE_TRAIN_NEAR_COPIES", "str", False, build=True,
                             what="I-506: the near-copy list training_exclusions() holds (evalsets.eval_near_copies): "
                                  "code"),
    "SAME_OBJECT": Key("train", "SAME_OBJECT", "str", True, build=True,
                       what="I-506: the builders' opt-in same-object lists; the policy is the frozen_relatives "
                            "behaviour, always on and stamped on every face and LM build"),
    "MUSEUM_TWINS": Key("train", "RECIPE_MUSEUM_TWINS", "str", False, build=True,
                        what="I-506: the lineage guard's museum twins (evalsets.MUSEUM_TWINS): code, recorded in each "
                             "lineage plan's guard (lineage_plans.Guard)"),
    "SPARSE_REDETECT": Key("read", "RECIPE_SPARSE_REDETECT", "bool", False,
                           what="I-338 (2026-12-01): a behaviour, stamped in every read's pipeline block"),
    "DETR_BACKEND": Key("read", "RECIPE_DETR_BACKEND", "str", False, build=True,
                        what="I-493 (2026-12-12): the eBL detector's backend, transformers (I-334, F-0141), the only "
                             "one since the WSL route was removed (detr_inputs.DETECTOR); each box file records it")}


def key(k: str) -> Key:
    """The definition of recipe key K: KEYS, else a RETIRED_KEYS entry (an earlier commit's recipe); else KeyError."""
    return KEYS.get(k) or RETIRED_KEYS[k]


ENTRY_FIELDS = {"value", "finding", "since", "note", "sha1", "per_job", "by_set"}
EXCEPTION_FIELDS = {"periods", "side", "set", "reason", "finding", "since", "jobs"}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# I-723 verified copies of the I-472 inputs. Isolated checkouts share data but have empty logs.
# Require byte identity of both index.jsonl and drops.json before using the retained source.
_PROOF723 = {
    "logs/openai-proof723/verified723/original": (
        "01653513d07bf3a88f3333507cb1a8d53ccd6612319bd26571d4f0fa8e57814f",
        "2b9e1c5b38116ac8512da91726c41ee3dd7ff275f06349fac7c13184b37dc8b4"),
    "logs/openai-proof723/verified723/added": (
        "44c7881744e7e15caa89dbbedafb80b8725820a74994b20d1287739ab1f78661",
        "917d00a8ee25e2f6a6aec4493d0d52a5ba1a7dbae146aa8d4b0ac27eb78eb551"),
}


def training_dir(d: str, data_root: Path, root: Path | str | None = None) -> Path:
    """Resolve recorded face sets. Training proofs under logs/ belong to the checkout."""
    name = str(d).replace("\\", "/")
    if name.startswith("logs/"):
        recorded = Path(root or ROOT) / name
        if name in _PROOF723 and not recorded.exists():
            source = data_root / "derived/i472_pair_s79/indices" / Path(name).name
            for file, digest in zip(("index.jsonl", "drops.json"), _PROOF723[name], strict=True):
                if not (source / file).is_file():
                    return recorded
                with (source / file).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        return recorded
            return source
        return recorded
    return Path(data_root) / name.removeprefix("data/")


def path(root: Path | str | None = None) -> Path:
    return _BF.benchmark_path(FILE, root or ROOT, must_exist=False)


def load(root: Path | str | None = None) -> dict[str, Any]:
    """The recipe file as read, checked (validate); a missing file or a malformed recipe stops."""
    p = path(root)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: the current recipe (IDEAS I-265)")
    rec = OD.Recipe.read(p).as_dict()          # the containers' types (cuneiform.ondisk); the rules: validate
    bad = validate(rec)
    if bad:
        raise ValueError(f"{p}: malformed recipe:\n  " + "\n  ".join(bad))
    return rec


def at_commit(commit: str, root: Path | str | None = None) -> dict[str, Any]:
    """The recipe file as it was at COMMIT (git show, in ROOT's repository): the settings a job that ran at that commit
    ran with (IDEAS I-506). It passed its own consistency test then and is not validated against today's KEYS: a key
    that left the recipe since is read by its RETIRED_KEYS definition, a key added since is absent. A commit git cannot
    show the file at stops (CalledProcessError), and so does a key neither KEYS nor RETIRED_KEYS defines (KeyError)."""
    import json
    import subprocess
    r = Path(root or ROOT)
    rel = path(r).relative_to(r).as_posix()
    rec = json.loads(subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=r, capture_output=True, check=True,
                                    encoding="utf-8").stdout)
    names = {k for per in rec["periods"].values() for side in SIDES for k in (per.get(side) or {})}
    names |= {k for x in (rec.get("exceptions") or {}).values() for k in x["set"]}
    for k in sorted(names):
        key(k)
    return rec


def _period_identity(p: str, per: dict[str, Any]) -> list[str]:
    """The recipe period P (its entry PER) held to cuneiform.periods, the one source of a period's identity: a present
    period there. Its name lives there only: the recipe's copy was dropped on the owner's OK (2026-12-11, IDEAS I-541
    D5 leftovers), and a "name" put back is refused."""
    known = PER.PERIODS.get(p)
    out = [] if known is not None and known.present else [
        f"{p}: not a present period of cuneiform.periods (a new reader period is declared there first)"]
    return out + ([f"{p}: name is retired (cuneiform.periods holds a period's name)"] if "name" in per else [])


def validate(rec: dict[str, Any]) -> list[str]:
    """Every way REC is malformed (empty = well formed): structure, keys (KEYS, exactly, per side), value types,
    dates, at least one citation per entry and exception, exceptions naming known periods / keys."""
    out: list[str] = []
    periods = rec.get("periods")
    if not isinstance(periods, dict) or not periods:
        return ["no periods"]
    sets = rec.get("sets")
    if not isinstance(sets, dict) or set(sets) != set(periods):
        out.append(f"sets: one list per period ({sorted(periods)}), got {sorted(sets or {})}")
        sets = sets if isinstance(sets, dict) else {}
    seen: dict[str, str] = {}
    for p, codes in sets.items():
        for c in codes or []:
            if c in seen:
                out.append(f"set {c} is in two periods ({seen[c]}, {p})")
            seen[c] = p
    for p, per in periods.items():
        if not isinstance(per, dict):
            out.append(f"{p}: not an object")
            continue
        out += ([] if per.get("record_set") else [f"{p}: no record_set"]) + _period_identity(p, per)
        if per.get("record_set") and seen.get(per["record_set"]) != p:
            out.append(f"{p}: record_set {per.get('record_set')} is not one of its sets")
        for side in SIDES:
            if side not in per:
                out.append(f"{p}: no {side} side (null with {side}_why where it does not apply)")
                continue
            if per[side] is None:
                if not per.get(f"{side}_why"):
                    out.append(f"{p}: {side} is null without {side}_why")
                continue
            want = {k for k, d in KEYS.items() if d.side == side}
            got = set(per[side])
            if got != want:
                out.append(f"{p} {side}: missing {sorted(want - got)}, unknown {sorted(got - want)}")
            for k, e in per[side].items():
                if k in KEYS:
                    out += [f"{p} {side} {k}: {m}" for m in entry_problems(k, e, top=True)]
                    for s, se in (e.get("by_set") or {}).items() if isinstance(e, dict) else ():
                        if seen.get(s) != p:
                            out.append(f"{p} {side} {k}: by_set {s} is not a set of {p}")
                        out += [f"{p} {side} {k} by_set {s}: {m}" for m in entry_problems(k, se, top=False)]
    for xid, x in (rec.get("exceptions") or {}).items():
        if not isinstance(x, dict):
            out.append(f"exception {xid}: not an object")
            continue
        if set(x) - EXCEPTION_FIELDS or not {"periods", "side", "set", "reason", "finding", "since"} <= set(x):
            out.append(f"exception {xid}: fields {sorted(x)} (needs periods, side, set, reason, finding, since; "
                       f"optional jobs)")
            continue
        if x["side"] not in SIDES:
            out.append(f"exception {xid}: side {x['side']!r}")
        for p in x["periods"]:
            if p not in periods:
                out.append(f"exception {xid}: unknown period {p!r}")
            elif periods[p].get(x["side"]) is None:
                out.append(f"exception {xid}: {p} has no {x['side']} recipe")
        for k, v in x["set"].items():
            if k not in KEYS or KEYS[k].side != x["side"]:
                out.append(f"exception {xid}: {k} is not a {x['side']} key")
            else:
                ent = v if isinstance(v, dict) else {"value": v}
                out += [f"exception {xid} {k}: {m}" for m in _value_problems(k, ent.get("value"))]
        if not str(x["reason"]).strip():
            out.append(f"exception {xid}: empty reason")
        if not _DATE.match(str(x["since"])):
            out.append(f"exception {xid}: since {x['since']!r} is not YYYY-MM-DD")
        if not citations(x["finding"]):
            out.append(f"exception {xid}: finding {x['finding']!r} cites no §N or I-NNN")
    return out


def entry_problems(k: str, e: object, top: bool) -> list[str]:
    if not isinstance(e, dict):
        return ["not an object"]
    out = []
    extra = set(e) - ENTRY_FIELDS
    if extra:
        out.append(f"unknown fields {sorted(extra)}")
    if not top and "by_set" in e:
        out.append("by_set inside by_set")
    for f in ("value", "finding", "since"):
        if f not in e:
            out.append(f"no {f}")
    if "since" in e and not _DATE.match(str(e["since"])):
        out.append(f"since {e['since']!r} is not YYYY-MM-DD")
    if "finding" in e and not citations(e["finding"]):
        out.append(f"finding {e.get('finding')!r} cites no §N or I-NNN")
    if "per_job" in e:
        if e.get("value") is not None or not str(e["per_job"]).strip():
            out.append("per_job needs value null and the policy text")
    else:
        out += _value_problems(k, e.get("value"))
    if "sha1" in e and (k != "LM_PATH" or not re.fullmatch(r"[0-9a-f]{40}", str(e["sha1"]))):
        out.append("sha1 is an LM_PATH's 40-hex SHA-1")
    return out


def _value_problems(k: str, v: object) -> list[str]:
    kind = KEYS[k].kind
    if v is None:
        return []
    if kind == "bool":
        return [] if isinstance(v, bool) else [f"value {v!r}: true or false"]
    if not isinstance(v, str) or not v:
        return [f"value {v!r}: a non-empty string (as the variable is written) or null"]
    if kind == "float":
        try:
            float(v)
        except ValueError:
            return [f"value {v!r}: a number"]
    return []


# a citation: ("§", section, [items]), ("F", "F-NNNN", []) or ("I", "NNN", []): the first tells the others' types
type Citation = tuple[Literal["§"], int, list[int]] | tuple[Literal["F"], str, list[int]] | tuple[Literal["I"], str, list[int]]


def citations(text: str | None) -> list[Citation]:
    """The citations of TEXT, in order: ("§", section, [items]), ("F", "F-NNNN", []) and ("I", "NNN", []). The §
    and F forms are cuneiform.notebook.findings.refs' (IDEAS I-304)."""
    from cuneiform.notebook import findings as FD
    text = str(text or "")
    out: list[tuple[int, Citation]] = [(r.start, ("F", r.fid, []) if r.fid else ("§", r.sec, list(r.items)))
                                       for r in FD.refs(text)]
    out += [(m.start(), ("I", m.group(1), [])) for m in re.finditer(r"\bI-(\d{3})\b", text)]
    return [c for _, c in sorted(out, key=lambda x: x[0])]


def citation_problems(text: str | None, root: Path | str | None = None) -> list[str]:
    """The citations of TEXT that do not exist: an I-NNN without notebook/ideas/I-NNN.md, and each finding reference
    that does not resolve (cuneiform.notebook.findings: F-NNNN, §N, §N item K through the findings that replace §86's items,
    else an item still numbered in the section's file)."""
    from cuneiform.notebook import findings as FD
    root = Path(root or ROOT)
    nb = FD.Notebook.cached(root)
    out = []
    for c in citations(text):          # c[0] tells the kind (and so c[1]'s type)
        if c[0] == "I":
            if not AR.card_path(f"I-{c[1]}", root).exists():
                out.append(f"I-{c[1]}: no notebook/ideas/I-{c[1]}.md")
            continue
        refs = [FD.Ref(c[1], fid=c[1])] if c[0] == "F" else [FD.Ref(f"§{c[1]}", section=c[1])] if not c[2] else \
            [FD.Ref(f"§{c[1]} item {i}", section=c[1], items=[i]) for i in c[2]]
        for r in refs:
            try:
                nb.target(r)
            except FD.FindingsError as e:
                out.append(str(e))
    return out


# ---- the recipe of one period and side ---------------------------------------------------------------------------
def period_of(rec: dict[str, Any], period: str) -> str:
    """The period code (case-insensitive: OB = ob); an unknown one stops."""
    p = str(period).lower()
    if p not in rec["periods"]:
        raise KeyError(f"no period {period!r} in {FILE.as_posix()} (periods: {', '.join(rec['periods'])})")
    return p


def period_of_set(rec: dict[str, Any], set_code: str, root: Path | str | None = None) -> str:
    """The period of SET_CODE: its recipe period, else, for a frozen set of a period with no reader yet (I-541 D6), its
    catalogue period (declared_period_of_set): such a period has no recipe, so period_of and resolved stop on it. A set
    in neither stops."""
    for p, codes in rec["sets"].items():
        if set_code in codes:
            return p
    p = declared_period_of_set(set_code, root)
    if p is not None:
        return p
    raise KeyError(f"set {set_code!r} is in no period of {FILE.as_posix()} (add it to \"sets\")")


def declared_period_of_set(set_code: str, root: Path | str | None = None) -> str | None:
    """The catalogue period (benchmark/records/set_catalogue_v0.json) of SET_CODE when it is a declared period with no
    reader (cuneiform.periods: in PERIODS, not PRESENT), else None; a root with no catalogue (a test's fixture) has
    none."""
    from cuneiform.paths import repo_files as AR
    from . import setcatalogue as SC
    f = AR.benchmark_path(SC.FILE, root or ROOT, must_exist=False)
    if not f.exists():
        return None
    p = _catalogue_periods(str(f), f.stat().st_mtime_ns).get(set_code)
    return p if p in PER.PERIODS and p not in PER.PRESENT else None


@functools.lru_cache(maxsize=4)
def _catalogue_periods(path: str, _mtime: int) -> dict[str, str]:
    from . import setcatalogue as SC
    return {c: p for p, cs in SC.load(Path(path)).sets_by_period().items() for c in cs}


def resolved(rec: dict[str, Any], period: str, side: str, set_code: str | None = None, excepts: Iterable[str] = ()
             ) -> dict[str, dict[str, Any]]:
    """{KEY: entry} of PERIOD's SIDE with SET_CODE's by_set entries and the named exceptions applied (an applied
    exception's entry carries "exception": id and its reason). Unknown period, side, set or exception stops."""
    p = period_of(rec, period)
    if side not in SIDES:
        raise KeyError(f"side {side!r}: read or train")
    per = rec["periods"][p]
    if per[side] is None:
        raise KeyError(f"{p} has no {side} recipe: {per.get(f'{side}_why')}")
    if set_code is not None and period_of_set(rec, set_code) != p:
        raise KeyError(f"set {set_code} is a {period_of_set(rec, set_code)} set, not {p}")
    out = {}
    for k, e in per[side].items():
        e2 = {f: v for f, v in e.items() if f != "by_set"}
        if set_code is not None and set_code in (e.get("by_set") or {}):
            e2 = {**e2, **e["by_set"][set_code], "set": set_code}
        out[k] = e2
    for xid in excepts:
        x = (rec.get("exceptions") or {}).get(xid)
        if x is None:
            raise KeyError(f"no exception {xid!r} in {FILE.as_posix()} (exceptions: "
                           f"{', '.join(rec.get('exceptions') or {}) or 'none'})")
        if p not in x["periods"] or x["side"] != side:
            raise KeyError(f"exception {xid} is for {x['side']} on {', '.join(x['periods'])}, not {side} on {p}")
        for k, v in x["set"].items():
            ent = v if isinstance(v, dict) else {"value": v}
            out[k] = {"value": ent.get("value"), "sha1": ent.get("sha1"), "finding": x["finding"],
                      "since": x["since"], "exception": xid, "note": x["reason"]}
            if out[k]["sha1"] is None:
                del out[k]["sha1"]
    return out


def env_lines(rec: dict[str, Any], period: str, side: str, set_code: str | None = None, excepts: Iterable[str] = (),
              export: bool = False) -> list[str]:
    """The shell lines `recipe.py env` prints: one assignment (or unset) per key with its finding as a comment, then
    RECIPE_<SIDE>_ENV (the script's variables as `env` arguments: VAR=value and -u VAR for unset ones) and
    RECIPE_PER_JOB (the variables the job must set itself)."""
    p = period_of(rec, period)
    ent = resolved(rec, p, side, set_code, excepts)
    pre = "export " if export else ""
    out = [f"# recipe {p} {side} ({PER.get(p).name}; {FILE.as_posix()}, updated {rec.get('updated')})"
           + (f", set {set_code}" if set_code else "")]
    envargs, per_job = [], []
    for k, e in ent.items():
        d = key(k)
        why = f"{e['finding']}, since {e['since']}" + (f"; exception {e['exception']}: {e['note']}"
                                                       if e.get("exception") else "")
        if "per_job" in e:
            per_job.append(d.var)
            out.append(f"# {d.var}: per job ({e['per_job']}) [{why}]")
            continue
        v = e["value"]
        if v is None:
            out.append(f"unset {d.var}  # unset [{why}]")
            if d.in_env:
                envargs.append(f"-u {d.var}")
            continue
        s = ("1" if v else "0") if isinstance(v, bool) else v
        out.append(f"{pre}{d.var}={shlex.quote(s)}  # [{why}]")
        if d.in_env:
            envargs.append(f"{d.var}={s}")
    for x in excepts:
        out.append(f"# exception {x}: {rec['exceptions'][x]['reason']}")
    envargs = [x for x in envargs if x.startswith("-u ")] + [x for x in envargs if not x.startswith("-u ")]
    out.append(f"{pre}RECIPE_{side.upper()}_ENV={shlex.quote(' '.join(envargs))}")   # env's options come first
    out.append(f"{pre}RECIPE_PER_JOB={shlex.quote(' '.join(per_job))}")
    return out


def table_rows(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """The registry's recipe table: one row per (period, side, key) with scope "period", one per by_set entry
    (scope "set <code>") and one per exception key (scope "exception <id>", side its side, per period)."""
    out = []

    def row(p: str, side: str, k: str, e: dict[str, Any], scope: str) -> dict[str, Any]:
        v = e.get("value")
        return {"period": p, "side": side, "key": k,
                "value": None if v is None else (("true" if v else "false") if isinstance(v, bool) else str(v)),
                "per_job": e.get("per_job"), "finding": e.get("finding"), "since": e.get("since"), "scope": scope,
                "note": e.get("note")}
    for p, per in rec["periods"].items():
        for side in SIDES:
            for k, e in (per[side] or {}).items():
                out.append(row(p, side, k, e, "period"))
                for s, se in (e.get("by_set") or {}).items():
                    out.append(row(p, side, k, se, f"set {s}"))
    for xid, x in (rec.get("exceptions") or {}).items():
        for p in x["periods"]:
            for k, v in x["set"].items():
                ent = v if isinstance(v, dict) else {"value": v}
                out.append(row(p, x["side"], k, {**ent, "finding": x["finding"], "since": x["since"],
                                                 "note": x["reason"]}, f"exception {xid}"))
    return out


def redetect_device_of(root: Path | str | None = None) -> tuple[str, str]:
    """(device, where it came from) of the sparse re-detection by the current recipe at ROOT (detr_inputs.redetect_device
    asks for it when no --device or RECIPE_REDETECT_DEVICE is given): its REDETECT_DEVICE, which must be one value in
    every period and set (by_set entries included), else ValueError (IDEAS I-310; moved here from detr_inputs, I-417 cut C3)."""
    return _one_read_value(root, "REDETECT_DEVICE", "--device cpu|cuda")


def _one_read_value(root: Path | str | None, k: str, flag: str) -> tuple[str, str]:
    """(the read key K's one value in every period and set of the current recipe at ROOT, where it came from); several
    values (or none) stop (ValueError naming sparse_redetect.py's FLAG)."""
    rec = load(root)
    vals = {}
    for p, per in rec["periods"].items():
        if per.get("read") is None:
            continue
        e = per["read"][k]
        vals[p] = e.get("value")
        for code, se in (e.get("by_set") or {}).items():
            vals[f"{p} {code}"] = se.get("value")
    if len(set(vals.values())) != 1:
        raise ValueError(f"the recipe's {k} is not one value in every period ({vals}): give sparse_redetect.py {flag}")
    return next(iter(vals.values())), f"{FILE} {k}"
