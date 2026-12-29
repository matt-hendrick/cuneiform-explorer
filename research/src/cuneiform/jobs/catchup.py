"""Catch-up reads (IDEAS I-303): bring headline rows up to the current recipe. A second flow of the job library beside
the comparison job (job.py): no training. A spec file defines CATCHUP = Catchup(...) and runs as a job
(`python -m cuneiform.jobs SPEC --job NAME [--rehearse | --plan]`).

For each row (a headline test set, its val set, the period's model of record and LM):
  1. checks, no GPU: the recipe still says what the spec pinned (a moved model of record or setting stops: the lead
     re-checks the job), the models' and LMs' SHA-1s, the read of record of each test set (reg.py records --check),
     the frozen sets against the source runs, every input, the LM guard and the lineage guard on every set read, the
     frozen report-apart lists against a recomputation, and that no test set was read with the row's model before;
  2. CPU: the sparse faces of each test set re-detected (sparse_redetect.py run), and a saved crop set the spec builds
     (with its edge set: build_crops.py writes both; the edge read, I-340, reads it where the period reads edges),
     each only when missing;
  3. GPU, val: stage 1, a grid of (blank, beta) at the recipe's alpha; stage 2, alpha at stage 1's choice (choose(),
     the rule in the spec); the wrong-tablet control of the recipe point and of the choice; rule 6 on val (a large
     move, a wrong-tablet control near the read, a tablet newly at F1 0) stops the job before any test is read;
  4. GPU, test: each test set read ONCE with the row's choice; the run checked (model, device, crop route, sparse
     re-detection, gold parse and revision, tablets), the wrong-tablet control, recipe.py check (only the stated
     deviations may differ), reg.py diff (record model -> model, the stated --allow), paired_ci against the read of
     record (all tablets, then without the report-apart tablets), the numbers from widened_pairs.gate;
  5. the verdict: every row moves to its recipe read with its interval (a loss is reported as a loss); rule-6 flags
     make it UNDECIDED; logs/<job>.verdict.json holds the numbers, the proposed reads_of_record entries and recipe
     by_set entries, for the lead to commit after the rule-7 review. Then JOB_DONE.

Modes as the library's (context.py): rehearse runs every check and every post-read step on stand-ins (each val grid
point: the spec's val stand-in; each test read: its read of record), plan prints the commands.

Report-apart lists (benchmark/reports/report_apart_i303/, frozen before the run by `cuneiform-catchup
freeze SPEC`): per (set, model, LM) the tablets that the leakage audits of round 1 (I-302) and round 2 (I-309)
(data/derived/i302_audit.json, i309_audit.json: each pair with the models whose lineage trained on its other id and the
LMs that hold it) touch through the model's lineage or the LM, and for a test set also those the lineage guard only
warns about (near-copies in every list up to the newest and other records by museum number in the lineage: evalsets.lineage_problem's
"report these tablets apart"), plus each later audit's additions (Catchup.apart_adds: a folder of
<set>.<model>.<LM>.add.txt files and the README.json giving each tablet's reason, e.g. I-320's report_apart_i320). The
job recomputes them and stops on a difference."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.errors import ConfigError, StaleArtifactError
from .. import atf as A
from .. import cleansubset as CL
from cuneiform.paths import code_state as CS
from .. import evalsets as E
from .. import pooled as PO
from .. import scorecache as SCC
from .. import widened_pairs as WP
from .. import ondisk as OD
from .. import ondisk_files as ODF
from .. import recipe as RP
from .. import records as RC
from .. import runs as RU
from . import goldparse as GP
from . import detector as DT
from . import steps as S
from .context import Ctx, Stop
from . import spec as SP

if TYPE_CHECKING:
    from collections.abc import Collection
    from types import SimpleNamespace

    from .testread import TestRead

LIB_ROOT = S.LIB_ROOT
FACE_INFER = S.FACE_INFER
WRONG_TABLET = S.WRONG_TABLET
XX_LINE = re.compile(r"^  XX (\w+):", re.M)


# ---- the spec --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    """What a read of one set reads."""
    source: str                               # runs/<source>/tablets: the set's tablets
    detr_dir: str                             # the detector boxes read (the sparse faces re-detected: <plain>_up2)
    redetect: tuple[str, str]                 # (crops, plain detector output): sparse_redetect.py run when missing
    faces_dir: str | None = None              # saved crops (FACES_DIR); None: cut live from the photo (LIVE_CROP v0)
    faces_build: bool = False                 # the job builds faces_dir (and its edge set, <faces_dir>_edges) with
    #                                           build_crops.py when missing (the edge read, I-340: steps.edges_env)

    @property
    def route(self) -> str:
        return "saved" if self.faces_dir else "live"


@dataclass(frozen=True)
class Row:
    """One headline row: its test set, the val set its decode is chosen on, the model and LM read."""
    code: str                                 # the headline test set (frozen set code)
    val: str                                  # the val set the decode is chosen on
    period: str                               # recipe period
    model: str                                # the recipe's model (pinned in Catchup.pins)
    lm: str                                   # the LM read (the recipe's, or a stated deviation)
    lm_audit: str                             # the LM whose audited holdings stand for LM's (a subset of it, or itself)
    lm_tag: str                               # run-name tag of the LM
    record: str                               # the test set's read of record (reads_of_record.json)
    record_model: str                         # its model (reg.py diff record_model -> model)
    prefix: str                               # the run-name prefix of the test read (the record's)
    test: Inputs
    valin: Inputs
    blanks: tuple[str, ...]                   # stage 1's blank penalties (the recipe's among them)
    sigma: float                              # the test pair's training spread (paired_ci SIGMA_SEED)
    sigma_why: str
    rule6_test: float                         # rule 6 at |test read - record| above this
    val_standin: str                          # rehearse: the run that stands in for every val grid point
    diff_allow: str = ""                      # reg.py diff record_model -> model: the fields allowed to differ
    deviations: tuple[tuple[str, str], ...] = ()   # (recipe KEY, why): recipe.py check may list these as XX
    env_set: tuple[tuple[str, str], ...] = ()      # (VAR, value) set on every read of the row, over the recipe's env
    #                                                (a set's by_set entry included; stated in the spec)


@dataclass(frozen=True)
class Catchup:
    card: str
    tag: str                                  # run-name tag of the val grid (_diag_<tag>-<val>-...)
    question: str
    rows: tuple[Row, ...]
    betas: tuple[str, ...]                    # stage 1's betas (the recipe's among them)
    alphas: tuple[str, ...]                   # stage 2's alphas (beside the recipe's)
    pins: dict                                # {period: {"RECIPE_MODEL": ..., "RECIPE_READ_ENV": ..., ...}}
    sha1: dict                                # {path under the checkout: SHA-1}
    audits: tuple[tuple[str, str], ...]       # ((label, data-root path), ...): the leakage audits, in order
    apart_dir: str                            # the frozen report-apart lists (a benchmark stable name)
    record_apart: tuple[str, ...]             # benchmark stable names of the report-apart folders of the records
    #                                           (report_apart_i302, report_apart_i309, ...)
    set_pins: dict = field(default_factory=dict)  # {set: {VAR: value, or None for unset}}: a set's by_set entries
    rule6_val: float = .03                    # rule 6 at |val choice - recipe point| above this
    rule6_wrong_tablet: float = .05           # rule 6 at a wrong-tablet F1 within this of the read's own
    val_flags_reviewed: tuple[tuple[str, str], ...] = ()   # ((rule-6 flag text on val, the lead's finding after the
    #                                                         look), ...): a reviewed flag no longer stops the job
    requires: tuple[tuple[str, str], ...] = ()     # ((what, path under the checkout), ...)
    lm_checks: tuple[tuple[str, str], ...] = ()    # ((LM, its check JSON), ...): an LM built for this job is read only
    #                                                 when its check says ok and recorded the LM's SHA-1
    extra_env: dict = field(default_factory=dict)
    apart_adds: tuple[tuple[str, str], ...] = ()   # ((label, benchmark stable folder), ...): later audits' additions to
    #                                                the planned lists, <apart_name less .txt>.add.txt in each folder


def validate(cu: Catchup) -> list[str]:
    bad = []
    seen = set()
    for r in cu.rows:
        if r.code in seen:
            bad.append(f"{r.code}: two rows")
        seen.add(r.code)
        if r.period not in cu.pins:
            bad.append(f"{r.code}: period {r.period} has no pins")
            continue
        pin = cu.pins[r.period]
        rec = (pin["LM_ALPHA"], pin["LM_BETA"], pin["LM_BLANK"])
        if not any(_eq(b, rec[2]) for b in r.blanks):
            bad.append(f"{r.code}: the recipe's blank {rec[2]} is not in the grid {r.blanks}")
        if not any(_eq(b, rec[1]) for b in cu.betas):
            bad.append(f"{r.code}: the recipe's beta {rec[1]} is not in the grid {cu.betas}")
        if any(_eq(a, rec[0]) for a in cu.alphas):
            bad.append(f"{r.code}: stage 2's alphas {cu.alphas} hold the recipe's {rec[0]} (stage 1 reads it)")
        if pin["RECIPE_MODEL"] != f"data/models/{r.model}":
            bad.append(f"{r.code}: model {r.model}, the pinned recipe's {pin['RECIPE_MODEL']}")
        if r.lm != pin["LM_PATH"] and not any(k == "LM_PATH" for k, _ in r.deviations):
            bad.append(f"{r.code}: LM {r.lm} is not the recipe's {pin['LM_PATH']} and no deviation says why")
        for inp in (r.test, r.valin):
            if inp.faces_build and not inp.faces_dir:
                bad.append(f"{r.code}: {inp.source} builds a face set but names none (faces_dir)")
    # the rows' test and val reads are proposed as reads of record: never on a superseded set (IDEAS I-325)
    bad += RC.refusals(c for r in cu.rows for c in (r.code, r.val))
    return bad


def load(path: Path | str) -> Catchup | None:
    """CATCHUP from a spec file, None when the file defines none (a comparison spec); an invalid one stops."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{p}: no such spec file")
    mod = SP.exec_file(p, f"jobspec_{p.stem}")
    cu = getattr(mod, "CATCHUP", None)
    if cu is None:
        return None
    if not isinstance(cu, Catchup):
        raise ValueError(f"{p}: CATCHUP is not a Catchup(...)")
    bad = validate(cu)
    if bad:
        raise ValueError(f"{p}: invalid catch-up spec:\n  " + "\n  ".join(bad))
    return cu


# ---- decode points ---------------------------------------------------------------------------------------------------
def _eq(a: str, b: str) -> bool:
    return abs(float(a) - float(b)) < 1e-9


@dataclass(frozen=True)
class Point:
    alpha: str
    beta: str
    blank: str

    def same(self, o: Point) -> bool:
        return _eq(self.alpha, o.alpha) and _eq(self.beta, o.beta) and _eq(self.blank, o.blank)

    def tag(self) -> str:
        return f"a{self.alpha}-bt{self.beta}-bk{self.blank}"

    def env(self) -> dict:
        return {"LM_ALPHA": self.alpha, "LM_BETA": self.beta, "LM_BLANK": self.blank}


def recipe_point(cu: Catchup, row: Row) -> Point:
    p = cu.pins[row.period]
    return Point(p["LM_ALPHA"], p["LM_BETA"], p["LM_BLANK"])


def stage1(cu: Catchup, row: Row) -> list[Point]:
    """The recipe's alpha, every (blank, beta) of the grid; the recipe point is the recipe's own strings."""
    rp = recipe_point(cu, row)
    out = []
    for k in row.blanks:
        for b in cu.betas:
            pt = Point(rp.alpha, b, k)
            out.append(rp if pt.same(rp) else pt)
    return out


def stage2(cu: Catchup, choice: Point) -> list[Point]:
    return [Point(a, choice.beta, choice.blank) for a in cu.alphas]


def val_run(cu: Catchup, row: Row, pt: Point) -> str:
    return f"_diag_{cu.tag}-{row.val}-{pt.tag()}"


def test_run(row: Row, pt: Point, edges: tuple[str, ...] = ()) -> str:
    """The test read's run name; EDGES: the surfaces the read reads (edges.tag: -edgeL, -edgeLBT)."""
    from .. import edges as ED
    return f"{row.prefix}.{row.model}.detr-{row.lm_tag}-{pt.tag()}-up2" + (f"-{ED.tag(edges)}" if edges else "")


def _edges_version() -> str:
    from cuneiform.settings import feature_flags as FF
    return FF.BEHAVIOURS["edges"].version


def row_edges(row: Row | SimpleNamespace) -> tuple[str, ...]:
    """The edge surfaces the row's reads read (cuneiform.edges.TABLE, the behaviour's version: I-340)."""
    from cuneiform.settings import edge_versions as EDV
    from cuneiform.settings import feature_flags as FF
    return EDV.surfaces(row.period, FF.BEHAVIOURS["edges"].version)


# ---- the choice on val (pure) ----------------------------------------------------------------------------------------
def choose(points: list[Point], base: Point, counts: dict[Point, dict], drop: Collection[str] = frozenset()) -> tuple[
        Point, list[str]]:
    """The rule (stated in the spec before the run): the point of POINTS with the highest pooled sign F1 over the val
    set's tablets less DROP is the candidate (a tie, to 4 decimals, goes to BASE); it is chosen over BASE when its
    paired tablet-bootstrap 95% interval against BASE (sigma 0: one model, a read-time setting) lies wholly above 0;
    else BASE stays. Returns (the choice, one line per point)."""
    keep = lambda c: {p: v for p, v in c.items() if p not in drop}  # noqa: E731
    b = keep(counts[base])
    lines, best, best_key, best_d, best_half = [], base, None, 0.0, 0.0   # (best_d, best_half: read for a best not BASE)
    import numpy as np
    for pt in points:
        c = keep(counts[pt])
        if set(c) != set(b):
            raise ValueError(f"{pt.tag()} scored other tablets than {base.tag()} ({len(set(c) ^ set(b))} differ)")
        f = PO.sign_f1(np.array([c[p] for p in sorted(c)], float))
        _v, d, half = WP.gate(b, c, 0.0) if not pt.same(base) else ("", 0.0, 0.0)
        lines.append(f"{pt.tag()}: F1 {f:.4f}, {d:+.4f} [{d - half:+.4f}, {d + half:+.4f}] vs {base.tag()}")
        key = (round(f, 4), pt.same(base))
        if best_key is None or key > best_key:
            best, best_key, best_d, best_half = pt, key, d, half
    if not best.same(base) and best_d - best_half > 0:
        lines.append(f"chosen {best.tag()}: {best_d:+.4f}, interval wholly above 0")
        return best, lines
    why = "no point is better" if best.same(base) else f"{best.tag()}'s interval reaches 0 ({best_d - best_half:+.4f})"
    lines.append(f"chosen {base.tag()} (kept: {why})")
    return base, lines


# ---- report-apart lists ----------------------------------------------------------------------------------------------
def apart_name(code: str, model: str, lm_audit: str) -> str:
    return f"{code}.{model}.{Path(lm_audit).stem}.txt"


def apart_for(code: str, model: str, lm_audit: str, audits: list[tuple[str, dict]], models_dir: Path,
              lineage: bool) -> dict[str, list[str]]:
    """{tablet: [why]} of the tablets of CODE to report apart from a read with MODEL and the LM audited as LM_AUDIT (see
    the module docstring); LINEAGE adds the lineage guard's warned tablets (the test sets)."""
    ids = set(S.frozen()[code])
    lm = Path(lm_audit).name
    out: dict[str, list[str]] = defaultdict(list)
    for label, a in audits:
        for r in a["rows"]:
            if r["eval"] not in ids:
                continue
            via = ([f"lineage of {model}"] if model in r["models"] else []) + ([f"LM {lm}"] if lm in r["lms"] else [])
            if via:
                out[r["eval"]].append(f"{label}: {r['kind']} {r['other']} via {' and '.join(via)}")
    if lineage:
        h = E.lineage_hits(models_dir / model, sorted(ids))
        held = set().union(set(), *h["near"].values())
        nc = E.lineage_near_copies()
        mus = {i.split(":", 1)[1] for v in h["same_object"].values() for i in v if i.startswith("museum:")}
        tw = E.museum_twins()
        for t in sorted(E.read_ids(ids)):
            for o in sorted(nc.get(t, set()) & held):
                out[t].append(f"lineage guard (warned): near-copy {o} in the lineage of {model}")
            for o in sorted(tw.get(t, set()) & mus):
                out[t].append(f"lineage guard (warned): other record {o} (museum number) in the lineage of {model}")
    return {t: out[t] for t in sorted(out)}


def load_audits(cu: Catchup, data_root: Path) -> list[tuple[str, dict]]:
    out = []
    for label, rel in cu.audits:
        f = data_root / rel
        if not f.is_file():
            raise Stop(f"{f} missing: the leakage audit ({label}) the report-apart lists come from")
        out.append((label, json.loads(f.read_text(encoding="utf-8"))))
    return out


def added_apart(cu: Catchup, name: str, code: str) -> dict[str, list[str]]:
    """{tablet: [why]} that the folders of cu.apart_adds add to the planned list NAME of set CODE: each folder's
    <NAME less .txt>.add.txt, with the reasons its README.json gives ("reads": [{"file", "apart": {tablet: [{"other",
    "via", "evidence"}]}}]). A listed tablet outside CODE, or one without a reason, stops."""
    from cuneiform.paths import repo_files as BF
    out: dict[str, list[str]] = defaultdict(list)
    ids = set(S.frozen()[code])
    for label, folder in cu.apart_adds:
        d = BF.benchmark_path(folder, LIB_ROOT)
        f = d / name.replace(".txt", ".add.txt")
        if not f.is_file():
            continue
        readme = json.loads((d / "README.json").read_text(encoding="utf-8"))
        why = next((r["apart"] for r in readme["reads"] if r.get("file") == f.name), None)
        if why is None:
            raise Stop(f"{d / 'README.json'} gives no reasons for {f.name}")
        for t in f.read_text(encoding="utf-8").split():
            if t not in ids or not why.get(t):
                raise Stop(f"{f}: {t} is not in {code}, or {d / 'README.json'} gives no reason for it")
            out[t] += [f"{label}: {w.get('kind', 'possible twin')} {w['other']} via {' and '.join(w['via'])}"
                       for w in why[t]]
    return dict(out)


def planned_lists(cu: Catchup, data_root: Path, models_dir: Path) -> dict[str, dict]:
    """{file name: {"set", "model", "lm", "lm_audit", "class", "apart": {tablet: [why]}}} for every planned read."""
    audits = load_audits(cu, data_root)
    out = {}
    for r in cu.rows:
        for code, lineage in ((r.code, True), (r.val, False)):
            n = apart_name(code, r.model, r.lm_audit)
            ap = apart_for(code, r.model, r.lm_audit, audits, models_dir, lineage)
            for t, why in [*added_apart(cu, n, code).items(), *CL.read_apart(S.frozen()[code], models_dir / r.model,
                                                                              r.lm).items()]:
                ap[t] = ap.get(t, []) + why
            out[n] = {"set": code, "model": r.model, "lm": r.lm, "lm_audit": Path(r.lm_audit).name,
                      "role": "test" if lineage else "val", "apart": {t: ap[t] for t in sorted(ap)}}
    return out


def _safe(run: str) -> str:
    return re.sub(r"[^\w.,-]+", "_", run)


def record_apart(cu: Catchup | TestRead, run: str) -> set[str]:
    """The tablets the record folders (round 1, round 2) list for RUN."""
    from cuneiform.paths import repo_files as BF
    out = set()
    for name in cu.record_apart:
        f = BF.benchmark_path(name, LIB_ROOT) / f"{_safe(run)}.txt"
        if f.is_file():
            out |= set(f.read_text(encoding="utf-8").split())
    return out


def frozen_list(cu: Catchup | TestRead, name: str) -> set[str]:
    from cuneiform.paths import repo_files as BF
    f = BF.benchmark_path(cu.apart_dir, LIB_ROOT) / name
    if not f.is_file():
        raise Stop(f"{f} missing: freeze the report-apart lists first (cuneiform-catchup freeze SPEC)")
    return set(f.read_text(encoding="utf-8").split())


def freeze(cu: Catchup, data_root: Path, models_dir: Path, spec_path: str) -> Path:
    """Write the frozen report-apart lists and their README.json; an existing file with other content stops (frozen)."""
    from cuneiform.paths import repo_files as BF
    d = BF.benchmark_out(cu.apart_dir, LIB_ROOT)
    d.mkdir(parents=True, exist_ok=True)
    lists = planned_lists(cu, data_root, models_dir)
    for n, ent in lists.items():
        text = "".join(f"{t}\n" for t in ent["apart"])
        f = d / n
        if f.exists() and f.read_text(encoding="utf-8") != text:
            raise StaleArtifactError(reason="other tablets: it is frozen (write a new folder)", path=str(f), exists=True,
                                     text=f"{f} exists with other tablets: it is frozen (write a new folder)")
        f.write_text(text, encoding="utf-8", newline="\n")
    note = (f"Per planned read of {cu.card} (set, model, LM; {spec_path}), frozen before the run: the tablets the "
            "leakage audits of round 1 (I-302, data/derived/i302_audit.json) and round 2 (I-309, i309_audit.json) "
            "touch through the model's lineage or the LM (lm_audit: the LM whose audited holdings stand for the LM "
            "read, a superset of its texts), and for a test set also the tablets the lineage guard warns about (near-"
            "copies in every list up to the newest, other records by museum number; evalsets.lineage_problem)"
            + "".join(f", plus {lab} (benchmark/{folder}: its <list>.add.txt files)" for lab, folder in cu.apart_adds)
            + ". The job reports each row with the union of its file and the read of record's files in "
            + ", ".join(cu.record_apart) + ", on both sides of the pair (src/cuneiform/jobs/catchup.py).")
    (d / "README.json").write_text(json.dumps({"note": note, "reads": lists}, indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8", newline="\n")
    return d


# ---- the steps -------------------------------------------------------------------------------------------------------
def _sha1(f: Path) -> str:
    h = hashlib.sha1()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def env_values(rec: dict, period: str, code: str | None) -> dict[str, str]:
    """`recipe.py env PERIOD read --set CODE` as {VAR: value}: the assignments, RECIPE_READ_ENV as printed."""
    out = {}
    for ln in RP.env_lines(rec, period, "read", code):
        if ln.startswith(("#", "unset ")):
            continue
        k, v = ln.split("=", 1)
        v = v.split("  #", 1)[0]
        out[k] = shlex.split(v)[0] if v else ""
    return out


def read_env(rec: dict, cu: Catchup | None, row: Row | SimpleNamespace, code: str, inp: Inputs, pt: Point) -> tuple[dict, tuple]:
    """The recipe's read env for CODE, the row's LM, the point's decode, the set's inputs; RESUME=1."""
    line = env_values(rec, row.period, code)["RECIPE_READ_ENV"]
    toks = shlex.split(line)
    env, unset, i = {}, [], 0
    while i < len(toks):
        if toks[i] == "-u":
            unset.append(toks[i + 1]); i += 2
        else:
            k, v = toks[i].split("=", 1); env[k] = v; i += 1
    env["LM_PATH"] = row.lm
    env.update(pt.env())
    for k, v in row.env_set:
        env[k] = v
        unset = [u for u in unset if u != k]
    env["DETR_DIR"] = inp.detr_dir
    if inp.faces_dir:
        env["FACES_DIR"] = inp.faces_dir
    else:
        unset.append("LIVE_CROP")                    # the live cut v0, as the rows' records
    ed = S.edges_env(code, inp.faces_dir)           # the edge read (I-340): saved crops read their edge set
    env.update(ed)
    if not ed:
        unset.append("EDGES_DIR")
    env["RESUME"] = "1"
    return env, tuple(dict.fromkeys(unset))


def check_recipe(ctx: Ctx, cu: Catchup, rec: dict) -> None:
    ctx.head("the recipe, as pinned when the job was written")
    for per, pin in cu.pins.items():
        codes = [c for r in cu.rows if r.period == per for c in (r.code, r.val)]
        for c in codes:
            got = env_values(rec, per, c)
            for k, want in {**pin, **cu.set_pins.get(c, {})}.items():
                if got.get(k) != want and not GP.parse_moved_on(k, got.get(k), want):   # I-400: held below
                    ctx.stop(f"recipe {per} ({c}): {k} is {got.get(k)!r}, pinned {want!r}: the recipe changed since "
                             "this job was written (I-079 may have moved a model of record); re-check the job before "
                             "queueing it (rule 4)")
        ctx.say(f"{per}: as pinned ({pin['RECIPE_MODEL']}; {pin['RECIPE_READ_ENV']})")
        GP.holds(ctx, pin.get("RECIPE_GOLD_PARSE"), list(dict.fromkeys(codes)), f"{per}: the pinned recipe")


def check_inputs(ctx: Ctx, cu: Catchup, rec: dict) -> None:
    ctx.head("models, LMs, reads of record, sets and inputs")
    for rel, want in cu.sha1.items():
        f = ctx.path(rel)                       # a recorded path wherever it sits (a job file, a run: I-369)
        if ctx.check(f.is_file(), f"{rel} missing"):
            got = _sha1(f)
            ctx.check(got == want, f"{rel}: SHA-1 {got}, pinned {want}")
    for what, rel in cu.requires:
        ctx.check(ctx.path(rel).exists(), f"{rel} missing: {what}")
    for lm, cj in cu.lm_checks:
        f, c = ctx.path(lm), ctx.path(cj)
        if ctx.check(f.is_file() and c.is_file(), f"{lm} or {cj} missing: build and check it first (the spec says how)"):
            chk = json.loads(c.read_text(encoding="utf-8"))
            ctx.check(chk.get("ok") is True, f"{cj}: the LM's checks did not pass: {chk.get('problems')}")
            ctx.check(chk.get("sha1") == _sha1(f), f"{lm}: its SHA-1 is not the one {cj} recorded")
            ctx.say(f"{lm}: checked ({cj}: {chk.get('summary', '')})")
    fr = S.frozen()
    for r in cu.rows:
        st, msg = S.model_done_mod().status(ctx.models() / r.model)
        ctx.check(st == 0, msg)
        ctx.run(["scripts/docs/reg.py", "records", "--check", r.code, r.record, "--why", ""],
                what=f"reg.py records --check {r.code} {r.record}")
        for code, inp in ((r.code, r.test), (r.val, r.valin)):
            src = ctx.run_dir(inp.source)
            make = (f": make it with python -m cuneiform.forward_versions prepare {code} (a forward version of "
                    f"{E.forward_root(code)}: I-275, I-325)" if code in E.FORWARD_OF else "")
            if ctx.check(src.is_dir(), f"runs/{inp.source} missing{make}"):
                got = set(RU.run_tablets(src))      # tablet folders and predictions (IDEAS I-312: either layout)
                ctx.check(got == set(fr[code]), f"runs/{inp.source} holds {len(got)} tablets, {code} "
                                                 f"{len(fr[code])} ({len(got ^ set(fr[code]))} differ)")
            built = inp.faces_build
            for d in [None if built else inp.faces_dir, *inp.redetect]:
                if d:
                    ctx.check((ctx.root / d).is_dir(), f"{d} missing ({code})")
            S.edges_inputs(ctx, code, inp.faces_dir, built=built)
            if inp.faces_dir and not built:
                ctx.check((ctx.root / inp.faces_dir / "faces.json").is_file(), f"{inp.faces_dir}/faces.json missing")
            elif built:
                ctx.say(f"{inp.faces_dir}: built by the job (build_crops.py, under the view filter) when missing")


def check_guards(ctx: Ctx, cu: Catchup, rec: dict) -> None:
    """The reader's own guards, in process, before the GPU: the LM guard (the recipe's near-copy and same-object
    versions) and the lineage guard (unknown lineage not allowed) on every set read."""
    ctx.head("the LM guard and the lineage guard on every set read")
    from cuneiform.reader import decode as D
    fr = S.frozen()
    lms = {}
    for r in cu.rows:
        f = ctx.root / r.lm
        if not ctx.check(f.is_file(), f"{r.lm} missing ({r.code}): build it first (the spec says how)"):
            continue
        lm = lms.get(r.lm) or D.SignLM.load(str(f))
        lms[r.lm] = lm
        for code, inp in ((r.code, r.test), (r.val, r.valin)):
            vals, _unset = read_env(rec, cu, r, code, inp, recipe_point(cu, r))    # the read's own guard settings
            try:
                why, how = E.lm_read_problem(lm, fr[code], str(f), near_copies=vals.get("NEAR_COPIES"),
                                             same_object=vals.get("LM_SAME_OBJECT"))
            except ValueError as e:
                why, how = str(e), ""
            ctx.check(why is None, f"{r.lm} on {code}: {why}")
            if why is None:
                ctx.say(f"{Path(r.lm).name} on {code}: passes ({how})")
            lw = E.lineage_problem(ctx.models() / r.model, fr[code], unknown_ok=False)
            ctx.check(lw is None, f"{r.model} on {code}: {lw}")


def check_apart(ctx: Ctx, cu: Catchup) -> None:
    ctx.head("the report-apart lists (frozen) against a recomputation from the audits")
    try:
        lists = planned_lists(cu, E.data_dir(), ctx.models())
    except Stop as e:
        ctx.stop(str(e))
        return
    for n, ent in lists.items():
        try:
            fz = frozen_list(cu, n)
        except Stop as e:
            ctx.stop(str(e))
            continue
        now = set(ent["apart"])
        ctx.check(fz == now, f"{n}: frozen {sorted(fz)}, recomputed {sorted(now)}: an audit or a guard changed "
                             "since the lists were frozen; re-freeze them (a new folder) and re-check the job")
        ctx.say(f"{n}: {len(fz)} tablet(s) {' '.join(sorted(fz)) or '-'}")


def prepare(ctx: Ctx, cu: Catchup) -> None:
    """CPU: the sparse faces re-detected (the detector, on the recipe's REDETECT_DEVICE), the edge-strip sets and the envelope
    inputs (steps.envelope_inputs: none for a set with no envelope candidate), each only when missing."""
    ctx.head("CPU: sparse re-detection, crop and edge sets, and envelope inputs, where missing")
    for r in cu.rows:
        for code, inp in ((r.code, r.test), (r.val, r.valin)):
            S.envelope_inputs(ctx, code, inp.source)
        for code, inp in ((r.code, r.test), (r.val, r.valin)):
            if (ctx.root / inp.detr_dir / "redetect.json").is_file():
                base = json.loads((ctx.root / inp.detr_dir / "redetect.json").read_text(encoding="utf-8")).get("base_dir")
                ctx.check(base == inp.redetect[1], f"{inp.detr_dir}: re-detected from {base}, not {inp.redetect[1]}")
                ctx.say(f"{inp.detr_dir}: exists (from {base})")
                DT.check_backend(ctx, inp.detr_dir)
                continue
            crops, plain = inp.redetect
            nin, nout = len(list((ctx.root / crops).glob("*.jpg"))), len(list((ctx.root / plain).glob("*.json")))
            ctx.check(nin > 0 and nout >= nin, f"{plain}: {nout} box files for {nin} crops (the detector did not finish)")
            ctx.check(inp.detr_dir == f"{plain}_up2", f"{inp.detr_dir} is not {plain}_up2 (sparse_redetect's output)")
            DT.redetect(ctx, [crops, plain], inp.detr_dir, f"sparse_redetect {code}")
            if ctx.live:
                ctx.check((ctx.root / inp.detr_dir / "redetect.json").is_file(),
                          f"{inp.detr_dir}/redetect.json missing: the merge did not finish")
        for _code, inp in ((r.code, r.test), (r.val, r.valin)):
            if not inp.faces_build or inp.faces_dir is None or (ctx.root / inp.faces_dir / "faces.json").is_file():
                continue                                    # (faces_build has a faces_dir: validate)
            faces = inp.faces_dir.removeprefix("data/ext/detr_in/")
            ctx.check(inp.faces_dir == f"data/ext/detr_in/{faces}", f"{inp.faces_dir}: not under data/ext/detr_in")
            ctx.run([*S.BUILD_CROPS, inp.source, faces],      # under the view filter (I-338)
                    {"PHOTOS": "data/img", "QUALITY": "95", "COMPARE": inp.redetect[0]},
                    writes=f"{inp.faces_dir} and its edge set {inp.faces_dir}_edges (build_crops.py: the view "
                           "filter's faces and the strips around their obverse)", what=f"build_crops {faces}")


def _summary(ctx: Ctx, run: str) -> dict | None:
    f = ctx.run_dir(run) / "summary.json"
    return ODF.RunSummary.read(f).as_dict() if f.is_file() else None


def _done(ctx: Ctx, run: str, model: str, env: dict) -> bool:
    """RUN is read with MODEL and ENV's decode and LM, and scored under the current gold parse."""
    cf, sm = ctx.run_dir(run) / "config.json", _summary(ctx, run)
    if sm is None or not cf.is_file():
        return False
    cfg = json.loads(cf.read_text(encoding="utf-8"))
    ce = cfg.get("env", {})
    return (cfg.get("model") == f"data/models/{model}" and sm.get("gold_parse") == A.GOLD_PARSE
            and all(ce.get(k) == env[k] for k in ("LM_PATH", "LM_ALPHA", "LM_BETA", "LM_BLANK", "DETR_DIR")))


def read(ctx: Ctx, cu: Catchup, rec: dict, row: Row, code: str, inp: Inputs, run: str, pt: Point,
         standin: str) -> str:
    """One read (face_infer, RESUME=1) and its score; returns the run whose numbers are used (the stand-in when
    rehearsing)."""
    env, unset = read_env(rec, cu, row, code, inp, pt)
    env.update(S.envelope_env(ctx.runs(), inp.source, code))    # the envelope read (I-329; always on, I-338)
    if _done(ctx, run, row.model, env):
        ctx.say(f"{run}: read and scored: resumed (not re-read)")
    else:
        ctx.run([*FACE_INFER, f"data/models/{row.model}", inp.source, run], env, unset,
                writes=f"runs/{run} (a GPU read)", what=f"face_infer {run}")
        ctx.run(["-c", "import sys; sys.path.insert(0, 'src'); from cuneiform import runs; runs.score_run(sys.argv[1])",
                 run], writes=f"runs/{run}/summary.json", what=f"score {run}")
    if ctx.mode == "rehearse":
        ctx.say(f"stand-in for {run}: {standin}")
        return standin
    return run


def check_run(ctx: Ctx, cu: Catchup | None, row: Row | SimpleNamespace, code: str, inp: Inputs, run: str, standin: bool) -> list[str]:
    """The run read what the job asked: model, device, crop route, sparse re-detection, edges, gold parse and revision,
    every tablet of the set. Returns the rule-6 note on tablets at F1 0."""
    from .. import runs as RU
    say = ctx.standin if standin else ctx.stop
    sm = _summary(ctx, run)
    if not ctx.check(sm is not None, f"runs/{run}/summary.json missing: not scored") or sm is None:   # (ty)
        return []
    cfg = CS.check_in_job(ctx, say, run, OD.RunConfig.read(ctx.run_dir(run) / "config.json").as_dict())   # I-393
    if cfg.get("model") != f"data/models/{row.model}":
        say(f"{run}: model {cfg.get('model')}, not data/models/{row.model}")
    if cfg.get("device") != "cuda":
        say(f"{run}: read on {cfg.get('device')}, not cuda")
    if (cfg.get("detr_inputs") or {}).get("sparse_redetect") is not True:
        say(f"{run}: the sparse faces were not re-detected")
    cr = cfg.get("crop_route")
    route = cr.get("route") if isinstance(cr, dict) else ("saved" if cfg.get("env", {}).get("FACES_DIR") else "live")
    if route != inp.route:
        say(f"{run}: crop route {route}, the row's {inp.route}")
    want = list(row_edges(row))                       # the edge read (I-340): the period's row of edges.TABLE
    got = (cfg.get("edges") or {}).get("surfaces")
    stamped = ((cfg.get("pipeline") or {}).get("behaviour") or {}).get("edges")
    from cuneiform.settings import edge_versions as EDV
    if not (stamped == _edges_version() or EDV.same_reading(row.period, stamped, _edges_version(), code)) or got != want:
        say(f"{run}: edges {((cfg.get('pipeline') or {}).get('behaviour') or {}).get('edges')} read "
            f"{got}, edges {_edges_version()} reads {want} on {row.period}")
    if sm.get("gold_parse") != A.GOLD_PARSE:
        say(f"{run}: gold parse {sm.get('gold_parse')}, the code's {A.GOLD_PARSE}")
    if RU.summary_gold_revision(sm) != RU.GOLD_REVISION:
        say(f"{run}: gold revision {RU.summary_gold_revision(sm)}, the code's {RU.GOLD_REVISION}")
    pt = sm["sign"]["per_tablet"]
    cov = sm.get("coverage", {})
    ids = set(S.frozen()[code])
    base = E.forward_root(code) if code in E.FORWARD_OF else None   # a chain's base set holds every earlier version
    if standin and base and ids < set(pt) <= set(S.frozen()[base]):   # a forward version's base read stands in
        say(f"{run}: scored {len(pt)} tablets, {code} has {len(ids)}: the stand-in reads its base "
            + " -> ".join(E.forward_chain(code)[1:]))
    elif not set(pt) <= ids or len(pt) + cov.get("n_no_gold", 0) != len(ids) or cov.get("n_missing", 0):
        ctx.stop(f"{run}: scored {len(pt)} tablets (+{cov.get('n_no_gold', 0)} without gold) of {code}'s {len(ids)}")
    zero = sorted(p for p, v in pt.items() if v.get("f1", 0) == 0)
    g = sm["sign"]
    ctx.say(f"{run}: P {g['precision']:.4f} R {g['recall']:.4f} F1 {g['f1']:.4f} ({len(pt)} tablets); at F1 0: "
            + (" ".join(zero) or "none"))
    return zero


def zero_new(ctx: Ctx, base: str, run: str) -> list[str]:
    a, b = _summary(ctx, base), _summary(ctx, run)
    if a is None or b is None:
        return []
    pa, pb = a["sign"]["per_tablet"], b["sign"]["per_tablet"]
    return sorted(p for p, v in pb.items() if v.get("f1", 0) == 0 and pa.get(p, {}).get("f1", 0) > 0)


def wrong_tablet(ctx: Ctx, run: str) -> tuple[float, float] | None:
    key = (str(ctx.root), run)
    if ctx.mode == "rehearse" and not ctx.slow:
        ctx.say(f"wrong-tablet control of {run}: skipped (--quick)")
        return None
    if key in S._WRONG:
        return S._WRONG[key]
    rc, text = ctx.run(["-m", "cuneiform.wrong_tablet", run], capture=True, what=f"mismatch_control {run}")
    if rc is None:
        return None
    m = WRONG_TABLET.search(text)
    if not ctx.check(m is not None, f"mismatch_control {run} printed no conf>=0.0 line") or m is None:   # (ty)
        return None
    S._WRONG[key] = (float(m.group(3)), float(m.group(7)))
    return S._WRONG[key]


def counts(ctx: Ctx, run: str) -> dict:
    return SCC.sign_counts(run, str(ctx.runs()))


def val_stage(ctx: Ctx, cu: Catchup, rec: dict, row: Row) -> tuple[Point, dict]:
    """Stage 1 and stage 2 on ROW's val set; returns (the choice, its record for the verdict)."""
    rp = recipe_point(cu, row)
    drop = frozen_list(cu, apart_name(row.val, row.model, row.lm_audit)) if ctx.mode != "plan" else set()
    ctx.head(f"{row.val} (for {row.code}): stage 1, (blank, beta) at alpha {rp.alpha}")
    used = {}
    for pt in stage1(cu, row):
        used[pt] = read(ctx, cu, rec, row, row.val, row.valin, val_run(cu, row, pt), pt, row.val_standin)
    if ctx.mode == "plan":
        c1, lines = rp, []
    else:
        c1, lines = choose(list(used), rp, {p: counts(ctx, r) for p, r in used.items()}, drop)
        for ln in lines:
            ctx.say("  " + ln)
    ctx.head(f"{row.val}: stage 2, alpha at {c1.tag()}")
    used2 = {c1: used[c1]}
    for pt in stage2(cu, c1):
        used2[pt] = read(ctx, cu, rec, row, row.val, row.valin, val_run(cu, row, pt), pt, row.val_standin)
    if ctx.mode == "plan":
        wrong_tablet(ctx, used[rp])              # the choice's control too, when it differs (decided at run time)
        return rp, {}
    c2, lines2 = choose(list(used2), c1, {p: counts(ctx, r) for p, r in used2.items()}, drop)
    for ln in lines2:
        ctx.say("  " + ln)
    out = {"val": row.val, "recipe_point": asdict(rp), "stage1_choice": asdict(c1), "choice": asdict(c2),
           "excluded": sorted(drop), "stage1": lines, "stage2": lines2, "flags": []}
    for pt, run in (("recipe", used[rp]), ("choice", used2[c2] if c2 in used2 else used[c2])):
        check_run(ctx, cu, row, row.val, row.valin, run, standin=ctx.mode == "rehearse")
        wt = wrong_tablet(ctx, run)
        out[f"wrong_tablet_{pt}"] = wt
        if wt and wt[1] >= wt[0] - cu.rule6_wrong_tablet:
            out["flags"].append(f"{run}: wrong-tablet F1 {wt[1]:.3f} within {cu.rule6_wrong_tablet} of {wt[0]:.3f}")
    if not c2.same(rp):
        ch = used2.get(c2) or used[c2]
        _v, d, _h = WP.gate({p: v for p, v in counts(ctx, used[rp]).items() if p not in drop},
                            {p: v for p, v in counts(ctx, ch).items() if p not in drop}, 0.0)
        if abs(d) > cu.rule6_val:
            out["flags"].append(f"{row.val}: the choice moves F1 by {d:+.4f} (> {cu.rule6_val})")
        z = zero_new(ctx, used[rp], ch)
        if z:
            out["flags"].append(f"{ch}: {len(z)} tablet(s) newly at F1 0: {' '.join(z[:8])}")
    out["runs"] = {"recipe": used[rp], "choice": used2.get(c2) or used[c2]}
    return c2, out


def recipe_check(ctx: Ctx, row: Row | SimpleNamespace, run: str, moved: list[str], standin: bool) -> None:
    rc, text = ctx.run(["scripts/docs/recipe.py", "check", run, "--set", row.code], capture=True, check=False,
                       what=f"recipe.py check {run}")
    if rc is None:
        return
    allowed = {k for k, _ in row.deviations} | set(moved)
    bad = sorted(set(XX_LINE.findall(text)) - allowed)
    if bad:
        (ctx.standin if standin else ctx.stop)(f"{run}: recipe.py check lists deviations beyond the stated ones: {bad}")


def test_stage(ctx: Ctx, cu: Catchup, rec: dict, row: Row, pt: Point, valrec: dict) -> dict:
    run = test_run(row, pt, row_edges(row))
    ctx.head(f"{row.code}: the ONE read, {run}")
    use = read(ctx, cu, rec, row, row.code, row.test, run, pt, row.record)
    standin = ctx.mode == "rehearse"
    out = {"row": row.code, "run": run, "record": row.record, "decode": asdict(pt), "val": valrec, "flags": []}
    if ctx.mode == "plan":
        wrong_tablet(ctx, use)
    else:
        check_run(ctx, cu, row, row.code, row.test, use, standin)
        z = zero_new(ctx, row.record, use)
        if z:
            out["flags"].append(f"{use}: {len(z)} tablet(s) at F1 0 that the record reads above 0: {' '.join(z[:8])}")
        wt = wrong_tablet(ctx, use)
        out["wrong_tablet"] = wt
        if wt and wt[1] >= wt[0] - cu.rule6_wrong_tablet:
            out["flags"].append(f"{use}: wrong-tablet F1 {wt[1]:.3f} within {cu.rule6_wrong_tablet} of {wt[0]:.3f}")
    rp = recipe_point(cu, row)
    moved = [k for k, a, b in (("LM_ALPHA", pt.alpha, rp.alpha), ("LM_BETA", pt.beta, rp.beta),
                               ("LM_BLANK", pt.blank, rp.blank)) if not _eq(a, b)]
    recipe_check(ctx, row, use, moved, standin)
    ctx.run(["scripts/docs/reg.py", "diff", row.record_model, row.model, *(["--allow", row.diff_allow]
                                                                          if row.diff_allow else [])],
            what=f"reg.py diff {row.record_model} {row.model} (beyond --allow {row.diff_allow or '-'})")
    apart = set() if ctx.mode == "plan" else (record_apart(cu, row.record)
                                              | frozen_list(cu, apart_name(row.code, row.model, row.lm_audit)))
    af = ctx.root / "logs" / f"{ctx.job}.apart.{row.code}.txt"
    if ctx.mode != "plan":
        af.parent.mkdir(parents=True, exist_ok=True)
        af.write_text("".join(f"{t}\n" for t in sorted(apart)), encoding="utf-8", newline="\n")
    out["apart"] = sorted(apart)
    env = {"SIGMA_SEED": str(row.sigma), "ALLOW_DETR_DIFF": "1"}
    ctx.say(f"== {row.code}: the read of record -> the recipe read (sigma {row.sigma}: {row.sigma_why}; "
            "ALLOW_DETR_DIFF=1: the record read the plain detector output, the recipe re-detects sparse faces)")
    ctx.run(["scripts/metrics/paired_ci.py", row.record, use], env, what=f"paired_ci {row.record} {use}")
    ctx.say(f"== {row.code}: the same, without the {len(apart)} report-apart tablet(s) (both sides)")
    ctx.run(["scripts/metrics/paired_ci.py", row.record, use], {**env, "EXCLUDE": str(af.resolve())},
            what=f"paired_ci {row.record} {use} (apart)")
    if ctx.mode == "plan":
        return out
    ca, cb = counts(ctx, row.record), counts(ctx, use)
    out["ci"] = {}
    for lab, drop in (("all", set()), ("without_apart", apart)):
        a = {p: v for p, v in ca.items() if p not in drop}
        b = {p: v for p, v in cb.items() if p not in drop}
        try:
            _v, d, half = WP.gate(a, b, row.sigma)
        except ValueError as e:
            ctx.stop(f"{use} - {row.record}: {e}")
            return out
        out["ci"][lab] = {"d": round(d, 4), "lo": round(d - half, 4), "hi": round(d + half, 4), "n": len(a)}
    al, wo = out["ci"]["all"], out["ci"]["without_apart"]
    if abs(al["d"]) > row.rule6_test:
        out["flags"].append(f"{row.code}: {al['d']:+.4f} against the record (> {row.rule6_test})")
    for lab, r in (("record", row.record), ("read", use)):
        g = ODF.RunSummary.read(ctx.run_dir(r) / "summary.json").as_dict()["sign"]
        out[lab + "_prf"] = [round(g["precision"], 4), round(g["recall"], 4), round(g["f1"], 4)]
    out["outcome"] = "GAIN" if al["lo"] > 0 else "LOSS" if al["hi"] < 0 else "WITHIN"
    ctx.say(f"  {row.code}: {out['outcome']} {al['d']:+.4f} [{al['lo']:+.4f}, {al['hi']:+.4f}] against the record "
            f"(n {al['n']}); without the {len(apart)} report-apart tablet(s) {wo['d']:+.4f} [{wo['lo']:+.4f}, "
            f"{wo['hi']:+.4f}] (n {wo['n']})")
    return out


# ---- the flow --------------------------------------------------------------------------------------------------------
def header(ctx: Ctx, cu: Catchup, path: str) -> None:
    ctx.say(f"job {ctx.job} ({ctx.mode}): {cu.card}, {cu.question}")
    ctx.say(f"spec {path}; checkout {ctx.root}")
    for r in cu.rows:
        rp = recipe_point(cu, r)
        ctx.say(f"row {r.code}: {r.model} + {Path(r.lm).name}, decode chosen on {r.val} (recipe point {rp.tag()}; "
                f"stage 1 blank {'/'.join(r.blanks)} x beta {'/'.join(cu.betas)}, stage 2 alpha "
                f"{'/'.join(cu.alphas)}); record {r.record}; crops {r.test.route}; sigma {r.sigma}")
        for k, why in r.deviations:
            ctx.say(f"  deviation {k}: {why}")


def verdict(cu: Catchup, rows: list[dict]) -> tuple[str, str]:
    """(VERDICT, line): ROWS MOVE when no rule-6 flag; UNDECIDED otherwise (rule 6 first)."""
    flags = [f for r in rows for f in r["flags"] + (r.get("val") or {}).get("flags", [])]
    parts = [f"{r['row']} {r['outcome']} {r['ci']['all']['d']:+.4f} [{r['ci']['all']['lo']:+.4f}, "
             f"{r['ci']['all']['hi']:+.4f}]" for r in rows]
    v = "UNDECIDED (rule 6: open the tablets and inputs first)" if flags else "ROWS MOVE (after the rule-7 review)"
    return v, f"VERDICT {cu.card}: {v}: " + "; ".join(parts)


def proposals(cu: Catchup, rows: list[dict]) -> dict:
    """The reads_of_record.json entries and the recipe by_set entries the lead commits with the finding."""
    rec, by_set = {}, {}
    for out in rows:
        r = next(x for x in cu.rows if x.code == out["row"])
        rp, ch = recipe_point(cu, r), Point(**out["decode"])
        rec[r.code] = {"run": out["run"], "model": r.model, "lm": r.lm, "role": "headline",
                       "decode": f"the current recipe ({r.period}), decode {ch.tag()} chosen on {r.val} ({cu.card})",
                       "since": "<the write-up date>", "finding": "<the write-up's section>",
                       "report_apart": out["apart"]}
        vr = (out.get("val") or {}).get("runs", {}).get("choice")
        if vr:
            rec[r.val] = {"run": vr, "model": r.model, "lm": r.lm, "role": "val",
                          "decode": f"decode {ch.tag()} ({cu.card} val stage)", "since": "<the write-up date>",
                          "finding": "<the write-up's section>"}
        moved = {k: v for k, v, w in (("LM_ALPHA", ch.alpha, rp.alpha), ("LM_BETA", ch.beta, rp.beta),
                                      ("LM_BLANK", ch.blank, rp.blank)) if not _eq(v, w)}
        if moved:
            by_set[r.code] = by_set[r.val] = moved
    rec, refused = RC.split_proposals(rec)          # a set superseded while the job ran (IDEAS I-325)
    return {"reads_of_record": rec, "recipe_by_set": by_set, **({"refused": refused} if refused else {})}


def run(cu: Catchup, ctx: Ctx, path: str) -> dict | None:
    header(ctx, cu, path)
    rec = ctx.recipe()                # the recipe travels with the code; a finished job's, its own (I-506)
    check_recipe(ctx, cu, rec)
    check_inputs(ctx, cu, rec)
    check_guards(ctx, cu, rec)
    check_apart(ctx, cu)
    if ctx.stops and ctx.mode == "run":
        raise Stop("; ".join(ctx.stops))
    prepare(ctx, cu)
    choices, vals = {}, {}
    for r in cu.rows:
        choices[r.code], vals[r.code] = val_stage(ctx, cu, rec, r)
    reviewed = dict(cu.val_flags_reviewed)
    for f in [f for v in vals.values() for f in v.get("flags", []) if f in reviewed]:
        ctx.say(f"rule 6 on val, reviewed: {f}: {reviewed[f]}")
    flags = [f for v in vals.values() for f in v.get("flags", []) if f not in reviewed]
    if flags and ctx.mode == "run":
        raise Stop("rule 6 on val, before any test read: " + "; ".join(flags) + ". Open the tablets and inputs; a "
                   "relaunch resumes the val reads and stops here again until the spec's val_flags_reviewed states "
                   "each flag with the finding of the look")
    for f in flags:
        ctx.say(f"(rehearsal) rule 6 on val: {f}")
    rows = [test_stage(ctx, cu, rec, r, choices[r.code], vals[r.code]) for r in cu.rows]
    if ctx.mode == "plan":
        ctx.run(["scripts/studies/face_swap_check.py", "reads", *[o["run"] for o in rows]], what="face_swap_check")
        return None
    if ctx.mode == "rehearse":
        if any("ci" not in o for o in rows):
            ctx.stop("a comparison gave no numbers")
            return None
        ctx.say(f"REHEARSAL (stand-ins: this tests the pipeline, it is no result): {verdict(cu, rows)[1]}")
        return {"rows": rows}
    ctx.head("the swap check over every test read")
    ctx.run(["scripts/studies/face_swap_check.py", "reads", *[o["run"] for o in rows]], what="face_swap_check")
    v, line = verdict(cu, rows)
    ctx.head("verdict")
    for o in rows:
        ctx.say(f"{o['row']}: {o['run']} P/R/F1 {o['read_prf']} against the record {o['record_prf']}; "
                f"{o['outcome']}; apart {len(o['apart'])}: {' '.join(o['apart']) or '-'}; flags: "
                + ("; ".join(o["flags"] + o["val"].get("flags", [])) or "none"))
    ctx.say(line)
    out = {"card": cu.card, "job": ctx.job, "spec": path, "verdict": v, "line": line, "rows": rows,
           "rows_read": [r.code for r in cu.rows], "rows_held": list(HELD.get(ctx.job, ())),
           "rows_env": os.environ.get(ROWS_ENV),
           "proposals": proposals(cu, rows), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    if out["proposals"].get("refused"):
        ctx.say("refused proposals (a superseded set): " + "; ".join(out["proposals"]["refused"].values()))
    try:
        out["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ctx.root, capture_output=True, text=True,
                                       check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out["commit"] = None
    f = ctx.root / "logs" / f"{ctx.job}.verdict.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    OD.LibraryVerdict.write(f, out)
    ctx.say(f"verdict written: logs/{f.name}; the proposed reads_of_record.json and recipe by_set entries are in it "
            "(the job edits no tracked file)")
    return out


ROWS_ENV = "ROWS"
HELD: dict[str, tuple[str, ...]] = {}         # job -> the rows ROWS held (recorded in the verdict)


def select_rows(cu: Catchup, spec: str | None) -> tuple[Catchup, tuple[str, ...]]:
    """(the Catchup with only the rows ROWS names, the held rows' codes). ROWS (no default: rule 4) is a comma list of
    row codes, periods (ur3 selects ur3-t150) or "all"; a name that selects no row stops. The held rows are not read,
    not checked and not proposed."""
    if not spec or not spec.strip():
        raise Stop(f"{ROWS_ENV} is not set: name the rows this run reads (a row code, a period, or all; rows: "
                   + ", ".join(f"{r.code} ({r.period})" for r in cu.rows) + ")")
    want = [w.strip() for w in spec.split(",") if w.strip()]
    keep = []
    for w in want:
        hit = [r for r in cu.rows if w in ("all", r.code, r.period)]
        if not hit:
            raise Stop(f"{ROWS_ENV}={spec}: {w!r} names no row of {cu.card}")
        keep += [r for r in hit if r not in keep]
    rows = tuple(r for r in cu.rows if r in keep)
    return dataclasses.replace(cu, rows=rows), tuple(r.code for r in cu.rows if r not in keep)


def main_run(cu: Catchup, ctx: Ctx, path: str) -> int:
    from .job import rehearse_report
    try:
        cu, held = select_rows(cu, os.environ.get(ROWS_ENV))
        ctx.say(f"{ROWS_ENV}={os.environ.get(ROWS_ENV)}: rows read {', '.join(r.code for r in cu.rows)}; held (not read, "
                f"not checked, their test sets stay unread) {', '.join(held) or '-'}")
        HELD[ctx.job] = held
        out = run(cu, ctx, path)
    except Stop as e:
        ctx.say(f"STOP: {e}")
        return 1
    if ctx.mode == "rehearse":
        return rehearse_report(ctx)
    if ctx.mode == "plan":
        for c in ctx.cmds:
            ctx.say(f"PLAN {c.key()}")
        ctx.say(f"PLAN: {len(ctx.cmds)} commands; the test reads are shown at the recipe point (the val stages choose "
                "the decode at run time)")
        return int(bool(ctx.stops))
    if out is None:
        return 1
    ctx.say("JOB_DONE")
    return 0


def use_checkout_snapshots(root: Path) -> None:
    """Read the data files that corpus, atf and http hold paths to (the CDLI snapshots, their caches, the ATF events,
    the OSL sign list, the HTTP cache) under the data root, which the callers have checked is ROOT/data, the data of
    the checkout the commands run in (--checkout from a worktree). Since IDEAS I-326 those modules take the data root
    at import, so this only re-points them when something pointed them elsewhere."""
    from .. import rootswitch as RS
    if E.data_dir().resolve() != (root / "data").resolve():
        raise ConfigError(reason=f"the data root is {E.data_dir()} (CUNEIFORM_DATA), not {root / 'data'}",
                          setting="CUNEIFORM_DATA")
    RS.use_data_root()


def main(argv: list[str] | None = None) -> int:
    """cuneiform-catchup freeze SPEC [--checkout DIR]: write the frozen report-apart lists."""
    import argparse
    ap = argparse.ArgumentParser(prog="cuneiform-catchup", description=main.__doc__)
    ap.add_argument("cmd", choices=["freeze"])
    ap.add_argument("spec")
    ap.add_argument("--checkout")
    a = ap.parse_args(argv)
    root = Path(a.checkout).resolve() if a.checkout else LIB_ROOT
    if E.data_dir().resolve() != (root / "data").resolve():
        raise ConfigError(reason=f"the data root is {E.data_dir()} (CUNEIFORM_DATA), not {root / 'data'}",
                          setting="CUNEIFORM_DATA")
    use_checkout_snapshots(root)
    cu = load(a.spec)
    if cu is None:
        raise ConfigError(reason=f"{a.spec} defines no CATCHUP", setting="spec")
    d = freeze(cu, E.data_dir(), root / "data" / "models", Path(a.spec).as_posix())
    print(f"frozen: {d}")
    for f in sorted(d.glob("*.txt")):
        ids = f.read_text(encoding="utf-8").split()
        print(f"  {f.name}: {len(ids)} {' '.join(ids)}")
    return 0


if __name__ == "__main__":       # run as the package's module, so a spec's Catchup is this module's class
    from cuneiform.jobs import catchup as _catchup
    sys.exit(_catchup.main())
