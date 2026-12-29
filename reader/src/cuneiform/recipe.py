"""The current recipe per period (IDEAS I-265): benchmark/current_recipe.json, one recorded answer to "which read and
training settings does a new job start from?", each with the finding that adopted it, so an adopted setting cannot
silently go unused. scripts/docs/recipe.py is the command line (env, show, check, adopted-check); the registry has
it as live tables (recipe, record_recipe; `reg.py recipe`, `reg.py recipe-diff`).

The file, its keys, loader and per-period settings are cuneiform.recipefile's, long bands cuneiform.longbands' and the
behaviours a run or model ran cuneiform.recipebehaviour's (all re-exported here). This module reads runs and models
against the recipe (read_settings, train_settings, compare, check, record_rows, adopted_check) and shows a period's
recipe (show_lines).

No defaults: an unknown period, set, key or exception stops (ValueError / KeyError)."""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform import periods as PER
from cuneiform.paths import repo_files as AR
from cuneiform.paths import script_modules as SM
from . import ondisk as OD
from . import ondisk_files as ODF

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
from .recipefile import FILE as FILE
from .recipefile import KEYS as KEYS
from .recipefile import RETIRED_KEYS as RETIRED_KEYS
from .recipefile import at_commit as at_commit
from .recipefile import key as key
from .recipefile import ROOT as ROOT
from .recipefile import SIDES as SIDES
from .recipefile import UNKNOWN as UNKNOWN
from .recipefile import citation_problems as citation_problems
from .recipefile import citations as citations
from .recipefile import env_lines as env_lines
from .recipefile import load as load
from .recipefile import path as path
from .recipefile import period_of as period_of
from .recipefile import period_of_set as period_of_set
from . import recipefile as RF
from .recipefile import resolved as resolved
from .recipefile import table_rows as table_rows
from .recipefile import validate as validate
from .recipebehaviour import TRAIN_DATA_BEFORE as TRAIN_DATA_BEFORE
from .recipebehaviour import _same as _same
from .recipebehaviour import _shown_value as _shown_value
from .recipebehaviour import behaviour_settings as behaviour_settings
from .recipebehaviour import behaviours_of as behaviours_of
from .recipebehaviour import build_behaviour_of_dirs as build_behaviour_of_dirs
from .recipebehaviour import compare_behaviour as compare_behaviour
from .longbands import LONG_BANDS_FILE as LONG_BANDS_FILE
from .longbands import _drops_long_bands as _drops_long_bands
from .longbands import long_bands_of_dir as long_bands_of_dir
from .longbands import long_bands_of_dirs as long_bands_of_dirs
from .longbands import long_bands_provenance as long_bands_provenance


# ---- the recipe of one period, as `recipe.py show` prints it ---------------------------------------------------
def show_lines(rec: dict[str, Any], period: str) -> list[str]:
    p = period_of(rec, period)
    per = rec["periods"][p]
    out = [f"{p}: {PER.get(p).name}  (record set {per['record_set']}; sets {', '.join(rec['sets'][p])})"]
    for side in SIDES:
        if per[side] is None:
            out.append(f"  {side}: none ({per.get(f'{side}_why')})")
            continue
        out.append(f"  {side}:")
        for k, e in per[side].items():
            out.append(f"    {k:18s} {_shown(e):42s} {e['finding']} (since {e['since']})")
            if e.get("note"):
                out.append(f"    {'':18s}   {e['note']}")
            for s, se in (e.get("by_set") or {}).items():
                out.append(f"    {'':18s} on {s}: {_shown(se)}  {se['finding']} (since {se['since']})"
                           + (f"; {se['note']}" if se.get("note") else ""))
    from cuneiform.settings import edge_versions as EDV
    from cuneiform.settings import feature_flags as FF
    ev = FF.BEHAVIOURS["edges"].version             # behaviour, not a key (I-340): shown for the reader of the recipe
    r = EDV.row(p, ev) if p in EDV.TABLE[ev] else None
    if r is not None:
        out.append(f"  behaviour edges {ev} (always on; cuneiform.edges.TABLE): "
                   f"{','.join(r.surfaces) if r.surfaces else 'none, not measured'}  {r.finding}")
    sr = FF.BEHAVIOURS["sparse_redetect"]          # behaviour, not a key since I-338 (was SPARSE_REDETECT)
    out.append(f"  behaviour sparse_redetect {sr.version} (always on: DETR_DIR <plain>_up2, scripts/ext/sparse_redetect.py "
               f"run; face_infer stops on plain boxes)  {sr.finding}; {sr.card}")
    xs = [(xid, x) for xid, x in (rec.get("exceptions") or {}).items() if p in x["periods"]]
    if xs:
        out.append("  exceptions (a paired comparison names one with --except ID):")
        for xid, x in xs:
            sets = ", ".join(f"{k}={_shown(v if isinstance(v, dict) else {'value': v})}" for k, v in x["set"].items())
            out.append(f"    {xid} ({x['side']}): {sets}; {x['reason']} [{x['finding']}, since {x['since']}]"
                       + (f"; jobs {', '.join(Path(j).name for j in x.get('jobs') or [])}" if x.get("jobs") else ""))
    return out


def _shown(e: dict[str, Any]) -> str:
    if "per_job" in e:
        return "per job: " + e["per_job"][:60] + ("..." if len(e["per_job"]) > 60 else "")
    v = e.get("value")
    if v is None:
        return "unset"
    return (("true" if v else "false") if isinstance(v, bool) else v) + (
        f" (sha1 {e['sha1'][:10]})" if e.get("sha1") else "")


# ---- what a run or a model was made with ---------------------------------------------------------------------------
def _norm_path(v: object) -> str | None:
    return None if v is None else str(v).replace("\\", "/").removeprefix("./")


def lm_version(p: str | Path | None) -> str | None:
    """The version of an LM file (signlm_ob_4g_v3.pkl, _v3b.pkl, and a variant named after it: _v3_nc6.pkl, I-436's
    near-copies v6 rebuild, or _v3_minus_iclr34.pkl: "v3"); "unversioned" for an older name
    (signlm_ob_4g_minus_obgenres.pkl), None without a path. 2026-12-03: the suffix read as unversioned and stopped
    I-436's comparison at its recipe check (LM_VERSION: unversioned against the recipe's v3)."""
    if not p:
        return None
    m = re.search(r"_(v\d+)[a-z]?(?:_[a-z0-9]+)*\.pkl$", Path(str(p)).name)
    return m.group(1) if m else "unversioned"


def read_settings(cfg: dict[str, Any], gold_parse: Any = UNKNOWN, gold_revision: Any = UNKNOWN) -> dict[str, tuple[Any, str]]:
    """{KEY: (value | None | UNKNOWN, how)} of a face_infer read from its config.json (CFG) and its summary.json
    gold_parse (GOLD_PARSE: "v0" for a summary written before the field, None when not scored) and gold_revision
    (GOLD_REVISION, likewise; UNKNOWN when not read: printed, not counted)."""
    env = cfg.get("env") or {}
    lm = cfg.get("lm")
    di = cfg.get("detr_inputs")
    out: dict[str, tuple[Any, str]] = {"MODEL": (_norm_path(cfg.get("model")), "config model")}
    if lm:
        out["LM_PATH"] = (_norm_path(lm.get("path")), "config lm.path")
        out["LM_SHA1"] = (lm.get("sha1"), "config lm.sha1")
        out["LM_VERSION"] = (lm_version(lm.get("path")), "the LM file name")
        for k, f in (("LM_ALPHA", "alpha"), ("LM_BETA", "beta"), ("LM_BLANK", "blank")):
            v = lm.get(f)
            if v is None and f == "blank":       # a beam read before LM_BLANK existed: face_infer's old default 0
                out[k] = (0.0, "config lm has no blank (before LM_BLANK): face_infer's old default 0")
                continue
            out[k] = (None if v is None else float(v), f"config lm.{f}")
    else:
        for k in ("LM_PATH", "LM_VERSION", "LM_ALPHA", "LM_BETA", "LM_BLANK"):
            out[k] = (None, f"no LM ({cfg.get('decoding') or 'greedy'})")
        out["LM_SHA1"] = (None, "no LM")
    out["NSCALE"] = (env.get("NSCALE") or cfg.get("scale"), "config env NSCALE / scale")
    out["DETR_K"] = (float(env["DETR_K"]), "config env") if "DETR_K" in env else \
        (1.0, "unset in config env: face_infer reads 1.0")
    out["DETR_DEVICE"] = (UNKNOWN, "not recorded by the read (each detector file records its device since I-187)")
    bk = di.get("backends") if isinstance(di, dict) else None
    blks = [cfg.get(b) for b in ("envelope", "object_route")]
    other = {k for b in blks if isinstance(b, dict) and isinstance(b.get("detr_backends"), dict) for k in b["detr_backends"]}
    if isinstance(bk, dict) and bk:
        why = "config detr_inputs.backends and the envelope and object folders' detr_backends (the box files', I-334)"
        out["DETR_BACKEND"] = ("+".join(sorted(set(bk) | other)), why)
    elif isinstance(di, dict):
        out["DETR_BACKEND"] = ("mmdet-wsl", "config detr_inputs before I-334: every detector file then came from WSL")
    else:
        out["DETR_BACKEND"] = (UNKNOWN, "config.json has no detr_inputs record (before I-118)")
    red = di.get("redetect") if isinstance(di, dict) else None
    if isinstance(red, dict) and red.get("device"):
        out["REDETECT_DEVICE"] = (red["device"], "config detr_inputs.redetect.device (redetect.json)")
    else:
        out["REDETECT_DEVICE"] = (UNKNOWN, "no re-detection device recorded (no re-detection, no sparse face, or "
                                           "redetect.json before I-310)")
    out["COLUMNS"] = (env.get("COLUMNS"), "config env" if "COLUMNS" in env else "unset in config env")
    out.update(behaviour_settings("read", cfg=cfg))   # the behaviour that always runs (I-338)
    from .facecrops import crop_route_label, crop_route_of
    cr = crop_route_of(cfg)
    out["CROP_ROUTE"] = (crop_route_label(cr), "inferred from config env FACES_DIR (no crop_route: before I-269)"
                         if cr["inferred"] else "config crop_route")
    if gold_parse is UNKNOWN:
        out["GOLD_PARSE"] = (UNKNOWN, "summary.json not read")
    elif gold_parse is None:
        out["GOLD_PARSE"] = (UNKNOWN, "not scored (no summary.json)")
    else:
        out["GOLD_PARSE"] = (gold_parse, "summary.json gold_parse (missing = v0)")
    if gold_revision is UNKNOWN or gold_revision is None:
        out["GOLD_REVISION"] = (UNKNOWN, "summary.json not read" if gold_revision is UNKNOWN else "not scored")
    else:
        out["GOLD_REVISION"] = (gold_revision, "summary.json gold_revision (missing: v0 if a revised gold was "
                                               "scored, else the same files under every revision)")
    return out


def train_settings(meta: dict[str, Any], data_root: Path | None = None, root: Path | str | None = None) -> dict[str, tuple[Any, str]]:
    """{KEY: (value | None | UNKNOWN, how)} of a model from its meta.json (META; "recipe" env since 2026-11-27,
    "speed" since I-258); the behaviour rows (I-338) from its "pipeline" block, or before it from what it recorded
    (long bands: its data dirs' builds, long_bands_of_dirs; data_root: where data/<dir> lives; root: the checkout
    whose benchmark/ holds the provenance file)."""
    rec = meta.get("recipe") or None
    env = (rec or {}).get("env") or {}

    def from_env(k: str, how_unset: str) -> tuple[Any, str]:
        if k in env:
            return env[k], "meta.json recipe env"
        return (None, how_unset) if rec else (UNKNOWN, "no meta.json recipe (before 2026-11-27)")
    out: dict[str, tuple[Any, str]] = {}
    out["KEEP"] = (meta["keep"], "meta.json keep") if meta.get("keep") else from_env("KEEP", "unset (best)")
    out["TRAIN_SEED"] = (str(meta["seed"]), "meta.json seed") if isinstance(meta.get("seed"), int) else \
        from_env("TRAIN_SEED", "unset (unseeded)")
    bi = meta.get("blank_init")
    if isinstance(bi, dict) and bi.get("rule"):
        out["BLANK_INIT"] = (bi["rule"], "meta.json blank_init")
    elif "BLANK_INIT" in env:
        out["BLANK_INIT"] = (env["BLANK_INIT"], "meta.json recipe env")
    else:
        out["BLANK_INIT"] = ("none", "no blank_init record: none (registry.blank_init_rule)")
    sp = meta.get("speed")
    if isinstance(sp, dict) and "fused_adamw" in sp:
        out["FUSED_ADAMW"] = ("1" if sp["fused_adamw"] else None, "meta.json speed")
    else:
        out["FUSED_ADAMW"] = from_env("FUSED_ADAMW", "unset (off)")
    dirs = []
    try:
        lin = meta.get("lineage")
        lin = json.loads(lin) if isinstance(lin, str) else lin
        dirs = [d.get("dir") for d in (lin or {}).get("data") or [] if isinstance(d, dict)]
    except ValueError:
        dirs = []
    if not dirs and rec and rec.get("argv"):
        dirs = rec["argv"][0].split(",")
    long_bands = long_bands_of_dirs(dirs, data_root, root) if dirs else (UNKNOWN, "no data dirs recorded")
    built = {n: build_behaviour_of_dirs(n, dirs, data_root, root) if dirs else (
        "off", "no data dirs recorded (meta.json lineage, since 2026-11-26): its face sets predate the stamp")
        for n in TRAIN_DATA_BEFORE}
    out.update(behaviour_settings("train", meta=meta, long_bands=long_bands, built=built))   # I-338
    return out


def compare(rec: dict[str, Any], period: str, side: str, observed: dict[str, tuple[Any, str]], set_code: str | None = None,
            excepts: Iterable[str] = (), made: str | None = None) -> list[dict[str, Any]]:
    """One row per KEY of PERIOD's SIDE: {key, status, observed, want, how, finding, since, when, note}. status ok |
    XX (a deviation) | ? (not recorded) | per_job (the job's choice: printed) | exact (an identical speed option
    differs: printed) | except (held by a named exception, which is the recipe then) | info (a build or guard setting,
    or an identical option, the model did not record: printed, not counted) | older (a crop-builder behaviour missing
    from saved crops built before it, cuneiform.cropbehaviour: printed, not counted; record_rows counts it).
    MADE: the read's or model's
    date (YYYY-MM-DD): when = predates | same day | after, how the deviation stands to the adoption date."""
    ent = resolved(rec, period, side, set_code, excepts)
    rows = []
    for k, e in ent.items():
        d = key(k)
        obs, how = observed.get(k, (UNKNOWN, "not read"))
        want = e.get("value")
        row = {"key": k, "observed": _shown_value(obs), "want": "per job" if "per_job" in e else _shown_value(want),
               "how": how, "finding": e["finding"], "since": e["since"], "note": e.get("note"), "when": None,
               "exception": e.get("exception")}
        if "per_job" in e:
            row["status"] = "?" if obs is UNKNOWN or (obs is None and k == "TRAIN_SEED") else "per_job"
        elif obs is UNKNOWN:
            row["status"] = "info" if d.exact or d.build else "?"
        else:
            same = _same(d.kind, obs, want)
            if same and k == "LM_PATH" and e.get("sha1") and observed.get("LM_SHA1", (None,))[0] not in (None, e["sha1"]):
                same = False
                row["observed"] += f" (sha1 {observed['LM_SHA1'][0][:10]}, recipe {e['sha1'][:10]}: another file)"
            if same:
                row["status"] = "except" if e.get("exception") else "ok"
            else:
                row["status"] = "exact" if d.exact else "XX"
        if row["status"] in ("XX", "exact") and made:
            row["when"] = "predates" if made < e["since"] else "same day" if made == e["since"] else "after"
        rows.append(row)
    if "legacy" in observed:          # read_settings / train_settings: the behaviour rows (I-338) beside the keys
        rows += compare_behaviour(side, observed, made)
    return rows


def status_lines(rows: list[dict[str, Any]]) -> list[str]:
    out = []
    for r in rows:
        tag = {"ok": "ok", "XX": "XX", "?": "? ", "per_job": "--", "exact": "..", "except": "ex", "info": "..",
               "older": ".."}[r["status"]]
        if r["status"] in ("info", "older") and r["observed"] != "unknown":   # TRAIN_DATA_BEFORE: known, held, with its reason
            out.append(f"  .. {r['key']}: {r['observed']} ({r['how']}); recipe {r['want']}  ({r['note']}: printed, "
                       "not counted)")
        elif r["status"] == "info":
            out.append(f"  .. {r['key']}: unknown ({r['how']}); recipe {r['want']}  (a build or guard setting, or a "
                       f"numerically identical option: printed, not counted)")
        elif r["status"] == "ok":
            out.append(f"  ok {r['key']}: {r['observed']}")
        elif r["status"] == "per_job":
            out.append(f"  -- {r['key']}: {r['observed']}  (per job; {r['how']})")
        elif r["status"] == "except":
            out.append(f"  ex {r['key']}: {r['observed']}  (exception {r['exception']}: {r['note']})")
        else:
            when = {"predates": "; made before the adoption", "same day": "; made the day of the adoption",
                    "after": "; made after the adoption"}.get(r["when"], "")
            out.append(f"  {tag} {r['key']}: {r['observed']} ({r['how']}); recipe {r['want']} [{r['finding']}, since "
                       f"{r['since']}{when}]" + ("  (numerically identical: printed, not a deviation)"
                                                  if r["status"] == "exact" else ""))
    return out


# ---- check: a run or a model against the recipe ---------------------------------------------------------------------
DIRS_DIFFER = "(data dirs differ"     # check's "? " reason for a data behaviour whose dirs carry mixed stamps


def drop_inherited(bad: list[str], base_lines: list[str], added: Collection[str] = ()) -> tuple[list[str], list[str]]:
    """BAD (a trained model's check lines, stripped) less the data behaviours unknown only for their dirs' mixed stamps
    ("? ... (data dirs differ") where the mix is not the job's doing: (the rest, the passed). Such a line passes when
    every dir the job ADDED to its base's data carries the recipe's version (built on the current recipe) and the
    base's own dirs are as the base's check found them: either the base cannot tell either, by the same name (its dirs'
    mix, inherited: I-421 round 1, 2026-12-10, lone_column1 on MB's dirs) or they agree (one stamp: the mix is only the
    added, on-recipe dirs; round 1's pseudo-label dir, view_filter v1 and frozen_relatives v4 on W's older dirs). Any
    other unrecorded setting stays (rule 4)."""
    base = {ln.strip().split(":")[0] for ln in base_lines if ln.startswith("  ? ") and DIRS_DIFFER in ln}

    def passes(x: str) -> bool:
        if not (x.startswith("? ") and DIRS_DIFFER in x):
            return False
        stamps = dict(d.rsplit(" ", 1) for d in x.split(DIRS_DIFFER + ": ", 1)[1].split(")", 1)[0].split("; "))
        rec = re.search(r"\); recipe (\S+)", x)
        own = {v for d, v in stamps.items() if d not in added}
        return (rec is not None and all(v == rec.group(1) for d, v in stamps.items() if d in added)
                and (x.split(":")[0] in base or len(own) == 1))

    kept = [x for x in bad if passes(x)]
    return [x for x in bad if x not in kept], kept


def check(name: str, period: str | None = None, set_code: str | None = None, excepts: Collection[str] = (),
          runs_dir: Path | None = None,
          models_dir: Path | None = None, data_root: Path | None = None,
          root: Path | str | None = None) -> tuple[list[str], int]:
    """(lines, status) of `recipe.py check NAME`: NAME is a run (runs_dir/NAME/config.json: the read side) or a model
    (models_dir/NAME/meta.json: the train side); both or neither stops. The period: --period, else the run's set
    (config.json set_code, else the set whose read of record it is, else its tablets' frozen set), else the model's
    name prefix (<period>-...). Status 1 when a key deviates (XX) or is not recorded (?), else 0."""
    rec = load(root)
    from cuneiform.paths import repo_files as AR
    rdir = Path(runs_dir) if runs_dir else AR.runs_root(root or ROOT)
    mdir = Path(models_dir) if models_dir else None
    run_cfg = AR.run_dir(name, runs=rdir) / "config.json"
    meta_f = (mdir / name / "meta.json") if mdir else None
    is_run, is_model = run_cfg.exists(), bool(meta_f and meta_f.exists())
    if is_run and is_model:
        raise ValueError(f"{name}: both a run ({run_cfg}) and a model ({meta_f}): rename one")
    if not is_run and not is_model:
        raise FileNotFoundError(f"{name}: no {run_cfg} and no {meta_f or '<models>/' + name + '/meta.json'}")
    if is_run:
        cfg = OD.RunConfig.read(run_cfg).as_dict()
        if not SM.script_of(str(cfg.get("script", ""))).endswith("face_infer.py"):
            raise ValueError(f"{name}: written by {cfg.get('script')}, not face_infer.py: the read recipe is "
                             f"face_infer's")
        sm = AR.run_dir(name, runs=rdir) / "summary.json"
        smj = r.as_dict() if (r := ODF.RunSummary.read_if(sm)) else None
        gp = smj.get("gold_parse", "v0") if smj is not None else None
        from . import runs as RU
        gr = RU.summary_gold_revision(smj) if smj is not None else None
        code, how = set_code, "--set" if set_code else None
        if code is None:
            code, how = run_set_code(name, cfg, rdir, root)
        p = period_of(rec, period) if period else (period_of_set(rec, code) if code else None)
        if p is None:
            raise KeyError(f"{name}: no set code ({how}); name the period with --period")
        if code is not None and period_of_set(rec, code) != p:
            code = None                      # a run of another period's set read with this period's recipe
        made = str(cfg.get("written") or "")[:10] or None
        rows = compare(rec, p, "read", read_settings(cfg, gp, gr), code if code in _by_set_codes(rec, p) else None,
                       excepts, made)
        head = f"recipe check {name}: read, period {p}" + (f", set {code} ({how})" if code else "") + \
            (f", read {made}" if made else "")
    else:
        assert meta_f is not None                       # is_model: the model's meta.json exists
        meta = OD.ModelMeta.read(meta_f).as_dict()
        p = period_of(rec, period) if period else period_of(rec, name.split("-")[0]) if "-" in name else None
        if p is None:
            raise KeyError(f"{name}: no period prefix; name it with --period")
        rows = compare(rec, p, "train", train_settings(meta, data_root, root), None, excepts,
                       _mtime_date(meta_f))
        head = f"recipe check {name}: train, period {p}, trained {_mtime_date(meta_f)}"
    dev = [r for r in rows if r["status"] in ("XX", "?")]
    lines = [head, *status_lines(rows),
             f"RESULT: {'on the current recipe' if not dev else f'{len(dev)} deviation(s) or unrecorded setting(s)'}"
             + (f" (exceptions {', '.join(excepts)})" if excepts else "")]
    return lines, int(bool(dev))


def _by_set_codes(rec: dict[str, Any], p: str) -> set[str]:
    out = set()
    for side in SIDES:
        for e in (rec["periods"][p][side] or {}).values():
            out |= set(e.get("by_set") or {})
    return out | set(rec["sets"][p])


def _mtime_date(f: Path) -> str:
    return date.fromtimestamp(f.stat().st_mtime).isoformat()


def run_set_code(name: str, cfg: dict[str, Any], runs_dir: Path, root: Path | str | None = None) -> tuple[str | None, str]:
    """(set code, how) of a run: config.json set_code, else the set whose read of record (or headline) it is, else
    the frozen set of its tablets (records.infer_set_code)."""
    from . import records as RC
    if cfg.get("set_code"):
        return cfg["set_code"], "config.json set_code"
    for r in RC.rows(root):
        if r["run"] == name:
            return r["set_code"], f"reads_of_record ({r['role']})"
    from cuneiform.paths import repo_files as AR
    code, how = RC.infer_set_code(RC.tablet_ids(AR.run_dir(name, runs=runs_dir)))
    return code, f"its tablets ({how})"


def record_period_problems(rec: dict[str, Any], recs: dict[str, dict[str, Any]], root: Path | str | None = None) -> list[str]:
    """A reads_of_record set (RECS) in no period, or of a declared period with no reader yet (recipefile
    .declared_period_of_set: I-541 D6's sets join the recipe's "sets" with their period's reader) whose read is not
    pending."""
    from . import records as RC
    errs = []
    for code, e in recs.items():
        try:
            p = period_of_set(rec, code, root)
        except KeyError as x:
            errs.append(str(x.args[0]))
            continue
        if p not in rec["periods"] and e.get("status") != RC.PENDING:
            errs.append(f"set {code!r} is {p}'s, a period with no reader (cuneiform.periods), yet has a read of record")
    return errs


# ---- adopted-check: the consistency test's logic --------------------------------------------------------------------
def record_rows(rec: dict[str, Any], runs_dir: Path | None = None, root: Path | str | None = None,
                configs: dict[str, tuple[dict[str, Any] | None, str | None]] | None = None) -> list[dict[str, Any]]:
    """One row per reads_of_record set: {set_code, period, run, made, status, deviations, predates, same_day, after,
    unknown}: status on recipe | predates adoptions (every deviation predates its adoption) | off recipe (a deviation
    on a setting adopted before the read) | settings unknown (no config.json) | pending first read | no period (the
    set is in no period's sets: an adopted_check error). CONFIGS: {run:
    (config dict | None, gold_parse)} (the registry passes its runs table), else read from RUNS_DIR."""
    from cuneiform.paths import repo_files as AR
    from . import records as RC
    rdir = Path(runs_dir) if runs_dir else AR.runs_root(root or ROOT)
    out = []
    for code, e in RC.records(root).items():
        p = next((q for q, codes in rec["sets"].items() if code in codes), None)
        if p is None and e.get("status") == RC.PENDING:     # a declared period's set, frozen before its reader
            p = RF.declared_period_of_set(code, root)
        base = {"set_code": code, "period": p, "run": e.get("run"), "made": None, "deviations": "", "predates": "",
                "same_day": "", "after": "", "unknown": ""}
        if p is None:                       # adopted_check reports it as an error
            out.append({**base, "status": "no period", "unknown": f"{code} is in no period's sets"})
            continue
        if e.get("status") == RC.PENDING:
            out.append({**base, "status": "pending first read"})
            continue
        run = e["run"]
        gr = UNKNOWN                                # the registry's runs table has no gold_revision column
        if configs is not None:
            cfg, gp = configs.get(run, (None, None))
        else:
            f = AR.run_dir(run, runs=rdir) / "config.json"
            cfg = c.as_dict() if (c := OD.RunConfig.read_if(f)) else None
            sm = AR.run_dir(run, runs=rdir) / "summary.json"
            smj = s.as_dict() if (s := ODF.RunSummary.read_if(sm)) else None
            gp = smj.get("gold_parse", "v0") if smj is not None else None
            from . import runs as RU
            gr = RU.summary_gold_revision(smj) if smj is not None else None
        if cfg is None or not SM.script_of(str(cfg.get("script", ""))).endswith("face_infer.py"):
            out.append({**base, "status": "settings unknown", "made": e.get("since"),
                        "unknown": f"no face_infer config.json ({'none' if cfg is None else cfg.get('script')})"})
            continue
        made = str(cfg.get("written") or e.get("since"))[:10]
        rows = compare(rec, p, "read", read_settings(cfg, gp, gr), code if code in _by_set_codes(rec, p) else None,
                       (), made)
        bad = [r for r in rows if r["status"] in ("XX", "?", "exact", "older")]
        fmt = lambda r: f"{r['key']} {r['observed']} (recipe {r['want']}, since {r['since']})"  # noqa: E731
        by = {w: "; ".join(fmt(r) for r in bad if r["when"] == w and r["status"] != "?") for w in
              ("predates", "same day", "after")}
        unk = "; ".join(f"{r['key']} ({r['how']})" for r in bad if r["status"] == "?")
        status = "on recipe" if not bad else "off recipe" if by["after"] else \
            "predates adoptions" if by["predates"] or by["same day"] else "settings unknown"
        out.append({**base, "made": made, "status": status, "deviations": "; ".join(fmt(r) for r in bad),
                    "predates": by["predates"], "same_day": by["same day"], "after": by["after"], "unknown": unk})
    return out


def exception_job_problems(jobs: list[str], root: Path) -> list[str]:
    """What is wrong with an exception's JOBS (a job is its spec, IDEAS I-525): a spec missing, or every job finished
    (its comparison too: the exception goes, I-506)."""
    bad = []
    for j in jobs:
        try:
            if not AR.job_spec(j, root).is_file():
                bad.append(f"job {j} missing (its spec {AR.job_spec_rel(j, root)})")
        except ValueError as e:
            bad.append(str(e))
    if jobs and not bad:
        from cuneiform.notebook import work_queue as WQ
        recs, logs = WQ.read_state(root), WQ.log_states(root, jobs)
        if all(WQ.job_state(AR.job_name(j), recs, logs) == "finished" for j in jobs):
            bad.append("every job it names has finished, its comparison too: remove it")
    return bad


def adopted_check(root: Path | str | None = None, runs_dir: Path | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    """(errors, record rows). Errors (the consistency test fails on them): a malformed recipe, a citation that does not
    exist (findings, items, cards), an exception's job file missing or every one archived (finished: I-506), a
    reads_of_record set in no period, MODEL not
    the model of its period's record set, a code-fixed key out of step with the code (GOLD_PARSE: atf.GOLD_PARSE;
    GOLD_REVISION: runs.GOLD_REVISION), an LM_PATH that is not its LM_VERSION. Record rows (record_rows):
    informative, never errors: a read of record that predates an adoption is re-read at its next record."""
    from . import records as RC
    root = Path(root or ROOT)
    p = path(root)
    if not p.exists():
        return [f"{p} missing"], []
    rec = ODF.Recipe.read(p).as_dict()
    errs = validate(rec)
    if errs:
        return errs, []
    for per, pd_ in rec["periods"].items():
        for side in SIDES:
            for k, e in (pd_[side] or {}).items():
                for c in [e, *(e.get("by_set") or {}).values()]:
                    errs += [f"{per} {side} {k}: {m}" for m in citation_problems(c["finding"], root)]
    for xid, x in (rec.get("exceptions") or {}).items():
        errs += [f"exception {xid}: {m}" for m in citation_problems(x["finding"], root)]
        errs += [f"exception {xid}: {m}" for m in exception_job_problems(x.get("jobs") or [], root)]
    recs = RC.records(root)
    errs += record_period_problems(rec, recs, root)
    for per, pd_ in rec["periods"].items():
        rs = pd_["record_set"]
        m = pd_["read"]["MODEL"] if pd_["read"] else None
        if rs not in recs:
            errs.append(f"{per}: record_set {rs} has no reads_of_record entry")
            continue
        to = RC.newest_version(rs, recs)        # next_version is binding (IDEAS I-325): once read, the version leads
        if to != rs and recs[to].get("status") != RC.PENDING:
            errs.append(f"{per}: record_set {rs} is superseded by {to}, which has its read of record: the record set "
                        f"is {to}")
        if recs[rs].get("status") == RC.PENDING:
            if m is not None and "per_job" not in m:
                errs.append(f"{per}: record_set {rs} is pending its first read, so MODEL is per_job")
        elif m is not None and _norm_path(m.get("value")) != f"data/models/{recs[rs]['model']}":
            errs.append(f"{per}: MODEL {m.get('value')} is not {rs}'s read of record model {recs[rs]['model']}")
    from . import atf as A
    from . import runs as RU
    for per, pd_ in rec["periods"].items():
        gp = (pd_["read"] or {}).get("GOLD_PARSE", {}).get("value")
        if pd_["read"] and gp != A.GOLD_PARSE:
            errs.append(f"{per}: GOLD_PARSE {gp} but the scorer's default is {A.GOLD_PARSE} (atf.GOLD_PARSE)")
        gr = (pd_["read"] or {}).get("GOLD_REVISION", {}).get("value")
        if pd_["read"] and gr != RU.GOLD_REVISION:
            errs.append(f"{per}: GOLD_REVISION {gr} but the current gold revision is {RU.GOLD_REVISION} "
                        "(runs.GOLD_REVISION)")
        if pd_["read"]:
            lm, ver = pd_["read"]["LM_PATH"], pd_["read"]["LM_VERSION"]
            for s in [None, *(lm.get("by_set") or {}), *(ver.get("by_set") or {})]:
                path_ = resolved(rec, per, "read", s)["LM_PATH"]["value"] if s else lm["value"]
                v = resolved(rec, per, "read", s)["LM_VERSION"]["value"] if s else ver["value"]
                if lm_version(path_) != v:
                    errs.append(f"{per}{f' on {s}' if s else ''}: LM_PATH {path_} is not LM_VERSION {v}")
    for xid, x in (rec.get("exceptions") or {}).items():
        lm = x["set"].get("LM_PATH")
        if lm is not None:
            pth = lm["value"] if isinstance(lm, dict) else lm
            if "LM_VERSION" not in x["set"] or lm_version(pth) != x["set"]["LM_VERSION"]:
                errs.append(f"exception {xid}: sets LM_PATH {pth} without its LM_VERSION")
    return errs, record_rows(rec, runs_dir, root)
