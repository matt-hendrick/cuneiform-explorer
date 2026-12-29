"""The registry's models, epochs, vocab, lineage, traces and comparisons rows: the training
commands traced in the logs, each model's recipe and the epochs of its training log."""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd

from cuneiform.paths import repo_files as AR
from cuneiform.paths import script_modules as SM
from cuneiform import evalsets as E
from cuneiform.registry import model_state as MS
from cuneiform import ondisk as OD
from cuneiform import ondisk_files as ODF
from cuneiform import ondisk_vocab as ODV

from cuneiform.registry.schema import TABLES

if TYPE_CHECKING:
    from collections.abc import Callable
    from cuneiform.registry.database import Registry


def junk_token(t: str) -> bool:
    """A vocabulary entry that is UTF-8 read as cp1252 (FINDINGS §86 item 75: "|GA2Ã—AN|" for "|GA2×AN|"): it
    re-encodes to cp1252 bytes that decode as different UTF-8. Plain ASCII and correctly decoded "×", "š" are not."""
    if t.isascii():
        return False
    try:
        return t.encode("cp1252").decode("utf-8") != t
    except (UnicodeEncodeError, UnicodeDecodeError):
        return "Ã" in t or "â€" in t or "Â" in t


# ---- models: recipe, epochs, vocabulary, lineage, producing job ----------------------------------------------------------
TRAIN_SCRIPTS = ("train_face.py", "train_recog.py")
# a trainer run as its module (`python -m M`, I-665): M -> the script name its traces and records have always held
TRAIN_MODULES = {m: p.rsplit("/", 1)[-1] for p, m in SM.BY_PATH.items() if p.rsplit("/", 1)[-1] in TRAIN_SCRIPTS}
# FaceCTC capacity keys (cuneiform.reader.face_ctc.ARCH_DEFAULT; not imported here, so the registry needs no torch)
ARCH_KEYS = ("w", "hid", "vhid", "hlayers", "vlayers")


def face_arch(arch: dict, env: dict | None) -> str:
    """A face model's capacity (IDEAS I-085): arch.json's ARCH_KEYS as sorted JSON when train_face.py FACE_ARCH wrote
    them, else "default" (FaceCTC's architecture: arch.json holds only "encoder", or no arch.json before I-081).
    A FACE_ARCH in the recipe or trace with no capacity keys in arch.json is reported as such, never as default."""
    got = {k: arch[k] for k in ARCH_KEYS if k in arch}
    if got:
        return json.dumps(got, sort_keys=True)
    if env and env.get("FACE_ARCH") is not None:
        return f"FACE_ARCH={env['FACE_ARCH']} but arch.json has no capacity keys"
    return "default"


def blank_init_rule(meta: dict, env: dict) -> str | None:
    """A model's own output-layer init (IDEAS I-243), "prior" or "none": meta.json "blank_init" rule (train_face.py
    records it whenever it applied the init, since I-243, and the effective setting always, since I-243b), else, for a
    finished model (a meta.json), "none": every model trained before I-243 (the option did not exist) and every one
    trained since without the init (no record until I-243b), so a pre-I-243 model is a known none, never unknown. It
    is the model's own heads only: a fine-tune of a prior-initialised model reads none (its heads are trained ones;
    the init field differs). A BLANK_INIT=prior in the recipe or trace with a meta.json that has no record contradicts
    that and is reported as such, never read as none (rule 4). A directory without meta.json (an unfinished run,
    STOP_AFTER: the record is in its state.pt) reads its command's explicit BLANK_INIT, else unknown (None)."""
    rec = meta.get("blank_init")
    if isinstance(rec, dict) and rec.get("rule"):
        return rec["rule"]
    if not meta:
        return env.get("BLANK_INIT")
    if env.get("BLANK_INIT") not in (None, "none"):
        return f"BLANK_INIT={env['BLANK_INIT']} but meta.json has no blank_init record"
    return "none"


# environment variables of train_face.py that are recipe fields of their own (the rest go to env_other)
RECIPE_ENV = {"TRAIN_SEED": "seed", "LR_SCALE": "lr_scale", "KEEP": "keep", "KEEP_EPOCHS": "keep_epochs",
              "VAL_FROM": "val_from", "MAX_CELLS": "max_cells", "TRAIN_FRAC": "train_frac", "EXCLUDE_FACES":
              "exclude_faces", "CR_CTC": "cr_ctc", "SCALE_BLANK": "scale_blank", "CHANNELS_LAST": "channels_last",
              "CTC_PRIOR": "ctc_prior", "DCTC": "dctc", "PRODUCTION": "production", "ENCODER": "encoder",
              "ENCODER_INIT": "encoder_init", "EXCLUDE_PIDS": "exclude_pids", "FACE_ARCH": "arch",
              "BLANK_INIT": "blank_init", "MASKING": "masking", "CTC_SHORTCUT": "ctc_shortcut",
              "WILDCARD_CTC": "wildcard_ctc"}
NOT_RECIPE_ENV = {"TRAIN_WORKERS", "PYTHONIOENCODING", "CUDA_VISIBLE_DEVICES", "RESUME",
                  "PIN_MEMORY", "ONE_SYNC",   # I-186: speed options that change no number (train_face.py)
                  "CACHE_RELEASE",            # I-267: CUDA cache release, changes no number (cuneiform.gpumem)
                  "CNN_CKPT",                 # I-085: activation checkpointing, changes no number (facectc.CkptTrunk)
                  "STOP_AFTER"}               # I-207: where a run stops (a gate), not what it trains (train_face.py)
_ENV_TOK = re.compile(r"^[A-Z_][A-Z0-9_]*=")


def names_trainer(s: str) -> bool:
    """Whether the text S names a trainer: its script (TRAIN_SCRIPTS) or its module (TRAIN_MODULES)."""
    return any(t in s for t in (*TRAIN_SCRIPTS, *TRAIN_MODULES))


def parse_trace(line: str) -> tuple[str, dict, list[str]] | None:
    """(script, env, argv) of a traced training command ("+ env SCALE_BLANK=count TRAIN_SEED=15 uv run python
    scripts/recog/train_face.py DATA OUT 6 - INIT", or the trainer's module: `python -m cuneiform.line_model_train ...`
    gives train_recog.py), or None."""
    s = line.lstrip("+").strip()
    if not names_trainer(s):
        return None
    try:
        toks = shlex.split(s)
    except ValueError:
        return None
    env, i, in_env = {}, 0, False
    while i < len(toks) and (toks[i] == "env" or _ENV_TOK.match(toks[i]) or (in_env and toks[i] == "-u")):
        if toks[i] == "env":
            in_env = True
        elif toks[i] == "-u":      # `env -u VAR` (the job library's unset, cuneiform.jobs): VAR is not in the env
            i += 1
        else:
            k, v = toks[i].split("=", 1)
            env[k] = v
        i += 1
    for j in range(i, len(toks)):
        mod = TRAIN_MODULES.get(toks[j + 1]) if toks[j] == "-m" and j + 1 < len(toks) else None
        if mod or toks[j].replace("\\", "/").split("/")[-1] in TRAIN_SCRIPTS:
            # only the interpreter before the script: a wrapper (`run uv run ...`, `eval`) is not the command
            if not re.fullmatch(r"(?:uv run ?)?(?:python3?(?: -u)? ?)?", " ".join(toks[i:j]) + (" " if j > i else "")):
                return None
            return (mod, env, toks[j + 2:]) if mod else (toks[j].replace("\\", "/").split("/")[-1], env, toks[j + 1:])
    return None


def trace_model(script: str, argv: list[str]) -> str | None:
    if len(argv) < 2:
        return None
    return Path(argv[1].replace("\\", "/")).name or None


def job_of_log(log: Path, root: Path) -> str:
    """The job a job log came from (the stem less a .crashN / .attemptN / .partN / .hungN suffix): a job written
    before IDEAS I-525 by its script's stable path jobs/<stem>.sh (git holds it: repo_files.job_scripts), an early
    chain's logs/<stem>.sh (where the archive keeps it), a job since by its spec jobs/specs/<stem>.py, else the log
    itself."""
    stem = re.sub(r"\.(crash|attempt|part|hung|stopped)\d*$", "", log.stem)
    if f"{AR.JOBS}/{stem}.sh" in AR.job_scripts(root):
        return f"{AR.JOBS}/{stem}.sh"
    for c in (f"logs/{stem}.sh", f"{AR.JOB_SPECS}/{stem}.py"):
        if AR.resolve(c, root).exists():
            return c
    return f"logs/{log.name}"


def job_script(job: str, root: Path) -> str | None:
    """The text of the bash script JOB (job_of_log) names: an old job's at repo_files.JOB_SCRIPTS_AT, an early
    chain's where the archive keeps it; None for a spec or a log."""
    if job in (old := AR.job_scripts(root)):
        return old[job][1]
    sp = AR.resolve(job, root)
    return sp.read_text(encoding="utf-8", errors="replace") if job.endswith(".sh") and sp.exists() else None


_XTRACE = re.compile(r"^(\++) ")
# `export A=1 B`, `declare -x A`, `typeset -x A` (group 1: the words), or `set -a` / `set -o allexport`
_EXPORTS = re.compile(r"(?:^|[;&|({]|\bthen|\bdo|\belse)\s*(?:export|(?:declare|typeset|local)\s+-\w*x\w*)\s+"
                      r"([^;&|#)\n]*)|(?:^|[;&|({]|\bthen|\bdo|\belse)\s*set\s+(?:-\w*a\w*|-o\s+allexport)\b", re.M)
# the value of a shell assignment as a job script writes it: quoted parts, $(...) (one level of nesting), ${...}, words
_SH_VAL = re.compile(r"""(?:"(?:[^"\\]|\\.)*"|'[^']*'|\$\((?:[^()]|\([^()]*\))*\)|\$\{[^}]*\}|[^\s;&|()<>"'])*""")


def _xdepth(line: str) -> int:
    """The xtrace level of a log line: the number of leading '+' before a space (0: not a trace line)."""
    m = _XTRACE.match(line)
    return len(m.group(1)) if m else 0


def _exported(text: str) -> set[str]:
    """The variables shell TEXT exports ("*": allexport, every assignment)."""
    out = set()
    for m in _EXPORTS.finditer(text):
        if m.group(1) is None:
            out.add("*")
        else:
            out |= {w.split("=", 1)[0] for w in m.group(1).split()}
    return out


def _trace_assignment(line: str) -> tuple[str, str] | Literal[False] | None:
    """(name, value) of a traced lone assignment ("+ LR_SCALE=0.4"), None when the line is another command, False when
    it starts with an assignment the parser cannot read (bad quoting, more words)."""
    s = _XTRACE.sub("", line, count=1).strip()
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", s):
        return None
    try:
        toks = shlex.split(s)
    except ValueError:
        return False
    if len(toks) != 1:
        return False
    k, v = toks[0].split("=", 1)
    return k, v


def assignment_forms(script: str, var: str) -> set[str]:
    """How a job script assigns VAR: "prefix" (`VAR=v cmd`: that command's environment) and/or "standalone" (`VAR=v`
    alone, `export VAR=v`, `local VAR=v`). Comment lines are skipped; a line ending in a backslash continues on the next."""
    forms = set()
    for ln in re.sub(r"\\\r?\n", " ", script).splitlines():
        if ln.lstrip().startswith("#"):
            continue
        for m in re.finditer(rf"(?<![\w$./-]){re.escape(var)}=", ln):
            if re.search(r"(?:^|\s)(?:export|local|readonly|declare(?:\s+-\w+)*|typeset(?:\s+-\w+)*)$",
                         ln[:m.start()].rstrip()):
                forms.add("standalone")
                continue
            # findall's first match from m.end() is _SH_VAL.match there (it matches the empty string)
            rest = ln[m.end() + len(_SH_VAL.findall(ln, m.end())[0]):].lstrip()
            forms.add("standalone" if not rest or rest[0] in ";&|)#" else "prefix")
    return forms


def trace_env(lines: list[str], i: int, inline: dict, script: str | None) -> tuple[dict | None, str | None]:
    """The environment of the traced training command lines[i]: its inline assignments (`env VAR=v cmd`, or `VAR=v
    cmd` on the command's line) and those bash's xtrace prints on lines of their own just before it for `VAR=v cmd`
    ("+ TRAIN_SEED=207", "+ LR_SCALE=0.4", then "+ uv run python ..."): the contiguous assignment lines at the
    command's xtrace level (deeper lines between them, a `$(...)` in a value or an argument, are passed over); any
    other line ends them. (env, None), or (None, why) when the trace cannot tell what the command was given (rule 4:
    its options are then unknown, never the default): a preceding assignment line the parser cannot read, an output
    line just above a nested trace (an assignment may be above it), or a preceding assignment of a variable the job
    script assigns both as a prefix and alone, or nowhere (xtrace prints `VAR=v; cmd` and `VAR=v cmd` alike), or with
    no job script to tell. One the script assigns only alone is a shell variable, not the command's (trace_rows
    checks exports): it ends the run."""
    d = _xdepth(lines[i])
    pre: dict[str, str] = {}
    nested = False
    j = i - 1
    while j >= 0:
        dj = _xdepth(lines[j])
        if dj > d:                                   # a command substitution's own trace
            nested, j = True, j - 1
            continue
        if dj == 0:                                  # output: whose? the trace line above it says
            k = j
            while k >= 0 and not _xdepth(lines[k]):
                k -= 1
            dk = _xdepth(lines[k]) if k >= 0 else 0
            if nested or dk > d or (dk == d and _trace_assignment(lines[k]) is not None):
                return None, (f"line {j + 1}: output between the command and an assignment or a nested trace "
                              "(a `$(...)`'s stderr, a multi-line value): an assignment may be above it")
            break
        if dj != d:
            break
        a = _trace_assignment(lines[j])
        if a is None:
            if names_trainer(lines[j]) and not parse_trace(lines[j]):
                return None, f"line {j + 1}: the command runs through a wrapper or eval (its assignments are there)"
            break
        if a is False:
            return None, f"line {j + 1}: an assignment the parser cannot read"
        pre.setdefault(*a)                           # walking back: the assignment nearer the command wins
        nested, j = False, j - 1
    if script is None:
        return ({**inline}, None) if not pre else             (None, f"no job script to tell `VAR=v cmd` from a standalone `VAR=v` ({', '.join(pre)})")
    env = {}
    for k, v in pre.items():                         # nearest the command first
        forms = assignment_forms(script, k)
        if forms == {"standalone"}:                  # a shell variable: it, and any line above it, is not the env
            break
        if forms != {"prefix"}:
            return None, (f"the job script assigns {k} {' and '.join(sorted(forms)) if forms else 'nowhere'}: the "
                          f"traced {k}= before the command may not be its environment")
        env[k] = v
    return {**env, **inline}, None


def trace_rows(log: Path, root: Path) -> list[tuple]:
    """The traces rows of one job log: each traced training command, its environment (trace_env; JSON null, the
    reason in env_why, when the trace cannot tell, or when the job script or an earlier traced line exports a recipe
    variable: inherited, it is in no trace) and argv."""
    job = job_of_log(log, root)
    script = job_script(job, root)
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    exp0 = _exported("\n".join(ln for ln in (script or "").splitlines() if not ln.lstrip().startswith("#")))
    exp: set[str] = set()
    out = []
    for n, ln in enumerate(lines, 1):
        if not _xdepth(ln):
            continue
        t = parse_trace(ln)
        if not t or not trace_model(t[0], t[2]):
            exp |= _exported(_XTRACE.sub("", ln, count=1))
            continue
        env, why = trace_env(lines, n - 1, t[1], script)
        bad = sorted((exp0 | exp) & (set(RECIPE_ENV) | {"*"}))
        if env is not None and bad:
            env, why = None, f"the job exports {', '.join(bad)} ('*': allexport): inherited, unseen in the trace"
        out.append((trace_model(t[0], t[2]), f"logs/{log.name}", n, t[0], json.dumps(env), json.dumps(t[2]), job,
                    why))
    return out


def comparison_rows(log: Path, root: Path) -> list[tuple]:
    """The comparisons rows of one job log (modelstate.comparison: what each line compared, with its kind)."""
    job = job_of_log(log, root)
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    return [(*c[:3], f"logs/{log.name}", n, job, *c[3:]) for n, ln in enumerate(lines, 1) if (c := MS.comparison(ln))]


def grep_jobs(model: str, jobtext: dict[str, str]) -> list[str]:
    """Job scripts (JOBTEXT: {stable path: text}, repo_files.job_scripts) that train MODEL by name: a `train MODEL` call, a train_*.py line whose output (its second
    argument) is data/models/MODEL, or logs/train_MODEL.log. A line that only starts from MODEL (its init argument) is
    not one (it named mb-kassite.sh ob-face-00's job, and nine jobs ob-face-04's, until IDEAS I-305)."""
    pat = re.compile(rf"(^|\n)\s*train\w*\s+{re.escape(model)}(\s|$)|train_(face|recog)\.py\s+\S+\s+\"?data/models/"
                     rf"{re.escape(model)}(\s|\"|$)|logs/train_{re.escape(model)}\.log")
    return sorted(j for j, t in jobtext.items() if pat.search(t))


_STEP = re.compile(r"^\s+ep (\d+) step (\d+)/(\d+) (?:.*? ([\d.]+) s/step)?")
_EPOCH = re.compile(r"^ep (\d+) (.+?) ([-\d.naif]+) skipped (\d+)(?: (?:val|selection) SER \(signs, line breaks "
                    r"ignored\) ([\d.]+))?")
_EPOCH_RECOG = re.compile(r"^ep (\d+) .*?loss ([-\d.naif]+).*?SER ([\d.]+)")
_EPOCH_PERIOD = re.compile(r"^\s+ep (\d+) (?:val|selection) SER by period ((?:\S+ [-\d.naif]+ ?)+)$")   # I-079
_BACKFILL_LOG = re.compile(r"logs/(train_[\w.-]+?\.log)")


RENAMES = Path(AR.RUNS) / "renames_2026-11-23.json"     # old -> new model names (the 2026-11-23 renaming)


def train_log(root: Path, name: str, backfill: dict | None, old: str | None = None) -> Path:
    """A model's training log: logs/train_<model>.log; else logs/train_<old name>.log (old: its name before the
    2026-11-23 renaming, RENAMES: ob-face-00 trained as face_ob0); else the one training log its lineage backfill
    entry's source names (ur3-crnn-05b: logs/train_v5b.log), when it exists (IDEAS I-305). The first path when none
    is there (parse_train_log then reads nothing)."""
    log = AR.log_file(f"train_{name}.log", root)        # logs/, else logs/archive/<yyyy-mm>/ (cuneiform.paths.repo_files)
    if log.exists():
        return log
    if old and AR.log_file(f"train_{old}.log", root).exists():
        return AR.log_file(f"train_{old}.log", root)
    named = sorted(set(_BACKFILL_LOG.findall(str((backfill or {}).get("source") or ""))))
    return AR.log_file(named[0], root) if len(named) == 1 and AR.log_file(named[0], root).exists() else log


def parse_train_log(log: Path) -> tuple[dict[int, dict], dict]:
    """{epoch: {loss, val_ser, steps, s_per_step, by_period}} from a training log (the last attempt's line wins;
    s_per_step is the median of the epoch's 200-step blocks after its first; by_period: a multi-period model's
    "ep N val SER by period ob 0.6 ..." line, I-079) and {n_train, vocab, attempts}."""
    eps: dict[int, dict] = {}
    blocks: dict[int, list[float]] = {}
    info = {"attempts": 0}
    if not log.exists():
        return eps, info
    with open(log, encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = re.match(r"(?:faces|lines) train (\d+) (?:val|selection) (\d+).*? vocab (\d+)", ln)
            if m:
                info.update(n_train=int(m.group(1)), vocab=int(m.group(3)))
                info["attempts"] += 1
                continue
            m = _STEP.match(ln)
            if m:
                e = int(m.group(1))
                eps.setdefault(e, {})["steps"] = int(m.group(3))
                if m.group(4) and int(m.group(2)) > 200:
                    blocks.setdefault(e, []).append(float(m.group(4)))
                continue
            m = _EPOCH.match(ln)
            if m:
                e = int(m.group(1))
                d = eps.setdefault(e, {})
                d["loss"] = float(m.group(3))
                if m.group(5):
                    d["val_ser"] = float(m.group(5))
                continue
            m = _EPOCH_RECOG.match(ln)
            if m:
                e = int(m.group(1))
                eps.setdefault(e, {}).update(loss=float(m.group(2)), val_ser=float(m.group(3)))
                continue
            m = _EPOCH_PERIOD.match(ln.rstrip())
            if m:
                tok = m.group(2).split()
                eps.setdefault(int(m.group(1)), {})["by_period"] = {tok[i]: float(tok[i + 1])
                                                                    for i in range(0, len(tok) - 1, 2)}
    for e, b in blocks.items():
        b = sorted(b)
        eps[e]["s_per_step"] = b[len(b) // 2]
    return eps, info


def _num[T](v: str | float | None, cast: Callable[[str | float], T]) -> T | None:
    try:
        return None if v is None or v == "" else cast(v)
    except ValueError:
        return None


def model_tables(md: Path, trace: tuple | None, grep: list[str], log: Path, backfill: Path,
                 reg: Registry) -> tuple[dict, list]:
    """The models / epochs / vocab / lineage rows of one model directory, and the files read beyond the primary ones.
    Recipe fields come from, in order: meta.json (what train_face.py records: seed, keep, options, lineage, and since
    2026-11-27 "recipe": argv, env, commit), the traced command in a job log (`set -x`: the exact env and argv), else
    they are unknown (NULL), never a default. LR_SCALE and the other env settings are known only from a recipe or a
    trace whose environment trace_env could read (the `+ VAR=v` lines before the command included); with one, an
    unset variable is train_face.py's default (LR_SCALE 1). A model with no meta.json yet (still training, or stopped
    at a gate: STOP_AFTER) is read from its state.pt (cuneiform.statept: the lineage, val split and best val SER
    train_face.py keeps there; lineage_source "state.pt"), and "unfinished" says so (unfinished_note)."""
    name = md.name
    meta = OD.ModelMeta.read(md / "meta.json").as_dict() if (md / "meta.json").exists() else {}
    arch = ODF.ModelArch.of(md)
    kind = "face" if (md / "face.pt").exists() else "crnn" if (md / "crnn.pt").exists() else "other"
    rec = meta.get("recipe")
    if rec:
        env, argv, rsrc, script = rec.get("env", {}), rec.get("argv", []), "meta.json recipe", rec.get("script")
    elif trace:                                       # env None: the trace cannot tell (trace_env), options unknown
        env, argv, script = json.loads(trace[4]), json.loads(trace[5]), trace[3]
        rsrc = f"trace {trace[1]}:{trace[2]}" + (f" (env unknown: {trace[7]})" if env is None else "")
    else:
        env, argv, rsrc, script = None, None, "unknown", None
    known = env is not None
    env = env or {}
    # lineage (meta.json, else the backfill, else unknown), and the ancestors walked
    ms = MS.model_state(md, meta, log)       # an unfinished model: its state.pt's records (modelstate)
    try:            # its state.pt's lineage first: the record meta.json will copy
        lin = MS.state_lineage(ms, name) or E.model_lineage(md)
    except FileNotFoundError:
        lin = {"model": name, "source": "unknown", "why": "no lineage_backfill.json"}
    data = lin.get("data") or []
    if not data and argv:
        data = [{"dir": d} for d in argv[0].split(",")]
    dirs = [d.get("dir") if isinstance(d, dict) else str(d) for d in data]
    fps = [{k: d.get(k) for k in ("rows", "pids", "pid_sha1")} if isinstance(d, dict) else {} for d in data]
    if script == "train_recog.py" or kind == "crnn":
        init = lin.get("crnn_init") or (argv[3] if argv and len(argv) > 3 else None)
        init_kind = "crnn_init" if init else None
    else:
        fi, ci = lin.get("face_init"), lin.get("crnn_init")
        if argv and len(argv) > 4:
            fi = fi or argv[4]
        if argv and len(argv) > 3 and argv[3] != "-":
            ci = ci or argv[3]
        init, init_kind = (fi, "face_init") if fi else (ci, "crnn_init") if ci else (None, None)
    if meta.get("merge"):                              # a weight-space merge (merge_models.py, I-273): no training init
        init, init_kind = "merge of " + ", ".join(lin.get("merged_from") or []), "merge"
    elif isinstance(init, list):                       # a backfill "one of these" init
        init = " | ".join(map(str, init))
    elif init and not str(init).startswith("data/"):
        init = E.repo_relative(init)
    eps_meta = meta.get("epoch_ser") or {}
    epochs = _num(argv[2], int) if argv and len(argv) > 2 and kind != "crnn" else None
    if script == "train_recog.py" and argv and len(argv) > 2:
        epochs = _num(argv[2], int)
    epochs = epochs or (len(eps_meta) or None)
    vocab = ODV.VocabFile.read(md / "vocab.json") if (md / "vocab.json").exists() else []
    vsha = hashlib.sha1("\n".join(vocab).encode()).hexdigest() if vocab else None
    junk = sum(junk_token(t) for t in vocab)
    logeps, _info = parse_train_log(log)
    ept = meta.get("epoch_train_s") or {}
    other_env = {k: v for k, v in env.items() if k not in RECIPE_ENV and k not in NOT_RECIPE_ENV}

    def opt(key: str, meta_key: str | None = None, cast: Callable[[str | float], object] = str) -> object:
        """An option: meta.json's record if it has one, else the env (known recipe), else NULL (unknown)."""
        mk = meta_key or key.lower()
        if mk in meta and meta[mk] not in (None, {}):
            v = meta[mk]
            return json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
        if key in env:
            return _num(env[key], cast) if cast is not str else env[key]
        # unset with a known env: the script's own default where it has one (train_face.py records VAL_FROM unset as
        # "val" in meta.json since it records it at all, so an older traced model must read the same; I-079 review)
        return None if not known else ({"LR_SCALE": 1.0, **({"VAL_FROM": "val"} if kind == "face" else {})}.get(key))
    sb = meta.get("scale_blank")
    cl = meta.get("channels_last") or ms["st"].get("channels_last") or (env.get("CHANNELS_LAST") == "1") or None
    if known and not cl:
        cl = False
    cp = (meta.get("ctc_prior") or {}).get("alpha") if isinstance(meta.get("ctc_prior"), dict) else \
        _num(env.get("CTC_PRIOR"), float)
    val = meta.get("val_pids") if meta else ms["st"].get("val_pids")
    job, how = (trace[6], "trace") if trace else (grep[0], "grep") if len(grep) == 1 else \
        ("; ".join(grep), "grep (ambiguous)") if grep else (None, "unknown")
    if job is None:
        src = (json.loads(backfill.read_text(encoding="utf-8"))["models"].get(name) or {}).get("source") \
            if backfill.exists() else None
        if src:
            job, how = src, "backfill"
    if not script and kind == "face":
        script = "train_face.py" if meta else None
    row = {
        "model": name, "kind": kind, "encoder": arch.get("encoder") or env.get("ENCODER"),
        "arch": face_arch(arch, env) if kind == "face" else None,
        "data_dirs": json.dumps(dirs), "data_fingerprints": json.dumps(fps, sort_keys=True),
        "data_rows": sum(f.get("rows") or 0 for f in fps) if fps and all(f.get("rows") for f in fps) else None,
        "n_train": meta.get("n_train"), "val_pids_n": len(val) if val is not None else None,
        "val_pids_sha1": hashlib.sha1("\n".join(sorted(val)).encode()).hexdigest() if val is not None else None,
        "init": init, "init_kind": init_kind,
        "encoder_init": lin.get("encoder_init") or env.get("ENCODER_INIT") or ms["events"].get("trunk_from"),
        "init_carries": MS.init_carries(kind, init_kind, (arch.get("encoder") or env.get("ENCODER"),
                                                          MS.init_encoder(md, init, init_kind)[1]),
                                        env.get("FACE_INIT_WIDEN") == "1" or "widened" in ms["events"],
                                        "heads_from" in ms["events"]),
        "exclude_pids": json.dumps(lin.get("exclude_pids"), sort_keys=True) if lin.get("exclude_pids") else
        env.get("EXCLUDE_PIDS"),
        "seed": meta.get("seed") if "seed" in meta else _num(env.get("TRAIN_SEED"), int),
        "epochs": epochs, "lr_scale": opt("LR_SCALE", "lr_scale", float), "keep": meta.get("keep") or opt("KEEP"),
        "keep_epochs": meta.get("keep_epochs") or _num(env.get("KEEP_EPOCHS"), int),
        "val_from": meta.get("val_from") or opt("VAL_FROM"), "max_cells": _num(env.get("MAX_CELLS"), int),
        "train_frac": _num(env.get("TRAIN_FRAC"), float), "exclude_faces": env.get("EXCLUDE_FACES"),
        "cr_ctc": _num(env.get("CR_CTC"), float),
        "scale_blank": json.dumps(sb, sort_keys=True) if sb else env.get("SCALE_BLANK"),
        "channels_last": cl, "ctc_prior": cp,
        "blank_init": MS.state_blank_init(ms) or blank_init_rule(meta, env),   # unfinished: state.pt's record first
        "dctc": json.dumps(meta["dctc"], sort_keys=True) if meta.get("dctc") else env.get("DCTC"),
        "production": json.dumps(meta["production"], sort_keys=True) if meta.get("production") else
        env.get("PRODUCTION"),
        # I-321: the canonical setting meta.json records, else the command's MASKING as given
        "masking": (meta["masking"] or {}).get("spec") if isinstance(meta.get("masking"), dict) else
        env.get("MASKING"),
        # I-322 (removed): the weight meta.json records, else the command's CTC_SHORTCUT (mp-face-07m, mp-face-07mr1)
        "ctc_shortcut": meta["ctc_shortcut"]["weight"] if isinstance(meta.get("ctc_shortcut"), dict) else
        _num(env.get("CTC_SHORTCUT"), float),
        # I-421: the canonical setting meta.json records, else the command's WILDCARD_CTC as given
        "wildcard_ctc": meta["wildcard_ctc"]["spec"] if isinstance(meta.get("wildcard_ctc"), dict) else
        env.get("WILDCARD_CTC"),
        "env_other": json.dumps(other_env, sort_keys=True) if known else None,
        "best_ser": meta.get("best_ser") if meta else ms["st"].get("best"), "kept_epoch": ke if isinstance(ke := meta.get("kept_epoch"), int) else None,
        # a checkpoint average (scripts that average epochs write kept_epoch "average"): the epochs it averaged
        "averaged_epochs": json.dumps(meta["averaged_epochs"]) if meta.get("averaged_epochs") else
        (json.dumps(ke) if ke is not None and not isinstance(ke, int) else None), "kept_ser": meta.get("kept_ser"),
        "train_s": round(sum(ept.values()), 1) if ept else None,
        "steps_per_epoch": max((v.get("steps") or 0 for v in logeps.values()), default=0) or None,
        "vocab_size": len(vocab) or None, "vocab_sha1": vsha, "junk_tokens": junk,
        "lineage_source": lin.get("source") if lin.get("source") in ("meta.json", "state.pt", "unknown") else "backfill",
        "unfinished": MS.unfinished_note(md, meta, ms, epochs),
        "recipe_source": rsrc, "job": job, "job_how": how, "commit": (rec or {}).get("commit"),
        "log": reg.rel(log) if log.exists() else None,
        "trained": time.strftime("%Y-%m-%d %H:%M", time.localtime((md / "meta.json").stat().st_mtime))
        if (md / "meta.json").exists() else None}
    ep_rows = []
    per = meta.get("period_ser") or {}                 # I-079: {epoch: {period: SER}} (meta.json), else the log's lines
    for e in sorted({int(k) for k in eps_meta} | set(logeps)):
        lg = logeps.get(e, {})
        vs = eps_meta.get(str(e))
        bp = per.get(str(e)) or lg.get("by_period")
        ep_rows.append((name, e, lg.get("loss"), vs if vs is not None else lg.get("val_ser"), ept.get(str(e)),
                        lg.get("steps"), lg.get("s_per_step"),
                        "meta.json+log" if str(e) in eps_meta and lg else "meta.json" if str(e) in eps_meta else "log",
                        json.dumps(bp, sort_keys=True) if bp else None))
    lrows = []
    reads = []

    def walk(lv: dict, depth: int) -> None:
        for a in lv.get("ancestors") or []:
            via = "face_init" if a.get("model") and lv.get("face_init", "") and str(lv.get("face_init")).endswith(
                a["model"]) else "crnn_init"
            lrows.append((name, a.get("model"), depth, via, a.get("source"),
                          json.dumps([d.get("dir") if isinstance(d, dict) else d for d in a.get("data") or []])))
            reads.append(md.parent / a.get("model", "") / "meta.json")
            walk(a, depth + 1)
    walk(lin, 1)
    cols = lambda t: [c for c, _ in TABLES[t]]  # noqa: E731
    return ({"models": pd.DataFrame([row], columns=cols("models")),
             "epochs": pd.DataFrame(ep_rows, columns=cols("epochs")),
             "vocab": pd.DataFrame([(name, i, t, junk_token(t)) for i, t in enumerate(vocab)], columns=cols("vocab")),
             "lineage": pd.DataFrame(lrows, columns=cols("lineage"))},
            [p for p in [*reads, MS.init_encoder(md, init, init_kind)[0]] if p is not None and p.exists()])
