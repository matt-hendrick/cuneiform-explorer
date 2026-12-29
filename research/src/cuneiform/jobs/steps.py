"""The steps of a comparison job (IDEAS I-285): each checks its inputs against the recipe and the spec, resumes from
what exists, runs the existing script that does the work (a subprocess: train_face, face_infer, paired_ci, seed_gate,
mismatch_control, reg.py diff, batch_memory, sparse_redetect, the set reports), checks what it made, and stops on a
missing input or a failed check (rule 4; Ctx.stop). In a rehearsal the same checks run against stand-ins: the base
model for a model to train, the set's read of record for a new read (cuneiform.jobs.context)."""
from __future__ import annotations

import hashlib
import json
import re
import shlex
from functools import cache
from typing import TYPE_CHECKING, Any

from cuneiform.paths import code_state as CS
from .. import evalsets as E
from .. import pooled as PO
from .. import scorecache as SCC
from .. import widened_pairs as WP
from cuneiform.settings import feature_flags as FF
from .. import hostmem as HM
from .. import ondisk as OD
from .. import recipe as RP
from .. import recipefile as RF
from .. import runs as RU
from . import allow as AL
from . import detector as DT
from . import goldparse as GP
from . import trainrows as TR
from .rule import Pair
from . import spec as SP
from .. import ondisk_files as ODF
from .. import ondisk_vocab as ODV
from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    from cuneiform.registry.database import Registry
    from .context import Ctx
    from .spec import ReadSet, Spec
    from .trainrows import EnvOf

LIB_ROOT = REPO
TRAIN_FACE = "scripts/recog/train_face.py"
FACE_INFER, BUILD_CROPS, VIEW_SELECT = (     # the steps' modules, run as python -m (I-665)
    ("-m", "cuneiform.face_read"), ("-m", "cuneiform.crop_set_build"), ("-m", "cuneiform.view_select"))
WRONG_TABLET = re.compile(r"^conf>=0\.0: matched P=([\d.]+) R=([\d.]+) F1=([\d.]+) n=(\d+) \| "
                          r"mismatched P=([\d.]+) R=([\d.]+) F1=([\d.]+)", re.M)


def _script(rel: str) -> ModuleType:
    """A module of this checkout's scripts/ (model_done): reused, not reimplemented."""
    p = LIB_ROOT / rel
    return SP.exec_file(p, f"_jobs_{p.stem}")


@cache
def model_done_mod() -> ModuleType:
    return _script("scripts/dev/model_done.py")


@cache
def frozen() -> dict[str, list[str]]:
    return {c: ids for c, _r, ids, _s in E.frozen_sets()}


# ---- the recipe ------------------------------------------------------------------------------------------------------
class Recipe:
    """The period's recipe as this job uses it: the env arguments `recipe.py env` prints, per side and set."""

    def __init__(self, ctx: Ctx, spec: Spec | None, period: str = "") -> None:
        """SPEC's period and training exceptions, or (spec None) PERIOD's recipe as it stands (no exceptions)."""
        self.rec = ctx.recipe()
        self.excepts = spec.excepts if spec is not None else ()
        self.period = RP.period_of(self.rec, spec.period if spec is not None else period)

    def entries(self, side: str, set_code: str | None = None) -> dict:
        return RP.resolved(self.rec, self.period, side, set_code, self.excepts if side == "train" else ())

    def env_args(self, side: str, set_code: str | None = None) -> tuple[dict[str, str], tuple[str, ...]]:
        """(VAR=value, unset VARs) of RECIPE_<SIDE>_ENV, parsed from recipe.py's own output (RP.env_lines)."""
        excepts = self.excepts if side == "train" else ()
        lines = RP.env_lines(self.rec, self.period, side, set_code, excepts)
        line = next(ln for ln in lines if ln.startswith(f"RECIPE_{side.upper()}_ENV="))
        toks = shlex.split(shlex.split(line.split("=", 1)[1])[0]) if line.split("=", 1)[1] else []
        env, unset, i = {}, [], 0
        while i < len(toks):
            if toks[i] == "-u":
                unset.append(toks[i + 1]); i += 2
            else:
                k, v = toks[i].split("=", 1); env[k] = v; i += 1
        return env, tuple(unset)

    def value(self, side: str, key: str, set_code: str | None = None) -> Any:
        return self.entries(side, set_code)[key].get("value")


def check_recipe(ctx: Ctx, spec: Spec, rc: Recipe) -> None:
    """The recipe still says what the spec was written against (spec.expect), BASE is the model of record when the
    spec says so, the LM file is there with its SHA-1, and the code's gold parse and gold revision are the recipe's."""
    ctx.head("the recipe")
    for side, keys in spec.expect.items():
        for set_code in ([None] if side == "train" else [r.code for r in spec.reads]):
            ent = rc.entries(side, set_code)
            for k, want in keys.items():
                if k not in ent:
                    ctx.stop(f"expect {side} {k}: not a recipe key")
                    continue
                got = ent[k].get("value")
                ok = (side != "train" and GP.parse_moved_on(k, got, want)) or (RP._same(RF.key(k).kind, got, want)
                                                      if got is not None and want is not None else got == want)
                ctx.check(ok, f"recipe {spec.period} {side} {k} is {got!r}" + (f" on {set_code}" if set_code else "")
                          + f", the spec was written for {want!r}: rewrite the spec")
    model = rc.value("read", "MODEL")
    if spec.base_is_record:
        ctx.check(model == f"data/models/{spec.base}", f"the recipe's {spec.period} model is {model}, not "
                  f"{spec.base} (base_is_record): rewrite the spec")
    for r in spec.reads:
        e = rc.entries("read", r.code)["LM_PATH"]
        lm = e.get("value")
        if lm:
            p = ctx.path(lm)
            if ctx.check(p.is_file(), f"{r.code}: the recipe's LM {lm} is missing") and e.get("sha1"):
                h = hashlib.sha1(p.read_bytes()).hexdigest()
                ctx.check(h == e["sha1"], f"{lm}: SHA-1 {h[:10]}, the recipe pins {e['sha1'][:10]}")
    gp, gr = rc.value("read", "GOLD_PARSE"), rc.value("read", "GOLD_REVISION")
    GP.recipe_holds(ctx, spec, gp)          # the recipe's gold parse is the scorer's; the spec's expect holds under it
    ctx.check(gr == RU.GOLD_REVISION, f"runs.GOLD_REVISION {RU.GOLD_REVISION}, the recipe's {gr}")
    gold = ctx.path("data/gold")
    for r in spec.reads:
        ids = frozen().get(r.code)
        if not ctx.check(ids is not None, f"{r.code} is no frozen set") or ids is None:     # (the second: for ty)
            continue
        try:
            at = RU.gold_revision_of(ids, gold_dir=gold)
        except ValueError as e:
            ctx.stop(f"{r.code} gold: {e}")
            continue
        ctx.check(at == gr, f"{r.code}: the gold files are at revision {at}, the recipe's {gr} "
                  "(scripts/data/gold_revision.py apply)")
    ctx.say(f"recipe {spec.period}: model {model}; gold parse {gp}, gold revision {gr} (code and gold files agree)"
            + (f"; exceptions {', '.join(spec.excepts)}" if spec.excepts else ""))


# ---- preconditions ---------------------------------------------------------------------------------------------------
def check_requirements(ctx: Ctx, spec: Spec) -> None:
    ctx.head("preconditions")
    for q in spec.requires:
        if q.file:
            ctx.bench_file(q.file, q.why)
        elif q.constant:
            GP.constant_holds(ctx, spec, q)        # atf.GOLD_PARSE: a later version may hold (I-400)
        elif q.grep:
            ctx.code_grep(*q.grep, q.why)
        elif q.argv is not None:
            ctx.run(list(q.argv), writes=q.writes, what=q.why)
        else:                                       # an empty file, constant or grep (validate counts None only)
            ctx.stop(f"requirement {q.why!r}: names nothing to check")
    for job, allowed in spec.requires_verdicts:
        f = ctx.path(f"logs/{job}.verdict.json")
        if not f.is_file():                  # an old verdict the archive moved (logs/archive/<yyyy-mm>/, IDEAS I-352)
            from cuneiform.paths import repo_files as AR
            f = AR.log_file(f.name, ctx.root)
        if not ctx.check(f.is_file(), f"{f.relative_to(ctx.root)} missing: job {job} has no verdict"):
            continue
        try:
            v = OD.JobVerdict.read(f).verdict
        except OD.RecordError as e:
            ctx.stop(f"job {job}'s verdict file: {e}")
            continue
        ctx.check(v in allowed, f"job {job}'s verdict is {v}, not one of {allowed}")


def data_pids(ctx: Ctx, d: str) -> set[str] | None:
    p = ctx.path(d) / "index.jsonl"
    if not ctx.check(p.is_file(), f"{d}/index.jsonl missing"):
        return None
    with open(p, encoding="utf-8") as f:
        return {json.loads(ln)["pid"] for ln in f if ln.strip()}


def built_by_job(ctx: Ctx, spec: Spec, d: str) -> bool:
    """A data dir the job builds itself (Spec.pseudo.faces, I-355) that a plan or a rehearsal finds missing: named,
    not checked (the run builds it before these checks)."""
    return (not ctx.live and spec.pseudo is not None and d == spec.pseudo.faces
            and not (ctx.path(d) / "index.jsonl").is_file())


def check_data(ctx: Ctx, spec: Spec, env_of: EnvOf) -> None:
    """Every data dir exists, and no arm trains a training exclusion: each arm's training rows are train_face's own
    (trainrows.TRAINED_CODE: batch_memory.training_rows with the arm's env, the split included), so a tablet is cleared only by
    the split the arm will train with, never by BASE's val_pids (until 2026-12-03 an exclusion in BASE's val split was
    assumed held out by the arm too, which a VAL_SPLIT_FROM-less arm on rebuilt data, or another period's split, need
    not do: IDEAS I-445). The stale control set of 2026-11-29 (K.6116, an na-test twin, in faces_nb2tt) stopped a job
    after it was queued. A set evalsets.LEGACY_FACE_SETS names is reported, not stopped. Every EXCLUDE_PIDS file names
    training exclusions only. A plan lists the check; a rehearsal and a run compute it."""
    ctx.head("training data")
    TR.check_exclude_files(ctx, spec)
    for a in spec.arms:
        ready = True
        for d in a.data:
            if built_by_job(ctx, spec, d):
                ctx.say(f"{a.role}: {d}: built by the job (pseudo-labels), checked in the run")
                ready = False
                continue
            ids = data_pids(ctx, d)
            if ids is None:
                ready = False
                continue
            ctx.say(f"{a.role}: {d}: {len(ids)} tablets")
        if ready:
            TR.trained_exclusions(ctx, spec, a, env_of)
        else:
            ctx.say(f"{a.role}: its training rows (train_face's own split) are checked once all its data exist")
    long_bands_check(ctx, spec)


def long_bands_check(ctx: Ctx, spec: Spec) -> None:
    """Every arm's data dirs were built with the long-bands behaviour that runs today (recipe.long_bands_of_dirs: a
    dir's drops.json, else its entry in benchmark/long_bands_provenance_v0.json): the trained model's recipe check
    (train) reads the same and would stop after training on an unknown or "off" (I-321, 2026-12-01: mp-face-04m)."""
    want = FF.BEHAVIOURS["long_bands"].version
    for a in spec.arms:
        dirs = [d for d in a.data if not built_by_job(ctx, spec, d)]
        v, how = RP.long_bands_of_dirs(dirs, ctx.path("data"), LIB_ROOT)
        if ctx.check(v == want, f"{a.role}: behaviour long_bands of its data is {RP._shown_value(v)}, not {want} "
                     f"({how}): the trained model's recipe check would stop after training; record the dirs' build "
                     f"in {RP.LONG_BANDS_FILE} with its evidence, or rebuild them"):
            ctx.say(f"{a.role}: behaviour long_bands {v} ({how})")


def epochs_of(ctx: Ctx, spec: Spec, role: str) -> int:
    """The epochs the ROLE arm trains: Train.epochs, or the control's matched epochs (Train.match_steps, I-355) once
    match_steps has counted them."""
    return ctx.role_epochs.get(role, spec.train.epochs)


def match_steps(ctx: Ctx, spec: Spec, env_of: EnvOf) -> None:
    """Train.match_steps (I-355): the control's epochs, round(epochs x the arm's steps an epoch / the control's), so
    that both take the same optimiser steps; each count is train_face's own (batch_memory.py's replay of one epoch at
    the first seed, its "nb"; the JSON is reused on a resume, so a restarted job trains the same epochs). Never fewer
    than Train.epochs. A plan or a rehearsal without the arm's data names it and leaves Train.epochs."""
    ctx.head("matched steps: the control's epochs (Train.match_steps)")
    seed = spec.train.seeds[0]
    nb = {}
    for a in (spec.arm, spec.control):
        m = a.models[seed]
        js = f"logs/{ctx.job}-steps-{m}.json"
        if ctx.path(js).is_file():
            ctx.say(f"{js} exists: reused")
        elif any(built_by_job(ctx, spec, d) for d in a.data):
            ctx.say(f"{a.role}: its data is built by the job: the steps are counted in the run")
            continue
        else:
            env, unset = env_of(a, seed)
            ctx.run(["scripts/recog/batch_memory.py", ",".join(a.data), f"data/models/{m}", "1", "-",
                     f"data/models/{spec.base}", "--json", js], env, unset,
                    writes=f"{js} (a CPU replay of one epoch: its steps)", what=f"batch_memory steps {a.role}")
        if ctx.path(js).is_file():
            nb[a.role] = json.loads(ctx.path(js).read_text(encoding="utf-8"))["nb"]
    if len(nb) < 2:
        if ctx.live:
            ctx.stop("matched steps: no step count for both arms")
        else:
            ctx.say(f"the control's epochs: counted in the run (the stand-ins train {spec.train.epochs})")
        return
    e = max(spec.train.epochs, round(spec.train.epochs * nb["arm"] / nb["control"]))
    ctx.role_epochs["control"] = e
    ctx.say(f"steps an epoch: arm {nb['arm']}, control {nb['control']}: the control trains {e} epochs "
            f"({e * nb['control']} steps), the arm {spec.train.epochs} ({spec.train.epochs * nb['arm']} steps)")


def model_state(ctx: Ctx, name: str) -> int:
    """scripts/dev/model_done.py's status: 0 finished, 1 not trained yet, 2 FAILED or unreadable (never reused)."""
    return model_done_mod().status(ctx.models() / name)[0]


def check_model(ctx: Ctx, spec: Spec, name: str, standin: bool = False) -> dict | None:
    """A finished model: readable meta.json, kept SER below the rule's max, a clean vocabulary, a clean lineage for
    every read and guard set. Returns its meta."""
    from cuneiform.registry.model_history import junk_token
    st, msg = model_done_mod().status(ctx.models() / name)
    if not ctx.check(st == 0, msg):
        return None
    meta = CS.check_in_job(ctx, ctx.standin if standin else ctx.stop, name,      # made from committed code (I-393)
                           OD.ModelMeta.read(ctx.models() / name / "meta.json").as_dict())
    ser = meta.get("kept_ser", meta.get("best_ser"))
    ctx.check(ser is not None and ser < spec.rule.max_kept_ser,
              f"{name}: kept SER {ser}: not a model to continue or compare (rule 6)")
    v = ODV.VocabFile.read(ctx.models() / name / "vocab.json")
    junk = [t for t in v if junk_token(t)]
    ctx.check(not junk, f"{name}: garbled vocabulary {junk[:5]} (cp1252, FINDINGS §86 item 75)")
    for code in [r.code for r in spec.reads] + list(spec.guard_sets):
        why = E.lineage_problem(ctx.models() / name, frozen()[code], unknown_ok=False)
        ctx.check(why is None, f"{name} on {code}: {why}")
    ctx.say(f"{name}: kept SER {ser:.4f}, vocab {len(v)}, clean; lineage clean for "
            + ", ".join([r.code for r in spec.reads] + list(spec.guard_sets)) + (" (stand-in)" if standin else ""))
    return meta


# ---- the allow lists, before training --------------------------------------------------------------------------------
@cache
def _registry(root: str) -> Registry:
    from cuneiform.registry.database import Registry
    return Registry(root=root, quiet=True)


def registry_row(ctx: Ctx, model: str) -> dict | None:
    df = _registry(str(ctx.root)).df("SELECT * FROM models WHERE model = ?", [model])
    return None if df.empty else df.iloc[0].to_dict()


def predict_diffs(ctx: Ctx, spec: Spec, rc: Recipe, env_of: EnvOf) -> dict[str, dict[str, str]]:
    """The allow list of every BASE -> model diff (stage_allow + the recipe's later adoptions), and reg.py diff's
    verdict predicted from the base's registry row and the commands this job will issue: a field that would fail
    after hours of training stops now. Returns {model: allow}."""
    ctx.head("reg.py diff allow lists, predicted before training")
    base = registry_row(ctx, spec.base)
    out = {}
    if not ctx.check(base is not None, f"{spec.base}: no registry row (reg.py models)") or base is None:   # (ty)
        return out
    q = AL.question_allow(spec)
    ctx.say(f"question (control -> arm): --allow {AL.allow_arg(q) or '(none)'}")
    for f, why in q.items():
        ctx.say(f"  {f}: {why}")
    for a in spec.arms:
        for seed in spec.seeds_all():
            m = a.models[seed]
            env, unset = env_of(a, seed)
            plan = AL.planned_row(m, a.data, spec.base, env, unset, epochs_of(ctx, spec, a.role))
            allow = AL.stage_allow(spec, a.role)
            adopted, probs = AL.adoption_allow(rc.rec, rc.period, base, plan)
            allow.update(adopted)
            out[m] = allow
            named = dict(spec.stage_allow)               # a field the spec names with its reason is allowed
            for p in [p for p in probs if p.split(":", 1)[0] not in named]:
                ctx.stop(f"{spec.base} -> {m}: {p}")
            if seed != spec.seeds_all()[0]:
                continue                                  # the other seeds' rows differ only in the seed
            ctx.say(f"stage ({spec.base} -> {m}): --allow {AL.allow_arg(allow)}")
            for f, why in adopted.items():
                ctx.say(f"  {f}: {why}")
            for status, line in AL.predict(base, plan, allow):
                if status == "STOP":
                    ctx.stop(f"reg.py diff {spec.base} {m}: {line}")
                elif status == "allowed":
                    ctx.say(f"  ok {line}")
    return out


# ---- CPU steps before training ---------------------------------------------------------------------------------------
def memory_preflight(ctx: Ctx, spec: Spec, env_of: EnvOf) -> None:
    """batch_memory.py replays the arm's batches on the CPU (train_face's command line and environment); the job
    stops above spec.peak_max_gb, else the predicted peak is a log line; it stops when the predicted host memory
    passes what the machine can give a GPU job, or the encoder's plan cache was never measured (cuneiform.hostmem).
    Resumes: an existing --json is reused."""
    for role in spec.memory_arms:
        a = spec.control if role == "control" else spec.arm
        seed = spec.train.seeds[0]
        m = a.models[seed]
        js = (spec.memory_json or f"logs/{ctx.job}-batchmem-{{model}}.json").format(model=m)
        ctx.head(f"memory preflight: {m}")
        env, unset = env_of(a, seed)
        if ctx.path(js).is_file() and ctx.live:
            ctx.say(f"{js} exists: reused")
        else:
            ctx.run([("scripts/recog/batch_memory.py"), ",".join(a.data), f"data/models/{m}", str(epochs_of(ctx, spec, role)),
                     "-", f"data/models/{spec.base}", "--json", js], env, unset,
                    writes=f"{js} (a CPU replay, ~minutes; a rehearsal leaves it to the job)", what="batch_memory")
        if not ctx.path(js).is_file():
            if ctx.live:
                ctx.stop(f"{js} missing after batch_memory")
            continue
        jd = json.loads(ctx.path(js).read_text(encoding="utf-8"))
        gb = max(e["gb"] for e in jd["epochs"])
        hok, hline = HM.replay_check(jd)          # the host-memory estimate (I-081 profile): refused above the budget
        ctx.say(f"{m}: {hline}")
        ctx.check(hok, f"{m}: {hline}")
        ctx.say(f"{m}: predicted peak allocated {gb:.2f} GB" + (f" (limit {spec.peak_max_gb})" if spec.peak_max_gb
                                                                 else " (diagnostic: no limit in the spec)"))
        if spec.peak_max_gb is not None:
            ctx.check(gb <= spec.peak_max_gb, f"{m}: predicted peak {gb:.2f} GB > {spec.peak_max_gb} GB")


def vf_inputs(ctx: Ctx, r: ReadSet | SimpleNamespace, rc: Recipe | None) -> tuple[str, str]:
    """A set's inputs under the view filter (ReadSet.vf_build, I-330; always on since I-338: build_crops.py applies
    it and names it in faces.json's builder): the crops and the detector over them (sparse_redetect.py full), each only
    when missing; returns (crops, plain boxes) for the sparse re-detection. R: a ReadSet, or a test read's set
    (testread.prepare_sets); RC is not read (the test reads pass None)."""
    assert r.vf_build is not None, f"{r.code}: vf_inputs is called for a set with a vf_build"
    name, photos, quality = r.vf_build
    din, dout = f"data/ext/detr_in/{name}", DT.recipe_box_dir(f"data/ext/detr_out/{name}")
    vf = FF.BEHAVIOURS["view_filter"].version
    ctx.check(r.detr_dir == f"{dout}_up2" and not r.redetect_base and r.faces_dir in (None, din),
              f"{r.code}: with vf_build, detr_dir is {dout}_up2 and faces_dir {din} or live")
    fj = ctx.path(din) / "faces.json"
    if fj.is_file():
        b = json.loads(fj.read_text(encoding="utf-8")).get("builder") or ""
        ctx.check(f"VIEW_FILTER={vf}" in b, f"{din} was built by {b!r}, not with VIEW_FILTER={vf}")
        ctx.say(f"{din}: built with VIEW_FILTER={vf} already")
    else:
        ctx.head(f"{r.code}: crops under VIEW_FILTER={vf}")
        ctx.run([*BUILD_CROPS, r.source, name], {"PHOTOS": photos, "QUALITY": quality},
                writes=f"{din} (the crops under VIEW_FILTER={vf})", what=f"build_crops {name}")
    DT.full_detection(ctx, din, dout, f"detector {name}")
    return din, dout


def check_read_inputs(ctx: Ctx, label: str, model: str | tuple[str, ...], source: str, env: dict, unset: tuple = (),
                      *photos: str) -> bool:
    """The reader's own check of one read's inputs before any GPU time (IDEAS I-338, 2026-12-01): face_infer with
    INPUTS_ONLY=1 and the read's env (its recipe read env and inputs) runs every input gate (the view filter of saved
    crops, the faces or photos, the edge set, the envelope inputs, the detector output at each saved crop's size) on
    the CPU and exits before the model loads, writing nothing. A refusal stops the job (rehearse: listed). The check
    mode is looked for in this library's own checkout (an older face_infer without it would read in full)."""
    if "INPUTS_ONLY" not in (fi := LIB_ROOT / "src/cuneiform/face_read_inputs.py").read_text(encoding="utf-8"):
        ctx.stop(f"{fi}: no INPUTS_ONLY check mode")
        return False
    env = {**env, "INPUTS_ONLY": "1", "CUDA_VISIBLE_DEVICES": "-1"}
    unset = tuple(sorted((set(unset) | {"RESUME"}) - set(env)))
    cmd = (*FACE_INFER, model) if isinstance(model, str) else model  # pinned backlog preflight includes the model
    rc, text = ctx.run([*cmd, source, GP.check_read_name(source, frozen()), *photos], env, unset, capture=True, check=False,
                       what=f"face_infer INPUTS_ONLY {label}")
    if rc:
        last = [ln for ln in text.splitlines() if ln.strip()][-1:] or [f"exit {rc}"]
        ctx.stop(f"{label}: face_infer refuses the read's inputs: {last[0]}")
        return False
    return True


def edges_env(code: str, faces_dir: str | None, legacy: str | None = None) -> dict:
    """The read env a set needs for the edge read (cuneiform.edges, I-340; unconditional): EDGES_DIR, the edge set
    build_crops.py writes beside the saved crops FACES_DIR (edges.edges_dir), where the set's period reads edges
    (edges.TABLE); {} for a live cut (its strips are cut at read time), for a period that reads none, or under a legacy
    override LEGACY that turns the edge read off. A set in no recipe period stops (KeyError)."""
    from .. import edges as ED
    from cuneiform.settings import edge_versions as EDV
    ver = ED.version({FF.LEGACY_ENV: legacy} if legacy else {})
    period = RP.period_of_set(RP.load(LIB_ROOT), code)
    if not ver or not faces_dir or not EDV.surfaces(period, ver):
        return {}
    return {"EDGES_DIR": ED.edges_dir(faces_dir)}


def edges_inputs(ctx: Ctx, code: str, faces_dir: str | None, built: bool = False, legacy: str | None = None) -> dict:
    """Check that a read of CODE has the edge set it needs (edges_env): its edges.json exists, or the job builds it with
    the crops (BUILT: build_crops.py writes both). Returns edges_env's env."""
    from cuneiform.settings import edge_versions as EDV
    env = edges_env(code, faces_dir, legacy)
    if not env or faces_dir is None:                  # (an env names faces_dir's edge set: never with none)
        return env
    d = env["EDGES_DIR"]
    if (ctx.path(d) / "edges.json").is_file():
        ctx.say(f"{d}: the edge set of {faces_dir} ({code}) exists")
    elif built and not (ctx.path(faces_dir) / "faces.json").is_file():
        ctx.say(f"{d}: built by the job with {faces_dir} (build_crops.py writes the edge set with every face set)")
    else:
        surf = EDV.surfaces(RP.period_of_set(RP.load(LIB_ROOT), code), FF.BEHAVIOURS["edges"].version)
        ctx.check(False, f"{d}/edges.json missing: {code} reads edges ({','.join(surf)}) from saved crops "
                         f"{faces_dir}, which were built without their edge set; rebuild them under a new name with "
                         f"python -m cuneiform.crop_set_build (it writes <name>_edges beside them)")
    return env


def envelope_env(runs_dir: Path, source: str, code: str | None = None) -> dict:
    """The read env a set needs for the envelope read (cuneiform.envelope, I-329; unconditional since I-338): {} when
    no tablet of the set may have an envelope photo (no CDLI 2026 envelope asset record, no HEAD photo), else
    ENVELOPE_DIR / ENVELOPE_DETR_DIR, the crop set and the detector output a job builds for the source run
    (envelope_inputs; envelope.input_dirs, the box folder named for the detector: detector.recipe_box_dir). The
    tablets: the frozen set CODE's (the source run is made from it, and a
    plan runs before the job makes it), else runs/SOURCE's; neither stops (KeyError: never read as 'no envelope')."""
    from .. import envelope as EV
    fz = frozen()
    if code in fz:
        pids = sorted(fz[code])
    else:
        from cuneiform.paths import repo_files as AR
        d = AR.run_dir(source, runs=runs_dir) / "tablets"
        if not d.is_dir():
            raise KeyError(f"{d} missing: the envelope candidates of {source} are unknown")
        pids = sorted(p.name for p in d.iterdir())
    if not EV.candidates(pids):
        return {}
    din, dout = EV.input_dirs(source.lstrip("_"))
    return {EV.DIR_ENV: din, EV.DETR_ENV: DT.recipe_box_dir(dout)}


def envelope_inputs(ctx: Ctx, code: str, source: str) -> dict:
    """The envelope inputs of one set's reads, each step only when missing: HEAD of the candidates' _e photos, the
    photos fetched, the envelope crop set (envelope_photos.py crops), the eBL detector over it (detector.full_detection:
    on cuda). Returns envelope_env's env (empty: the set has no candidate)."""
    from .. import envelope as EV
    try:
        env = envelope_env(ctx.runs(), source, code)
    except KeyError as e:
        ctx.stop(str(e))
        return {}
    if not env:
        ctx.say(f"{code}: no tablet with an envelope asset record or photo: no envelope read")
        return env
    din, dout = env[EV.DIR_ENV], env[EV.DETR_ENV]
    ctx.head(f"{code}: envelope inputs ({din}, {dout})")
    if (ctx.root / din / "faces.json").is_file():
        ctx.say(f"{din}: built already")
    else:
        ctx.run(["scripts/data/envelope_photos.py", "head", "--run", source],
                writes="data/ext/cdli_envelope/heads.jsonl (HEAD of the candidates' _e photos, CDLI, 2/s)",
                what=f"envelope head {code}")
        ctx.run(["scripts/data/envelope_photos.py", "fetch", "--run", source],
                writes="data/ext/cdli_envelope/photos (the _e photos CDLI serves)", what=f"envelope fetch {code}")
        ctx.run(["scripts/data/envelope_photos.py", "crops", source, din],
                writes=f"{din} (the envelope crop set)", what=f"envelope crops {code}")
    DT.full_detection(ctx, din, dout, f"detector {source}_env")
    return env


def detr_inputs(ctx: Ctx, spec: Spec, rc: Recipe | None = None) -> None:
    """Each set's DETR_DIR: re-detected sparse faces (detector.redetect: sparse_redetect.py run, the detector on the
    recipe's REDETECT_DEVICE) when missing, or an existing one checked against the base it was made from and the
    detector's backend (detector.check_backend). A set with vf_build first gets its crops and detector boxes under
    the view filter (vf_inputs). Every set's envelope inputs (envelope_inputs; none for a set with no envelope
    candidate)."""
    for r in spec.reads:
        envelope_inputs(ctx, r.code, r.source)
        edges_inputs(ctx, r.code, r.faces_dir, built=bool(r.vf_build))
        rd = ctx.path(r.detr_dir) / "redetect.json"
        if r.vf_build:
            if rc is None:
                ctx.stop(f"{r.code}: vf_build needs the recipe")
                continue
            din, dout = vf_inputs(ctx, r, rc)
            if rd.is_file():
                ctx.say(f"{r.detr_dir}: re-detected already")
                DT.check_backend(ctx, r.detr_dir)
                continue
            DT.redetect(ctx, [din, dout], r.detr_dir, f"sparse_redetect {r.code}")
            continue
        if r.redetect_base:
            if ctx.check(rd.is_file(), f"{r.detr_dir}/redetect.json missing (made from {r.redetect_base})"):
                b = json.loads(rd.read_text(encoding="utf-8")).get("base_dir")
                ctx.check(b == r.redetect_base, f"{r.detr_dir} was re-detected from {b}, not {r.redetect_base}")
                DT.check_backend(ctx, r.detr_dir)
            continue
        if not r.redetect:
            ctx.check(ctx.path(r.detr_dir).is_dir(), f"{r.detr_dir} missing")
            DT.check_backend(ctx, r.detr_dir)
            continue
        din, dout = r.redetect
        nin = len(list(ctx.path(din).glob("*.jpg")))
        nout = len(list(ctx.path(dout).glob("*.json")))
        ctx.check(nin > 0 and nin == nout, f"{dout} detector output incomplete: {nout} of {nin}")
        if rd.is_file():
            ctx.say(f"{r.detr_dir}: re-detected already")
            DT.check_backend(ctx, r.detr_dir)
            continue
        ctx.head(f"sparse faces re-detected: {r.code}")
        DT.redetect(ctx, [din, dout], r.detr_dir, f"sparse_redetect {r.code} (cpu ~10-20 min, cuda ~1-2)")
        if ctx.live:
            ctx.check(rd.is_file(), f"{rd.relative_to(ctx.root)} missing: the merge did not finish")


# ---- training --------------------------------------------------------------------------------------------------------
def train(ctx: Ctx, spec: Spec, role: str, seed: int, env_of: EnvOf, rc: Recipe) -> str:
    """Train (or resume: a finished model is kept; a FAILED one stops) the ROLE arm's model for SEED, then check it:
    init, data dirs, keep and kept epoch, channels_last, blank_init, SER, val split, vocabulary, lineage, recipe."""
    a = spec.control if role == "control" else spec.arm
    m = a.models[seed]
    ctx.head(f"train {m} ({role}, seed {seed})")
    env, unset = env_of(a, seed)
    log = ctx.path(f"logs/train_{m}.log")
    st = model_state(ctx, m)
    if st == 2:
        ctx.stop(model_done_mod().status(ctx.models() / m)[1])
    elif st == 0:
        ctx.say(f"{m}: finished: resumed (not retrained)")
    for _ in range(spec.train.tries if st == 1 else 0):
        ctx.run([TRAIN_FACE, ",".join(a.data), f"data/models/{m}", str(epochs_of(ctx, spec, role)), "-",
                 f"data/models/{spec.base}"], env, unset, log=log, check=False,
                writes=f"data/models/{m} (training, GPU)")
        if not ctx.live or model_state(ctx, m) != 1:
            break
    if ctx.mode == "plan":
        return m
    if ctx.mode == "rehearse":
        ctx.say(f"stand-in for {m}: {spec.base}")
        check_model(ctx, spec, spec.base, standin=True)
        return m
    if model_state(ctx, m) != 0:
        ctx.stop(f"{m} not trained ({model_done_mod().status(ctx.models() / m)[1]})")
    meta = check_model(ctx, spec, m)
    assert meta is not None, "check_model stops a run on a model not finished"
    for k in ("lineage", "val_pids"):
        if k not in meta:
            ctx.stop(f"{m}: meta.json has no {k}")
    lin = json.loads(meta["lineage"]) if isinstance(meta["lineage"], str) else meta["lineage"]
    ctx.check(lin.get("face_init") == f"data/models/{spec.base}", f"{m}: face_init {lin.get('face_init')}")
    dirs = [x.get("dir") for x in lin.get("data") or []]
    ctx.check(dirs == list(a.data), f"{m}: data {dirs}, the spec's {list(a.data)}")
    keep = env.get("KEEP")
    ctx.check(meta.get("keep") == keep, f"{m}: keep {meta.get('keep')}, the job passed {keep}")
    if keep == "last":
        ctx.check(meta.get("kept_epoch") == epochs_of(ctx, spec, role), f"{m}: kept epoch {meta.get('kept_epoch')}")
    ctx.check(bool(meta.get("channels_last")) == FF.on("channels_last", env),
              f"{m}: channels_last {meta.get('channels_last')}, the job's behaviour {FF.behaviour('channels_last', env)}")
    ctx.check((meta.get("blank_init") or {}).get("rule", "none") == spec.train.blank_init,
              f"{m}: blank_init {meta.get('blank_init')}")
    ref = set(OD.ModelMeta.read(ctx.models() / spec.base / "meta.json").as_dict()["val_pids"])
    vp = set(meta["val_pids"])
    per = AL.periods_of(a) if spec.train.val_split == "period" else None
    if per:                                           # PERIODS: BASE's split within the period's own dirs
        own = set().union(*(data_pids(ctx, d) or set() for d, p in zip(a.data, per.split(",")) if p == spec.period))
        ctx.check(vp & own == ref, f"{m}: val split within the {spec.period} dirs differs from {spec.base}'s "
                  f"({len((vp & own) ^ ref)} tablets)")
        ctx.say(f"{m}: val split {spec.base}'s {len(ref)} {spec.period} tablets + {len(vp - own)} of the other "
                "periods' own splits")
    elif spec.train.val_split in ("same", "period"):
        ctx.check(vp == ref, f"{m}: val split differs from {spec.base}'s ({len(vp ^ ref)} tablets)")
    else:
        ctx.check(vp <= ref, f"{m}: val split is not inside {spec.base}'s")
    lines, _status = RP.check(m, spec.period, None, spec.excepts, runs_dir=ctx.runs(), models_dir=ctx.models(),
                             data_root=ctx.path("data"), root=LIB_ROOT)
    ok = {d.var for d in [*spec.train.deviations, *a.deviations]}
    # XX: a deviation; "? ": a setting the new model did not record (train_face records its recipe: rule 4)
    bad, kept = RP.drop_inherited([ln.strip() for ln in lines if ln.startswith(("  XX", "  ? "))
                                   and not any(f" {RP_key(v)}:" in ln for v in ok)],
                                  RP.check(spec.base, spec.period, None, spec.excepts, runs_dir=ctx.runs(),
                                           models_dir=ctx.models(), data_root=ctx.path("data"), root=LIB_ROOT)[0],
                                  set(a.data) - {x.get("dir") for x in OD.ModelMeta.read(
                                      ctx.models() / spec.base / "meta.json").as_dict().get("lineage", {}).get("data") or []})  # none: all added (stricter)
    ctx.say("\n".join([*lines, *(f"  (mixed stamps, not this job's doing: {k[2:].split(':')[0].strip()})"
                                  for k in kept)]))
    ctx.check(not bad, f"{m}: off the recipe (or unrecorded) beyond the spec's deviations: {bad}")
    ctx.say(f"{m}: SER by epoch " + " ".join(f"{e}:{x:.3f}" for e, x in OD.ModelMeta.from_dict(meta).curve())
            + f"; n_train {meta.get('n_train')}")
    return m


def RP_key(var: str) -> str:
    """The recipe KEY whose variable is VAR (RP.KEYS), else VAR."""
    return next((k for k, d in RP.KEYS.items() if d.var == var), var)


# ---- reads -----------------------------------------------------------------------------------------------------------
def read_env(spec: Spec, rc: Recipe, code: str, runs_dir: Path | None = None) -> tuple[dict, tuple]:
    """The recipe's read env for CODE, the set's inputs (the saved crops' edge set where the period reads edges),
    RESUME=1, and (with RUNS_DIR) its envelope inputs."""
    r = spec.read_set(code)
    env, unset = rc.env_args("read", code)
    if r.faces_dir:
        env["FACES_DIR"] = r.faces_dir
    env.update(edges_env(code, r.faces_dir))
    env["DETR_DIR"] = r.detr_dir
    env["RESUME"] = "1"
    if runs_dir is not None:
        env.update(envelope_env(runs_dir, r.source, code))
    return env, unset


def read_input_checks(ctx: Ctx, spec: Spec, rc: Recipe) -> None:
    """Every read set's inputs checked by face_infer itself (check_read_inputs) after detr_inputs and before anything
    trains, with the env its reads use: a base read the job keeps (already scored) would otherwise leave the first
    check of the inputs to the control's read, after its training. A rehearsal checks the sets whose inputs exist
    and names the others (checked in the run, after their build)."""
    ctx.head("the read inputs, as face_infer checks them (INPUTS_ONLY)")
    for r in spec.reads:
        missing = [p for p in (f"runs/{r.source}/tablets", r.detr_dir, r.faces_dir) if p and not ctx.path(p).exists()]
        if ctx.mode == "rehearse" and missing:
            ctx.say(f"{r.code}: checked in the run, after its build ({', '.join(missing)} not made yet)")
            continue
        try:
            env, unset = read_env(spec, rc, r.code, ctx.runs())
        except KeyError as e:
            ctx.stop(str(e))
            continue
        check_read_inputs(ctx, r.code, f"data/models/{spec.base}", r.source, env, unset)


def record_run(code: str) -> str:
    """The rehearsal's stand-in for a read of CODE: its read of record; for a forward version still pending its first
    read (evalsets.FORWARD_OF, IDEAS I-275, I-325), the read of record of the nearest set it comes from that has one
    (evalsets.forward_chain: ob-genres-valv3 -> ob-genres-valv2, pending too -> ob-genres-val), which holds every tablet
    of the version and a few more (check_run lists that as a stand-in difference)."""
    from .. import records as RC
    recs = RC.records()
    for c in E.forward_chain(code):
        if (recs.get(c) or {}).get("run"):
            return recs[c]["run"]
    raise KeyError(f"{code} has no read of record (benchmark/reads_of_record.json), nor has any set it is a forward "
                   f"version of: no stand-in for its reads")


def read(ctx: Ctx, spec: Spec, rc: Recipe, model: str, code: str) -> str:
    """Read SET with MODEL (face_infer, RESUME=1: a finished run is kept, a partial one resumed), score it, and check
    the run: model, device, crop route, sparse re-detection, gold parse and revision, the frozen set's tablets, the
    tablets at F1 0 (rule 6). Returns the run name whose scores the comparisons use (a stand-in when rehearsing)."""
    r = spec.read_set(code)
    run = spec.run_name(code, model)
    ctx.head(f"read {run}")
    env, unset = read_env(spec, rc, code)
    done = _scored(ctx, run, model, code)
    if done:
        GP.keep_read_current(ctx, run)        # scored under an older gold parse: re-scored on CPU (I-400)
    else:
        try:                                          # the envelope read (I-329; always on since I-338)
            env.update(envelope_env(ctx.runs(), r.source, code))
        except KeyError as e:
            ctx.stop(str(e))
        ctx.run([*FACE_INFER, f"data/models/{model}", r.source, run], env, unset,
                writes=f"runs/{run} (a GPU read)", what=f"face_infer {run}")
        ctx.run(["-c", "import sys; sys.path.insert(0, 'src'); from cuneiform import runs; runs.score_run(sys.argv[1])",
                 run], writes=f"runs/{run}/summary.json", what=f"score {run}")
    use = run
    if ctx.mode == "rehearse":
        use = record_run(code)
        ctx.say(f"stand-in for {run}: {use} (the read of record of {code}, or of its base while {code} is pending)")
    if ctx.mode != "plan":
        check_run(ctx, spec, rc, use, code, model, standin=use != run)
    wrong_tablet(ctx, spec, use)
    if r.report:
        ctx.run([r.report, use], writes=f"runs/{use}/report_*.json (the set report)" if use != run else None,
                what=f"set report {r.report}")
    return use


def _scored(ctx: Ctx, run: str, model: str, code: str) -> bool:
    d = ctx.run_dir(run)
    if not (d / "summary.json").is_file() or not (d / "config.json").is_file():
        return False
    cfg = OD.RunConfig.read(d / "config.json").as_dict()
    sm = ODF.RunSummary.read(d / "summary.json").as_dict()
    return cfg.get("model") == f"data/models/{model}" and set(sm["sign"]["per_tablet"]) == set(frozen()[code])


def check_run(ctx: Ctx, spec: Spec, rc: Recipe, run: str, code: str, model: str, standin: bool) -> None:
    say = ctx.standin if standin else ctx.stop
    d = ctx.run_dir(run)
    if not ctx.check((d / "summary.json").is_file(), f"runs/{run}/summary.json missing: not scored"):
        return
    cfg = CS.check_in_job(ctx, say, run, OD.RunConfig.read(d / "config.json").as_dict())   # committed code (I-393)
    sm = ODF.RunSummary.read(d / "summary.json").as_dict()
    r = spec.read_set(code)
    if cfg.get("model") != f"data/models/{model}":
        say(f"{run}: model {cfg.get('model')}, not data/models/{model}")
    if cfg.get("device") != "cuda":
        say(f"{run}: read on {cfg.get('device')}, not cuda")
    gp, gr = rc.value("read", "GOLD_PARSE"), rc.value("read", "GOLD_REVISION")
    if sm.get("gold_parse", "v0") != gp:
        say(f"{run}: scored under gold parse {sm.get('gold_parse', 'v0')}, the recipe's {gp}")
    if RU.summary_gold_revision(sm) != gr:
        say(f"{run}: scored under gold revision {RU.summary_gold_revision(sm)}, the recipe's {gr}")
    di = cfg.get("detr_inputs") or {}
    if di.get("sparse_redetect") is not True:    # always on since I-338 (behaviour sparse_redetect)
        say(f"{run}: sparse_redetect {di.get('sparse_redetect')}: read on plain detector boxes (re-detected since I-338)")
    route = (cfg.get("crop_route") or {}).get("route") if isinstance(cfg.get("crop_route"), dict) else \
        cfg.get("crop_route")
    if route is not None and not str(route).startswith(r.crop_route):
        say(f"{run}: crop route {route}, the spec's {r.crop_route}")
    pt = sm["sign"]["per_tablet"]
    ids = set(frozen()[code])
    if set(pt) != ids:
        if standin and E.FORWARD_OF.get(code) and ids < set(pt):     # a base's read stands in for a forward version
            say(f"{run}: scored {len(pt)} tablets, {code} has {len(ids)}: the stand-in reads its base "
                + " -> ".join(E.forward_chain(code)[1:]))
        else:
            ctx.stop(f"{run}: scored {len(pt)} tablets, {code} has {len(ids)} ({len(set(pt) ^ ids)} differ)")
    zero = sorted(p for p, v in pt.items() if v.get("f1", 0) == 0)
    g = sm["sign"]
    ctx.say(f"{run}: P {g['precision']:.4f} R {g['recall']:.4f} F1 {g['f1']:.4f} ({len(pt)} tablets); at F1 0: "
            + (" ".join(zero) or "none"))


_WRONG: dict = {}


def wrong_tablet(ctx: Ctx, spec: Spec | None, run: str) -> tuple[float, float] | None:
    """python -m cuneiform.wrong_tablet RUN (the wrong-tablet control): (matched F1, mismatched F1) at conf >= 0;
    one run per run name (a rehearsal's stand-in serves several reads)."""
    key = (str(ctx.root), run)
    if ctx.mode == "rehearse" and not ctx.slow:
        ctx.say(f"wrong-tablet control of {run}: skipped (--quick)")
        return None
    if key in _WRONG:
        ctx.say(f"wrong-tablet control of {run}: as above ({_WRONG[key]})")
        return _WRONG[key]
    rc, text = ctx.run(["-m", "cuneiform.wrong_tablet", run], capture=True, what=f"mismatch_control {run}")
    if rc is None:
        return None
    m = WRONG_TABLET.search(text)
    if not ctx.check(m is not None, f"mismatch_control {run} printed no conf>=0.0 line") or m is None:   # (ty)
        return None
    _WRONG[key] = (float(m.group(3)), float(m.group(7)))
    return _WRONG[key]


# ---- comparisons -----------------------------------------------------------------------------------------------------
def reg_diff(ctx: Ctx, a: str, b: str, allow: dict[str, str]) -> None:
    arg = AL.allow_arg(allow)
    ctx.run(["scripts/docs/reg.py", "diff", a, b, *(["--allow", arg] if arg else [])],
            what=f"reg.py diff {a} {b} (the recipe difference beyond --allow {arg})")


def subset_ids(ctx: Ctx, rel: str) -> set[str]:
    """The tablet ids of a declared subset file (Rule.subset, under the checkout); a missing or empty file stops."""
    f = ctx.path(rel)
    ids = set(f.read_text(encoding="utf-8").split()) if f.is_file() else set()
    if not ids:
        ctx.stop(f"{rel}: the declared subset file is missing or empty")
    return ids


def pair(ctx: Ctx, spec: Spec, code: str, run_a: str, run_b: str, seed: int | None, label: str,
         exclude: str | None = None, only: str | None = None) -> Pair | None:
    """paired_ci.py RUN_A RUN_B (the record: its guards stop on other tablets, DETR inputs or gold parse) with the
    set's sigma and the rule's EQUIV, and the numbers the rule uses from widened_pairs.gate (the same bootstrap). ONLY (a
    file of tablet ids: an explore rule's declared subset) restricts the rule's numbers to those tablets; paired_ci
    prints the whole set, and the subset's numbers follow as the rule input."""
    r = spec.read_set(code)
    env = {"EQUIV": str(spec.rule.equiv), "SIGMA_SEED": str(r.sigma)}
    if exclude:
        env["EXCLUDE"] = exclude
    ctx.say(f"== {label}: {code} (sigma {r.sigma}{', ' + r.sigma_why if r.sigma_why else ''})"
            + (f" on the declared subset {only}" if only else ""))
    if not only:
        ctx.run(["scripts/metrics/paired_ci.py", run_a, run_b], env, what=f"paired_ci {run_a} {run_b}")
    if ctx.mode == "plan":
        return None
    ca, cb = SCC.sign_counts(run_a, str(ctx.runs())), SCC.sign_counts(run_b, str(ctx.runs()))
    if exclude:
        drop = set(ctx.path(exclude).read_text(encoding="utf-8").split())
        ca = {p: v for p, v in ca.items() if p not in drop}; cb = {p: v for p, v in cb.items() if p not in drop}
    if only:
        keep = subset_ids(ctx, only)
        if not keep <= set(ca):
            ctx.stop(f"{only}: {len(keep - set(ca))} of its tablets are not in {run_a}")
            return None
        ca = {p: v for p, v in ca.items() if p in keep}; cb = {p: v for p, v in cb.items() if p in keep}
    try:
        _v, d, half = WP.gate(ca, cb, r.sigma, spec.rule.equiv)
    except ValueError as e:
        ctx.stop(f"{run_b} - {run_a}: {e}")
        return None
    p = Pair(code, run_a, run_b, d, half, r.sigma, spec.rule.equiv, seed)
    ctx.say(f"  rule input: {p.text()}")
    return p


def seeds_mean_gate(ctls: list[dict], arms: list[dict], sigma: float) -> tuple[float, float]:
    """(d, half): the mean over seeds of the arms' pooled sign F1 less the mean of the controls', seed-matched, on one
    paired tablet bootstrap of every run (5,000 draws, seed 0, as widened_pairs.gate); half = 1.96 sqrt(SE^2 + 2 sigma^2),
    the per-pair widening kept for the mean although averaging the seeds halves their own variance (the conservative
    side, as firstread.mean_gate; kept so past verdicts reproduce). The SE is the whole mean's, never divided by the
    seed count: the seeds share their tablets. mean_pair reports the calibrated alternatives beside it
    (power.mean_uncertainty, I-631). Runs over different tablets stop (ValueError)."""
    import numpy as np
    common = sorted(ctls[0])
    for r in ctls + arms:
        if set(r) != set(common):
            raise ValueError(f"runs cover different tablets: {len(set(r) ^ set(common))} not in both")
    cs = [np.array([c[p] for p in common], float) for c in ctls]
    xs = [np.array([a[p] for p in common], float) for a in arms]
    B = np.random.default_rng(0).integers(0, len(common), (5000, len(common)))
    se = float(np.std([np.mean([PO.sign_f1(x[b]) for x in xs]) - np.mean([PO.sign_f1(c[b]) for c in cs]) for b in B]))
    d = float(np.mean([PO.sign_f1(x) for x in xs]) - np.mean([PO.sign_f1(c) for c in cs]))
    return d, 1.96 * float(np.sqrt(se ** 2 + 2 * sigma ** 2))


def seed_spread(f1s: list[list[float]]) -> float:
    """The spread between training runs measured from runs that differ by their seed alone: F1S holds, per role
    (control, arm), the pooled sign F1 of each seed's run on one set; the result is the square root of the mean over
    roles of each role's sample variance across its seeds (two seeds: |F1 s0 - F1 s1| / sqrt 2 per role, as
    firstread's measured sigma). A role with fewer than two runs stops (ValueError)."""
    import numpy as np
    if not f1s or any(len(x) < 2 for x in f1s):
        raise ValueError("the measured spread needs two or more seeds in every role")
    return float(np.sqrt(np.mean([np.var(np.asarray(x, float), ddof=1) for x in f1s])))


def measured_sigma(ctx: Ctx, code: str, role_runs: list[list[str]]) -> float | None:
    """seed_spread over the job's own reads of CODE (ROLE_RUNS: per role, its runs in seed order); None in plan mode."""
    if ctx.mode == "plan":
        return None
    import numpy as np
    f1s = [[PO.sign_f1(np.array(list(SCC.sign_counts(r, str(ctx.runs())).values()), float)) for r in runs]
           for runs in role_runs]
    return seed_spread(f1s)


def mean_pair(ctx: Ctx, spec: Spec, code: str, ctl_runs: list[str], arm_runs: list[str],
              measured: float | None = None, only: str | None = None) -> Pair | None:
    """The seed-matched mean of arm - control on CODE over every seed (Rule.mean_interval, I-321), as a Pair. Its
    interval is widened by the larger of the set's sigma and MEASURED, the spread this job measured between its own
    seeds (measured_sigma): a borrowed sigma never narrows the interval below what the job's own runs show. ONLY: on
    the tablets of that file alone (an explore rule's declared subset)."""
    r = spec.read_set(code)
    if ctx.mode == "plan":
        return None
    sigma = max(r.sigma, measured or 0.0)
    ctx.say(f"  sigma for the mean: {sigma:.4f} (the larger of the set's {r.sigma}"
            + (f" and the measured {measured:.4f}" if measured is not None else "; no measured spread") + ")"
            + (f"; on the declared subset {only}" if only else ""))
    from .. import power as PW
    keep = subset_ids(ctx, only) if only else None

    def cnt(x: str) -> dict:
        c = SCC.sign_counts(x, str(ctx.runs()))
        if keep is not None and not keep <= set(c):
            raise ValueError(f"{only}: {len(keep - set(c))} of the declared subset's tablets are not in {x}")
        return c if keep is None else {p: v for p, v in c.items() if p in keep}
    try:
        d, half = seeds_mean_gate([cnt(x) for x in ctl_runs], [cnt(x) for x in arm_runs], sigma)
    except ValueError as e:
        ctx.stop(f"the seed-matched mean on {code}: {e}")
        return None
    p = Pair(code, " + ".join(ctl_runs), " + ".join(arm_runs), d, half, sigma, spec.rule.equiv, None)
    ctx.say(f"  rule input (the seed-matched mean, {len(arm_runs)} seeds): {code} {d:+.4f} +-{half:.4f}"
            + (" (wholly above 0)" if p.above else " (wholly below 0)" if p.below else "")
            + "\n  " + PW.mean_uncertainty_text(half, sigma, ctl_runs, arm_runs))
    return p


def power_ref(spec: Spec, code: str) -> tuple[str, str, str, str] | None:
    """(run A, run B, why, the set whose pair it is) for the power check on CODE: the read set's own power_ref, else
    cuneiform.power.REF_PAIRS for the set or the nearest set it is a forward version of; None when there is none."""
    from .. import power as PW
    r = spec.read_set(code)
    if r.power_ref is not None:
        return (*r.power_ref, code)
    for c in E.forward_chain(code):
        if c in PW.REF_PAIRS:
            return (*PW.ref_pair(c), c)
    return None


def power_check(ctx: Ctx, spec: Spec) -> list:
    """Before anything trains (I-354): per read set, the smallest effect the spec's rule can detect (power .80 at alpha
    .05) from the set's reference pair, restricted to the set's frozen tablets (and, on the primary set of an explore
    rule, to its declared subset), with the set's sigma and the seeds the decision is taken on (adopt-headline: the
    record's seeds_for_record, which no record move happens without; else the seeds the job always trains, not a second
    seed the gate may add). A primary set with no reference pair, a frozen or subset tablet the reference pair lacks,
    or a target below the detectable effect without Rule.low_power, stops (rule 4). The reference is a null pair: a
    comparison carrying a large effect uneven across tablets is noisier (I-349's column split: 8x), so the job also
    prints each comparison's own tablet SE beside it (job.py). Returns the power.Power of each set checked."""
    import numpy as np

    from .. import power as PW
    rl = spec.rule
    seeds = rl.seeds_for_record if rl.tier == "adopt-headline" else len(spec.train.seeds)
    ctx.head(f"the power check (tier {rl.tier}, target {rl.target:+.4f}, {seeds} seed(s) per arm; I-354)")
    out = []
    for r in spec.reads:
        prim = r.code == rl.primary
        ref = power_ref(spec, r.code)
        if ref is None:
            msg = f"{r.code}: no reference pair for its power (ReadSet.power_ref or cuneiform.power.REF_PAIRS)"
            if prim:
                ctx.stop(msg)
            else:
                ctx.say(f"  {msg}: not estimated (not the deciding set)")
            continue
        ra, rb, why, of = ref
        try:
            ca, cb = SCC.sign_counts(ra, str(ctx.runs())), SCC.sign_counts(rb, str(ctx.runs()))
        except (FileNotFoundError, ValueError, KeyError, SystemExit) as e:
            ctx.stop(f"{r.code}: the reference pair's reads ({ra}, {rb}) cannot be read: {e}")
            continue
        pids = set(ca) & set(cb)
        fz = frozen().get(r.code)
        if fz:
            if not set(fz) <= pids:
                ctx.stop(f"{r.code}: the reference pair ({ra}, {rb}) lacks {len(set(fz) - pids)} of the set's tablets")
                continue
            pids = set(fz)
        what = f"{ra} : {rb}" + (f" ({of}'s pair)" if of != r.code else "") + f"; {why}"
        if prim and rl.tier == "explore" and rl.subset:
            keep = subset_ids(ctx, rl.subset)
            if not keep <= pids:
                ctx.stop(f"{rl.subset}: {len(keep - pids)} of the declared subset's tablets are not in the reference "
                         f"pair on {r.code}")
                continue
            pids = set(keep)
            what += f"; on the declared subset {rl.subset} ({len(keep)} ids)"
        if len(pids) < 2:
            ctx.stop(f"{r.code}: the reference pair shares {len(pids)} tablet(s) with the set: no power estimate")
            continue
        ids = sorted(pids)
        pw = PW.check(r.code, np.array([ca[p] for p in ids], float), np.array([cb[p] for p in ids], float),
                      sigma=r.sigma, tier=rl.tier, target=rl.target, seeds=seeds, delta=rl.delta, source=what)
        ctx.say(f"  {'deciding' if prim else 'reported'}: {pw.text()}" + (
            "\n  " + PW.explore_rule_text(PW.ExploreDesign(
                rl.target, pw.se, r.sigma, seeds, tuple(rl.second_seed_on) if spec.train.second_seed is not None
                else (), rl.equiv, rl.rule6_delta)) if prim and rl.tier == "explore" else ""))
        out.append(pw)
        if prim and not pw.ok:
            if rl.low_power.strip():
                ctx.say(f"  low power accepted by the spec: {rl.low_power}")
            else:
                ctx.stop(f"{r.code}: the rule ({rl.tier}) detects {pw.detectable:+.4f} but the target is "
                         f"{rl.target:+.4f} (power {pw.power_at_target:.2f}): raise the target, add tablets or seeds, "
                         "or state Rule.low_power with the reason the spec accepts it")
    return out


def seed_gate(ctx: Ctx, spec: Spec, run_a: str, run_b: str) -> str | None:
    """scripts/metrics/seed_gate.py on the primary set (exit 0 decided, 10 ambiguous): the outcome from its gate."""
    r = spec.read_set(spec.rule.primary)
    rc, _ = ctx.run(["scripts/metrics/seed_gate.py", run_a, run_b, "--sigma", str(r.sigma), "--equiv",
                     str(spec.rule.equiv)], check=False, what="seed_gate")
    if rc not in (None, 0, 10):
        ctx.stop(f"seed_gate failed ({rc})")
    if ctx.mode == "plan":
        return "ambiguous"
    v, _d, _h = WP.gate(SCC.sign_counts(run_a, str(ctx.runs())), SCC.sign_counts(run_b, str(ctx.runs())), r.sigma,
                        spec.rule.equiv)
    return v


# ---- words (IDEAS I-306) ---------------------------------------------------------------------------------------------
ADD_WORDS = ("-m", "cuneiform.word_layer")
_WORDS: dict[tuple[str, str], tuple[str, str] | None] = {}   # (root, set) -> (period, model) or None


def check_words(ctx: Ctx, codes: list[str]) -> dict[str, tuple[str, str] | None]:
    """Before anything trains or reads: each read set's (CODES) word model, the word model of record of the set's period (benchmark/word_models.json,
    cuneiform.runwords). A period with no word model of record stops (rule 4); a set whose tablets trained the word
    model gets no words (they would look better than they are), said here once. Returns {set code: (period, model
    path), or None for no words}; the post-read step uses it. The generic and the trunk flow ask it."""
    from .. import runwords as RW
    ctx.head("the word models (words after every read, IDEAS I-306)")
    out = {}
    for code in codes:
        key = (str(ctx.root), code)
        try:
            period = RW.period_of_set(code, LIB_ROOT)     # the recipe travels with the code (Recipe)
            e = RW.entry(period, ctx.root)
        except KeyError as x:                 # NoWordModel, or a set in no recipe period
            ctx.stop(f"{code}: {x}")
            continue
        try:
            why = RW.job_guard(frozen()[code], e["model"])     # its pairs failing today's guards stop (I-566)
        except (FileNotFoundError, ValueError) as x:
            ctx.stop(f"{code}: the {period} word model {e['model']} cannot be used: {x}")
            continue
        _WORDS[key] = None if why else (period, e["model"])
        out[code] = _WORDS[key]
        ctx.say(f"{code}: " + (f"NO WORDS: {why} ({e['model']}; its reads keep their signs only)" if why else
                                 f"words from {e['model']} ({period}, {e.get('finding')})"))
    return out


def words(ctx: Ctx, run: str, code: str) -> None:
    """The post-read step: RUN's words with its set's word model of record (add_words.py, on the CPU). Kept when
    runs/RUN/words.json is already from that model; none for a set check_words found the model trained on. A set
    check_words never saw is checked here."""
    key = (str(ctx.root), code)
    if key not in _WORDS:
        check_words(ctx, [code])
        if key not in _WORDS:                 # check_words collected a stop (plan or rehearse)
            return
    if (got := _WORDS[key]) is None:
        ctx.say(f"{run}: no words ({code}: the word model trained on its texts; see the word models above)")
        return
    period, model = got
    f = ctx.run_dir(run) / "words.json"
    if ctx.mode == "run" and f.is_file():
        from .. import reading as Rd, runwords as RW, wordscores as WS
        w = RW.checked_words(f.parent)
        if (w is not None and w.model == model and w.model_sha1 == Rd.word_model_meta(E.repo_path(model))["model_sha1"]
                and WS.stale(f.parent) is None):         # and their scores current (IDEAS I-603)
            ctx.say(f"{run}: words from {model}: kept (resumed)")
            return
    ctx.run([*ADD_WORDS, run, "--period", period], {"CUDA_VISIBLE_DEVICES": "-1"},
            writes=f"runs/{run}/words.json and word_scores.json (the words, their scores)", what=f"add_words {run}")
