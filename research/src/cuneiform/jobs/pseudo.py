"""Pseudo-labels a job builds before it trains (IDEAS I-355; Spec.pseudo, spec.PseudoSet). Each step runs only when
its output is missing, so a restarted job resumes; plan mode lists the commands and a rehearsal runs none of the
writers (the arm's face set is then named as built by the job, steps.built_by_job).

  1. the source run: the first N backlog ids less the envelope candidates (wildcard_pseudo.py source; CPU); with
     PseudoSet.pool, only the backlog's ids the pool list holds for the spec's period (I-421's selftrain_pool)
  2. the crops under the view filter (build_crops.py, PHOTOS=<backlog>/photos, QUALITY=95, STAGE=0: the backlog's
     photos are not staged into data/img, so the read goes through the saved crops; CPU)
  3. the eBL detector over them (sparse_redetect.py full: detr_inputs.DETECTOR on cuda; GPU), then the sparse
     re-detection (sparse_redetect.py run into <crops>_up2, on the recipe's REDETECT_DEVICE; steps.full_detection)
  4. the teacher's read (face_infer.py with the period's recipe read env, FACES_DIR the crops, DETR_DIR <crops>_up2,
     READ_PERIOD the period: the backlog is no frozen set; RESUME=1), after face_infer's own INPUTS_ONLY check; a GPU
     read, kept when every source tablet has its prediction
  5. the labels (wildcard_pseudo.py select: the val read's decoding checked, every candidate face, the leakage guards;
     CPU), the face set (build_face_dataset.py with IDS_FILE / TEXTS_FILE; CPU) and its wildcard positions, the
     leakage re-check and teachers.json (wildcard_pseudo.py mark; CPU)
  6. the volume: fewer marked rows than PseudoSet.min_rows stops the job before training; with PseudoSet.max_rows,
     the selection keeps at most that many faces (a fixed sha1 sample) and more built faces stop it (faces, not rows:
     FACE_BANDS splits a long face into band rows, I-475; round 1's 1,562 faces built 1,597 rows, 2026-12-10)."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from .. import edges as ED
from cuneiform.settings import edge_versions as EDV
from cuneiform.settings import feature_flags as FF
from .. import ondisk as OD
from .. import predstore as PS
from . import detector as DT
from . import steps as S

if TYPE_CHECKING:
    from .context import Ctx
    from collections.abc import Callable

    from .spec import PseudoSet

SCRIPT = "scripts/data/wildcard_pseudo.py"


def read_env(ps: PseudoSet, rc: S.Recipe) -> tuple[dict[str, str], tuple[str, ...]]:
    """The teacher's read env: the period's recipe read env, the saved crops, their re-detected boxes, READ_PERIOD,
    the edge set where the period reads edges, RESUME=1 (the envelope candidates are not in the source run)."""
    din = f"data/ext/detr_in/{ps.crops}"
    env, unset = rc.env_args("read")
    env.update({"FACES_DIR": din, "DETR_DIR": f"data/ext/detr_out/{ps.crops}_up2", ED.PERIOD_ENV: rc.period,
                "RESUME": "1"})
    ver = ED.version({})
    if ver not in (None, "") and EDV.surfaces(rc.period, ver):
        env["EDGES_DIR"] = ED.edges_dir(din)
    return env, unset


def read_done(ctx: Ctx, ps: PseudoSet) -> bool:
    """The teacher's read holds a prediction for every source tablet, by the teacher."""
    d, src = ctx.run_dir(ps.read), ctx.run_dir(ps.source) / "tablets"
    if not (d / "config.json").is_file() or not src.is_dir() or PS.layout(d) is None:
        return False
    return (OD.RunConfig.read(d / "config.json").model == f"data/models/{ps.teacher}"
            and sorted(PS.pids(d)) == sorted(p.name for p in src.iterdir()))


def source_and_crops(ctx: Ctx, ps: PseudoSet, period: str) -> tuple[str, str]:
    """Steps 1-2: the source run (narrowed to PseudoSet.pool's tablets of the period when it names one: I-421) and its
    crops under the view filter; returns the crops' detector input and output dirs."""
    pool = []
    if ps.pool is not None:
        ctx.bench_file(f"benchmark/{ps.pool}", "the pool list the source run narrows the backlog to")
        pool = ["--pool", f"{ps.pool}:{period}"]
    ctx.run([SCRIPT, "source", ps.backlog, str(ps.tablets), ps.source, *pool],
            writes=f"runs/{ps.source}/tablets/ (the source run)", what="wildcard_pseudo source")
    din, dout = f"data/ext/detr_in/{ps.crops}", f"data/ext/detr_out/{ps.crops}"
    vf = FF.BEHAVIOURS["view_filter"].version
    fj = ctx.path(din) / "faces.json"
    if fj.is_file():
        b = json.loads(fj.read_text(encoding="utf-8")).get("builder") or ""
        ctx.check(f"VIEW_FILTER={vf}" in b, f"{din} was built by {b!r}, not with VIEW_FILTER={vf}")
        ctx.say(f"{din}: built with VIEW_FILTER={vf} already")
    else:
        ctx.run([*S.BUILD_CROPS, ps.source, ps.crops],
                {"PHOTOS": f"{ps.backlog}/photos", "QUALITY": "95", "STAGE": "0"},
                writes=f"{din} (the crops under VIEW_FILTER={vf})", what=f"build_crops {ps.crops}")
    return din, dout


def redetect_step(ctx: Ctx, ps: PseudoSet, din: str, dout: str) -> tuple[list[str], str]:
    """The sparse re-detection's `sparse_redetect.py run` arguments and its device: the spec's stated redetect_device
    (with its reason), else the recipe's REDETECT_DEVICE (I-310)."""
    if ps.redetect_device is None:
        return [din, dout], DT.redetect_device(ctx)
    ctx.check(ps.redetect_device in ("cpu", "cuda") and bool(ps.redetect_device_why),
              f"redetect_device {ps.redetect_device!r}: cpu or cuda, with its reason (redetect_device_why)")
    ctx.say(f"sparse re-detection on {ps.redetect_device}, not the recipe's device: {ps.redetect_device_why}")
    return ["--device", ps.redetect_device, din, dout], f"{ps.redetect_device} (the spec's deviation)"


def build(ctx: Ctx, ps: PseudoSet, rc: S.Recipe, check_teacher: Callable[[str], object]) -> None:
    """Steps 1-6 for PS in RC's period; CHECK_TEACHER(name) checks the teacher model (the caller's rules)."""
    ctx.head(f"pseudo-labels: {ps.faces} from {ps.teacher}'s read of the first {ps.tablets} tablets of {ps.backlog}")
    ctx.say(f"wildcard threshold {ps.threshold}: {ps.threshold_why}")
    check_teacher(ps.teacher)
    if (ctx.path(ps.faces) / "wildcard.json").is_file():
        ctx.say(f"{ps.faces}: built and marked already")
    else:
        din, dout = source_and_crops(ctx, ps, rc.period)
        DT.full_detection(ctx, din, dout, f"detector {ps.crops}")
        if (ctx.path(f"{dout}_up2") / "redetect.json").is_file():
            ctx.say(f"{dout}_up2: re-detected already")
            DT.check_backend(ctx, f"{dout}_up2")
        else:
            args, where = redetect_step(ctx, ps, din, dout)
            DT.redetect(ctx, args, f"{dout}_up2", f"sparse_redetect {ps.crops}", where)
        env, unset = read_env(ps, rc)
        if read_done(ctx, ps):
            ctx.say(f"runs/{ps.read}: read by {ps.teacher} already (every source tablet)")
        else:
            if all(ctx.path(p).exists() for p in (f"runs/{ps.source}/tablets", din, f"{dout}_up2")):
                S.check_read_inputs(ctx, f"the backlog read {ps.read}", f"data/models/{ps.teacher}", ps.source,
                                    env, unset)
            else:
                ctx.say(f"{ps.read}: inputs checked in the run, after their build")
            ctx.run([*S.FACE_INFER, f"data/models/{ps.teacher}", ps.source, ps.read], env, unset,
                    writes=f"runs/{ps.read} (a GPU read of the backlog)", what=f"face_infer {ps.read}")
            if ctx.live and not read_done(ctx, ps):
                ctx.stop(f"runs/{ps.read}: not every source tablet was read")
        cap = ["--max-faces", str(ps.max_rows)] if ps.max_rows is not None else []
        ctx.run([SCRIPT, "select", ps.read, ps.val_read, f"{ps.threshold:g}", ps.out, *cap],
                writes=f"{ps.out}/ (the labels, every candidate face)", what="wildcard_pseudo select")
        if not (ctx.path(ps.faces) / "index.jsonl").is_file():
            ctx.run(["scripts/data/build_face_dataset.py", ps.backlog, ps.faces],
                    {"IDS_FILE": f"{ps.out}/ids.txt", "TEXTS_FILE": f"{ps.out}/texts.jsonl"},
                    writes=f"{ps.faces} (the pseudo-labelled face set)", what="build_face_dataset")
        ctx.run([SCRIPT, "mark", ps.out, ps.faces, f"{ps.threshold:g}"],
                writes=f"{ps.faces}/index.jsonl (the wildcard positions), wildcard.json, teachers.json",
                what="wildcard_pseudo mark")
    rec_f = ctx.path(ps.faces) / "wildcard.json"
    if not rec_f.is_file():
        if ctx.live:
            ctx.stop(f"{rec_f} missing after the build")
        return
    rec = json.loads(rec_f.read_text(encoding="utf-8"))
    ctx.say(f"{ps.faces}: {rec['rows']} rows of {rec['tablets']} tablets, {rec['wildcards']} of {rec['signs']} signs "
            f"wildcards (t {rec['threshold']}); {len(rec['unmatched'])} built rows dropped (signs differ from the "
            f"label); selection {rec['selection'].get('faces_kept')} faces kept of {rec['selection'].get('faces')}")
    ctx.check(rec["threshold"] == ps.threshold, f"{rec_f}: threshold {rec['threshold']}, the spec's {ps.threshold}")
    ctx.check(rec["rows"] >= ps.min_rows, f"{ps.faces}: {rec['rows']} pseudo-labelled rows, fewer than "
              f"{ps.min_rows} ({ps.min_rows_why})")
    n = face_count(ctx, ps)
    ctx.check(n <= (ps.max_rows or n), f"{ps.faces}: {n} pseudo-labelled faces ({rec['rows']} rows), more than the "
              f"cap {ps.max_rows} ({ps.max_rows_why})")      # no cap: always holds


def face_count(ctx: Ctx, ps: PseudoSet) -> int:
    """The built set's faces (distinct tablet and face: FACE_BANDS writes a long face as several band rows, I-475)."""
    with open(ctx.path(ps.faces) / "index.jsonl", encoding="utf-8") as f:
        return len({(r["pid"], r.get("face")) for r in (json.loads(ln) for ln in f if ln.strip())})
