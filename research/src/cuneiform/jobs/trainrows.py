"""One arm's training rows drawn as train_face.py draws them, for the comparison job's data check (steps.check_data,
IDEAS I-445): no arm may train a training exclusion, judged on the split the arm will train with, never on BASE's
val_pids. Kept apart from steps.py, whose size the strict checks hold."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .. import evalsets as E
from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    from .context import Ctx
    from .spec import Arm, Spec

EnvOf = Callable[["Arm", int], tuple[dict, tuple]]    # job.env_factory's env_of(arm, seed) -> (env, unset)
LIB_ROOT = REPO

# One arm's training rows exactly as train_face draws them (batch_memory.training_rows, train_face's own code: its size
# filter, EXCLUDE_PIDS, split_for, VAL_FROM, EXCLUDE_FACES, TRAIN_FRAC), printed as one TRAINED line: the training
# exclusions each data dir would train. A CPU subprocess (torch stays out of the job's own process) in the arm's
# training env (its SAME_OBJECT reaches training_exclusions() as train_face's does); the library's own package first
# (sys.argv[3] is its batch_memory.py), as trunk.SPLIT_CODE. A dir built under the leak guard v5 (sealedguard.guard_version)
# is judged by leakguard.exclusions(False), what its builder left out; every other dir by training_exclusions().
TRAINED_CODE = """import importlib.util, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[3]).resolve().parents[2] / "src"))
from cuneiform import evalsets as E, leakguard as LG, sealedguard as SG
dirs, env = sys.argv[1].split(","), json.loads(sys.argv[2])
sp = importlib.util.spec_from_file_location("batch_memory", sys.argv[3])
B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
d = B.training_rows([Path(x) for x in dirs], env)
old, hit = E.training_exclusions(), {}
new = LG.exclusions(False) if any(SG.guard_version(Path(x)) == LG.VERSION for x in dirs) else set()
exs = [new if SG.guard_version(Path(x)) == LG.VERSION else old for x in dirs]
for r in d["tr"]:
    if r["pid"] in exs[r["dir"]]:
        hit.setdefault(dirs[r["dir"]], set()).add(r["pid"])
print("TRAINED " + json.dumps({"faces": len(d["tr"]), "tablets": len({r["pid"] for r in d["tr"]}),
                               "val_tablets": len(d["val_pids"]), "sel_tablets": len(d["sel_pids"]),
                               "exclusions": {k: sorted(v) for k, v in hit.items()}}))
"""



def trained_exclusions(ctx: Ctx, spec: Spec, a: Arm, env_of: EnvOf) -> None:
    """ARM's training rows as train_face draws them (TRAINED_CODE, the arm's env at the first seed: no row choice
    depends on TRAIN_SEED): any training exclusion among them stops, unless its dir is a legacy set."""
    env, unset = env_of(a, spec.train.seeds[0])     # also the process env: training_exclusions() and frozen_ids()
    rc, text = ctx.run(["-c", TRAINED_CODE, ",".join(a.data), json.dumps({k: str(v) for k, v in env.items()}),
                        (LIB_ROOT / "scripts/recog/batch_memory.py").as_posix()], env, unset, capture=True,
                       check=False, what=f"training rows {a.role}")   # read SAME_OBJECT there, as in train_face
    if rc is None:
        ctx.say(f"{a.role}: its training rows (train_face's own split): computed when the job runs")
        return
    m = re.search(r"^TRAINED (\{.*\})$", text, re.M)
    if rc or not m:
        ctx.stop(f"{a.role}: its training rows could not be drawn as train_face draws them (exit {rc}, above): "
                 "train_face would stop on the same data")
        return
    j = json.loads(m.group(1))
    for d, hit in j["exclusions"].items():
        if Path(d).name in E.LEGACY_FACE_SETS:
            ctx.say(f"{d}: {len(hit)} training exclusions in a legacy set (evalsets.LEGACY_FACE_SETS), known")
        else:
            ctx.stop(f"{d} ({a.role}) would train {len(hit)} training exclusions (train_face's own split and "
                     f"EXCLUDE_PIDS hold them in): {hit[:8]} (leave them out of both arms with one EXCLUDE_PIDS file; "
                     "a held-out benchmark id in a lineage that trained on it: PRE_SEAL=1, sealedsets.exclusions_to_train)")
    ctx.say(f"{a.role}: trains {j['faces']} faces of {j['tablets']} tablets; holds out {j['val_tablets']} val tablets"
            + (f" and a selection set of {j['sel_tablets']}" if j["sel_tablets"] else "") + " (train_face's own split)")


def base_exclude_pids(ctx: Ctx, base: str) -> tuple[set[str], str | None]:
    """(the ids, the file) of the EXCLUDE_PIDS BASE trained with (its meta.json recipe env), or (set(), None): a
    continuation may keep the base's own drops (a trunk's audit list holds bad gold, not only leakage: I-421 on W)."""
    from .. import ondisk as OD
    m = ctx.models() / base / "meta.json"
    rec = (OD.ModelMeta.read(m).recipe or {}) if m.is_file() else {}
    f = str((rec.get("env") or {}).get("EXCLUDE_PIDS") or "")
    if f == "":
        return set(), None
    p = ctx.path(f)
    if not ctx.check(p.is_file(), f"{base}'s own EXCLUDE_PIDS {f} (its meta.json) missing"):
        return set(), None
    return set(p.read_text(encoding="utf-8").split()), f


def check_exclude_files(ctx: Ctx, spec: Spec) -> None:
    """Every EXCLUDE_PIDS file of the spec names training exclusions only, or ids of the base's own EXCLUDE_PIDS (its
    drops, kept by a continuation); a benchmark list the code's checkout adds is a stand-in in a rehearsal."""
    ex = E.training_exclusions()
    own, own_f = base_exclude_pids(ctx, spec.base)
    for f in dict.fromkeys(d.value for d in (*spec.train.deviations, *(x for a in spec.arms for x in a.deviations))
                           if d.var == "EXCLUDE_PIDS" and d.value not in (None, "")):
        if not ctx.bench_file(f, "EXCLUDE_PIDS"):
            continue
        extra = set(ctx.bench_read(f).read_text(encoding="utf-8").split()) - ex
        ctx.check(not extra - own, f"{f} names ids that are no training exclusion"
                  + (f" and not in the base's own EXCLUDE_PIDS {own_f}" if own_f is not None else "")
                  + f": {sorted(extra - own)[:5]}")
        if extra and not extra - own:
            ctx.say(f"  {f}: {len(extra)} ids are no training exclusion but the base's own EXCLUDE_PIDS ({own_f}): "
                    "its drops, kept by the continuation")
