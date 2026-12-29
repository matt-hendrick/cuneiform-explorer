"""The read inputs of a list of sets (written for the bash jobs before I-525, e.g. I-079's trunk v2), made by the job
library's own steps, and the input part of each read's environment.

Since the view filter, the envelope read (I-338) and the edge read (I-340) became behaviour, a read needs inputs built
under them: the crops (or the views) chosen under the view filter, the detector over them, the edge set beside saved
crops of a period that reads edges, the envelope crops, the sparse faces re-detected. The library builds these for its
own flows (testread.prepare_sets, steps.vf_inputs / edges_inputs / envelope_inputs); a bash job calls this module so
the same steps build its inputs, each only when missing, instead of a copy of them in bash.

A spec file defines INPUTS = (SetInput(tag, code, Prep(...)), ...): the job's tag for the set, the frozen set code
(its period, edge row and envelope candidates), and testread.Prep (source run, detector boxes, crops or live, how a
missing input is built).

usage: cuneiform-set-inputs SPEC --job NAME --env-out FILE [--sets TAG,...] [--rehearse | --plan]
  --sets       the spec's sets with these tags only (a job that reads some of a shared spec's sets)
  (no mode)    build what is missing (the detector runs on cuda in WSL), then write FILE
  --rehearse   every check; nothing built (the builds are listed); FILE written (the job's preflight)
  --plan       the commands, nothing run; FILE written
FILE holds one line per set, tab-separated: TAG, CODE, the read's source run, and the read's input env as
space-separated VAR=value tokens (DETR_DIR; FACES_DIR for saved crops; EDGES_DIR where the period reads edges from
saved crops; ENVELOPE_DIR / ENVELOPE_DETR_DIR where a tablet may have an envelope photo). Exit 0 done, 1 a check would
stop (rule 4: the job stops).

After its inputs are made, each set is read by face_infer itself in its check mode (INPUTS_ONLY=1: every input gate of
the read, nothing loaded or written, on the CPU) with the set's recipe read env and these inputs, so a read the
adopted behaviours (the view filter, the envelope read, the edge read) would refuse stops the job here, before its GPU
time, by the reader's own rules and not a copy of them. A rehearsal runs it for every set whose inputs exist and lists
the others as checked after their build (IDEAS I-338, 2026-12-01: trunk v2 would have stopped after ~13 h of
training)."""
from __future__ import annotations

import argparse
import dataclasses
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from cuneiform.errors import ConfigError
from .. import evalsets as E
from cuneiform.processes import console
from .. import recipe as RP
from . import catchup as CU
from . import detector as DT
from . import steps as S
from . import testread as TR
from .context import Ctx, Stop
from cuneiform.paths.data_root import REPO
from . import spec as SP
from .env_tokens import split_env

ROOT = REPO


@dataclass(frozen=True)
class SetInput:
    tag: str                    # the job's name for the set (run names, its arrays)
    code: str                   # the frozen set read
    prep: TR.Prep               # what is read and how a missing input is built


def load(path: str | Path) -> tuple[SetInput, ...]:
    mod = SP.exec_file(path, "setinputs_spec")
    ins = getattr(mod, "INPUTS", None)
    if not ins or not all(isinstance(x, SetInput) for x in ins):
        raise ValueError(f"{path}: INPUTS = (SetInput(...), ...) missing")
    tags = [x.tag for x in ins]
    if len(set(tags)) != len(tags) or any(not t or any(c.isspace() for c in t) for t in tags):
        raise ValueError(f"{path}: tags must be unique words: {tags}")
    frozen = S.frozen()
    bad = [x.code for x in ins if x.code not in frozen]
    if bad:
        raise ValueError(f"{path}: not frozen sets: {bad}")
    return tuple(ins)


def recipe_boxes(x: SetInput) -> SetInput:
    """X reading the boxes the recipe's detector made from the same crops (detector.recipe_box_dir: <plain>_trf, its
    sparse faces re-detected in <plain>_trf_up2; I-334), the crops and the rest unchanged. X's own boxes must be its
    plain folder's re-detection (<plain>_up2): any other DETR_DIR stops (ValueError), never read as these."""
    plain = x.prep.plain[1]
    if x.prep.detr_dir != f"{plain}_up2":
        raise ValueError(f"{x.tag}: DETR_DIR {x.prep.detr_dir} is not {plain}_up2: no recipe box folder for it")
    boxes = DT.recipe_box_dir(plain)
    return SetInput(x.tag, x.code, dataclasses.replace(x.prep, detr_dir=f"{boxes}_up2", plain=(x.prep.plain[0], boxes)))


def read_env(ctx: Ctx, x: SetInput) -> dict[str, str]:
    """The input part of a read's env for set X (as testread / catchup read it): DETR_DIR, FACES_DIR or the live cut,
    the edge set, the envelope inputs."""
    p = x.prep
    env: dict[str, str] = {"DETR_DIR": p.detr_dir}
    if p.faces_dir not in (None, ""):
        env["FACES_DIR"] = p.faces_dir
    env.update(S.edges_env(x.code, p.faces_dir))
    env.update(S.envelope_env(ctx.runs(), p.source, x.code))
    return env


def lines(ctx: Ctx, ins: tuple[SetInput, ...]) -> list[str]:
    out = []
    for x in ins:
        env = read_env(ctx, x)
        toks = [f"{k}={v}" for k, v in env.items()]
        if any(any(c.isspace() for c in t) for t in toks + [x.prep.source]):
            raise ValueError(f"{x.tag}: a path with a space cannot pass through the job's env tokens: {toks}")
        out.append("\t".join((x.tag, x.code, x.prep.source, " ".join(toks))))
    return out


def recipe_read(code: str) -> tuple[str, dict[str, str], tuple[str, ...]]:
    """(model, env, unset) of `recipe.py env <period> read --set CODE`: its MODEL and RECIPE_READ_ENV."""
    rec = RP.load(S.LIB_ROOT)
    vals = CU.env_values(rec, RP.period_of_set(rec, code), code)
    env, unset = split_env(shlex.split(vals["RECIPE_READ_ENV"]))
    return vals["RECIPE_MODEL"], env, tuple(unset)


def check_read(ctx: Ctx, x: SetInput) -> None:
    """face_infer INPUTS_ONLY=1 over set X: the recipe's read env for its set, its inputs (read_env), on the CPU."""
    model, env, unset = recipe_read(x.code)
    env.update(read_env(ctx, x))
    S.check_read_inputs(ctx, f"{x.tag} ({x.code})", model, x.prep.source, env, unset)


def run(ins: tuple[SetInput, ...], ctx: Ctx, env_out: Path) -> int:
    try:
        for x in ins:
            n = len(ctx.cmds)
            TR.prepare_sets(ctx, [(x.code, x.prep)])
            pending = [c for c in ctx.cmds[n:] if not c.ran]
            if ctx.mode == "rehearse" and pending:
                ctx.say(f"{x.tag} ({x.code}): {len(pending)} input step(s) to build first; face_infer checks its inputs "
                        f"after them (the job's run, before its GPU time)")
            else:
                ctx.head(f"{x.tag} ({x.code}): the read's inputs as face_infer checks them (INPUTS_ONLY)")
                check_read(ctx, x)
        rows = lines(ctx, ins)
    except Stop as e:
        ctx.say(f"STOP: {e}")
        return 1
    env_out.parent.mkdir(parents=True, exist_ok=True)
    env_out.write_text("".join(r + "\n" for r in rows), encoding="utf-8", newline="\n")   # bash reads it: no CR
    ctx.head(f"the read inputs ({env_out.as_posix()})")
    for r in rows:
        ctx.say("  " + r.replace("\t", "  "))
    if ctx.stops:
        ctx.say(f"{len(ctx.stops)} check(s) would stop the job:")
        for s in ctx.stops:
            ctx.say(f"  - {s}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    console.utf8(stderr=True)
    ap = argparse.ArgumentParser(prog="cuneiform-set-inputs", description=__doc__.split("\n")[0])
    ap.add_argument("spec")
    ap.add_argument("--job", required=True)
    ap.add_argument("--env-out", required=True)
    ap.add_argument("--sets", help="comma-separated tags: only these of the spec's sets")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--rehearse", action="store_true")
    g.add_argument("--plan", action="store_true")
    a = ap.parse_args(argv)
    mode = "rehearse" if a.rehearse else "plan" if a.plan else "run"
    root = Path.cwd().resolve()           # the checkout the job runs in
    if E.data_dir().resolve() != (root / "data").resolve():
        raise ConfigError(reason=f"the data root is {E.data_dir()} (CUNEIFORM_DATA), but the commands run in {root}: set "
                                 "CUNEIFORM_DATA to its data/", setting="CUNEIFORM_DATA")
    try:
        ins = load(a.spec)
    except ValueError as e:
        raise ConfigError(reason=str(e)) from e
    if a.sets:
        want = a.sets.split(",")
        unknown = sorted(set(want) - {x.tag for x in ins})
        if unknown:
            raise ConfigError(subject=str(a.spec), reason=f"no set tagged {', '.join(unknown)} (its tags: "
                                                          f"{', '.join(x.tag for x in ins)})",
                              setting="--sets", ids=tuple(unknown))
        ins = tuple(x for x in ins if x.tag in want)
    CU.use_checkout_snapshots(root)
    ctx = Ctx(root, a.job, mode, exports={"PYTHONIOENCODING": "utf-8"})
    return run(ins, ctx, Path(a.env_out))


def cli() -> int:
    """The `cuneiform-set-inputs` command (pyproject [project.scripts]): main, its children writing UTF-8."""
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    return main()


if __name__ == "__main__":
    from cuneiform.jobs import setinputs as _m       # the spec's SetInput is the package module's class, not __main__'s
    sys.exit(_m.cli())
