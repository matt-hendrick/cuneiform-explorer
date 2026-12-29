"""Models a trunk job makes by averaging a FINISHED run's last kept epochs (IDEAS I-462, I-374's never-run probe:
checkpoint-averaged reads at the wholesale trunk's end): Trunk.averaged, each a FromRun. Kept apart from trunk.py (its
size) and trunkgates.py (FromGate: a model made from a run stopped at its gate, average_checkpoints.py's gate path).

  FromRun      scripts/recog/average_checkpoints.py data/models/SOURCE data/models/NAME K (no GATE_VERDICT: SOURCE has
               finished, its meta.json lists the kept epochs): the parameter-wise mean of SOURCE's last K kept epochs.
               Before it is made: SOURCE finished (meta.json), its kept epochs (meta.json epoch_files) ending in EPOCHS,
               each file present. Made, it is checked: averaged_epochs EPOCHS, averaged_from SOURCE, its lineage record,
               val split and selection tablets SOURCE's, its face.pt holding no running statistics (running_stats);
               in a run, on every read set, face_infer's lineage guard passes and its hits are SOURCE's tablet for
               tablet (trunkgates.same_hits). An existing NAME is kept when it is this average (a rerun of the job),
               else the job stops. A rehearsal makes it in a temporary directory when SOURCE has finished; while SOURCE
               is still trained by an earlier job (Trunk.pending) it is listed and STANDIN is checked in its place; a
               plan names the command.
  running_stats  the state-dict keys of normalisation running statistics (BatchNorm's running_mean, running_var,
               num_batches_tracked). A ConvNeXt face model (encoder cnxt) has none: its trunk normalises with
               LayerNorm (statistics of each sample at every forward, only the affine weight and bias stored), its
               heads are two LSTMs and a Linear, so the mean of the stored tensors IS the averaged model and nothing
               is left to recompute. A model with BatchNorm (encoder cnn, r50) would carry the mean of the epochs'
               running statistics, an approximation of the averaged weights' own (average_checkpoints.py's
               BN_RECOMPUTE is the remedy): such a model stops the job, since its spec states no choice for them.
  norm_check   a spec Check (trunk.Check): the epoch files of a run hold no running statistics, read before anything
               is made or read (a source not finished yet: listed in a rehearsal, a stop in a run)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .. import ondisk as OD
from . import trunkgates as TG

if TYPE_CHECKING:
    from typing import Any
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from .context import Ctx
    from .trunk import Trunk

RUNNING = ("running_mean", "running_var", "num_batches_tracked")   # nn.modules.batchnorm._NormBase's buffers


@dataclass(frozen=True)
class FromRun:
    """NAME = the mean of finished SOURCE's last K kept epochs, EPOCHS (stated: SOURCE's last K kept epochs, checked);
    STANDIN stands for NAME's files in a rehearsal while SOURCE is not finished (Trunk.pending trains it)."""
    name: str
    source: str
    k: int
    epochs: tuple[int, ...]
    standin: str


def running_stats(keys: Iterable[str]) -> list[str]:
    """The keys of KEYS that are normalisation running statistics (RUNNING), sorted."""
    return sorted(k for k in keys if k.rsplit(".", 1)[-1] in RUNNING)


def terms(tj: Trunk) -> list[str]:
    """What is wrong with a trunk spec's averaged models (trunk.validate)."""
    other = {m.name for m in tj.models} | {f.name for f in tj.made} | {c.model for c in tj.controls.values()}
    readers = {x for s in tj.sets for x in s.models}
    names = [f.name for f in tj.averaged]
    bad = [] if len(set(names)) == len(names) else [f"averaged: distinct names ({names})"]
    for f in tj.averaged:
        eps = list(f.epochs)
        if f.name in other:
            bad.append(f"averaged {f.name}: also trained, made from a gate or a control")
        if f.name not in readers:
            bad.append(f"averaged {f.name}: read on no set")
        if f.k < 2 or len(eps) != f.k or eps != list(range(eps[0], eps[0] + f.k)) or eps[0] < 1:
            bad.append(f"averaged {f.name}: k >= 2 consecutive epochs, stated ({eps}, k {f.k})")
        if f.name != f"{f.source}-avg{f.k}":
            bad.append(f"averaged {f.name}: named <source>-avg<k> ({f.source}-avg{f.k}), as every average")
        if f.standin in (f.name, f.source) or not f.standin.strip():
            bad.append(f"averaged {f.name}: a stand-in other than itself and its source")
    return bad


def standin(ctx: Ctx, tj: Trunk, name: str) -> str | None:
    """NAME's stand-in in a rehearsal when the job averages it and it is not on disk (None otherwise)."""
    f = next((x for x in tj.averaged if x.name == name), None)
    if f is None or ctx.mode != "rehearse" or (ctx.models() / name / "meta.json").is_file():
        return None
    return f.standin


def unmade(ctx: Ctx, tj: Trunk) -> set[str]:
    """The averaged models a plan does not check as finished (a run makes them first)."""
    return {f.name for f in tj.averaged} if ctx.mode == "plan" else set()


def _source(ctx: Ctx, f: FromRun) -> dict[str, Any] | None:
    """SOURCE's meta.json when it is finished with EPOCHS as its last K kept epochs, each file present; None when it
    is not (a rehearsal while it is pending: listed; a run: a stop)."""
    src = ctx.models() / f.source
    meta = OD.ModelMeta.read_if(src / "meta.json")
    if meta is None:
        why = f"{f.source} has not finished (no meta.json): {f.name} is made once it has; {f.standin} stands in"
        (ctx.standin if ctx.mode == "rehearse" else ctx.stop)(why)
        return None
    m = meta.as_dict()
    kept = sorted(int(x["epoch"]) for x in m.get("epoch_files") or [])
    missing = [e for e in f.epochs if not (src / f"face_ep{e}.pt").is_file()]
    ok = ctx.check(kept[-f.k:] == list(f.epochs) and not missing,
                   f"{f.source}: kept epochs {kept} (meta.json epoch_files), files missing for {missing}: the spec "
                   f"averages {list(f.epochs)}, its last {f.k}")
    if ok:
        ctx.say(f"ok: {f.source} finished; kept epochs {kept}; its face.pt is epoch {m.get('kept_epoch')} (KEEP "
                f"{m.get('keep')}, val SER {m.get('kept_ser')}): the unaveraged model the average is read against")
    return m if ok else None


def check_made(ctx: Ctx, tj: Trunk, f: FromRun, d: Path, src: dict[str, Any]) -> None:
    """A made model dir D against FromRun F and its source's meta.json SRC (the module docstring)."""
    import torch
    m = OD.ModelMeta.read(d / "meta.json").as_dict()
    got, frm = m.get("averaged_epochs"), str(m.get("averaged_from") or "")
    ok = ctx.check(got == list(f.epochs) and frm.replace("\\", "/").endswith(f"data/models/{f.source}"),
                   f"{d.name}: averaged epochs {got} of {frm or '?'}; the spec wants {list(f.epochs)} of {f.source}")
    ok &= ctx.check(m.get("lineage") == src.get("lineage") and sorted(m.get("val_pids") or []) == sorted(
        src.get("val_pids") or []) and sorted(m.get("sel_pids") or []) == sorted(src.get("sel_pids") or []),
        f"{d.name}: its lineage record or val split is not {f.source}'s")
    keys = torch.load(d / "face.pt", map_location="cpu", weights_only=True).keys()
    bn = running_stats(keys)
    ok &= ctx.check(not bn, f"{d.name}: face.pt holds running statistics ({bn[:4]}): BatchNorm, whose averaged "
                            "statistics are not the averaged weights' own (BN_RECOMPUTE), a choice the spec does not make")
    if ok:
        ctx.say(f"ok: {d.name} is the mean of {f.source}'s epochs {list(f.epochs)} (val SER "
                f"{m.get('averaged_epoch_ser')}); lineage and val split {f.source}'s; no running statistics "
                f"({len(list(keys))} tensors)")
    if ctx.mode == "run" and d == ctx.models() / f.name:
        TG.same_hits(ctx, tj, d, f.source)


def make(ctx: Ctx, tj: Trunk, tmp: Callable[[], Path]) -> None:
    """Each FromRun model made (the module docstring; TMP: the rehearsal's temporary directory)."""
    for f in tj.averaged:
        ctx.head(f"{f.name}: the mean of {f.source}'s epochs {list(f.epochs)} (average_checkpoints.py, k={f.k})")
        out = ctx.models() / f.name
        argv = [TG.AVERAGE, f"data/models/{f.source}", f"data/models/{f.name}", str(f.k)]
        if ctx.mode == "plan":
            ctx.run(argv, writes=f"data/models/{f.name}", what=f"average_checkpoints {f.name}")
            continue
        src = _source(ctx, f)
        if src is None:
            continue
        if (out / "meta.json").is_file():
            ctx.say(f"data/models/{f.name} exists: kept if it is this average (a rerun of the job)")
            check_made(ctx, tj, f, out, src)
            continue
        if ctx.mode == "rehearse":
            d = tmp() / f.name
            rc, _ = ctx.run([*argv[:2], d.as_posix(), argv[3]], check=False, what=f"average_checkpoints {f.name}")
            if ctx.check(rc == 0, f"average_checkpoints.py could not make {f.name} (exit {rc}, above)"):
                check_made(ctx, tj, f, d, src)
            continue
        ctx.run(argv, writes=f"data/models/{f.name}", what=f"average_checkpoints {f.name}")
        check_made(ctx, tj, f, out, src)


def norm_check(model: str, epochs: tuple[int, ...]) -> Callable[[Ctx], str | None]:
    """A spec Check: MODEL's epoch files face_ep<N>.pt (N in EPOCHS) hold no running statistics (running_stats), read
    on the CPU before anything is made or read. A file not there yet: listed in a rehearsal or a plan (the model is
    still trained by an earlier job), the problem in a run."""
    def fn(ctx: Ctx) -> str | None:
        import torch
        out = []
        for e in epochs:
            p = ctx.models() / model / f"face_ep{e}.pt"
            if not p.is_file():
                if ctx.mode != "run":
                    ctx.standin(f"{p.relative_to(ctx.root).as_posix()} not there yet: its running statistics are "
                                "checked when it is (the run)")
                    continue
                return f"{p.relative_to(ctx.root).as_posix()} missing"
            bn = running_stats(torch.load(p, map_location="cpu", weights_only=True).keys())
            if bn:
                return (f"{model} face_ep{e}.pt holds running statistics ({bn[:4]}): BatchNorm, whose averaged "
                        "statistics are not the averaged weights' own (BN_RECOMPUTE), a choice the spec does not make")
            out.append(e)
        if out:
            ctx.say(f"  {model}: epochs {out} hold no running statistics (LayerNorm only): the weights' mean is the "
                    "whole averaged model")
        return None
    return fn
