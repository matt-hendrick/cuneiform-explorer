"""The gold parse a job was written for, against the scorer's (atf.GOLD_PARSE; IDEAS I-400).

A job pins the gold parse it was written for where its kind has a pin (a trunk's gold_parse, the firstread / catchup /
testread recipe pins, a spec's read-side expect GOLD_PARSE or atf.GOLD_PARSE requirement, the summaries of the reads
it keeps; the column-detector jobs, coldetjob, pin none: their kept reads and splices are re-scored instead). A later version holds
for the job, and the log says so, where it reads no gold of the job's frozen read sets otherwise
(goldcheck.parse_holds): the numbers are the same under both. Anything else stops (rule 4): rewrite the job, or
prepare its sets first. These checks judge the read sets' gold only: a training target built from texts under another
version is not compared here (F-0171's audit: no training text is read otherwise under v4).

A kept read (a job's finished read, kept when the job resumes) scored under an older version is re-scored under the
scorer's from its predictions (keep_read_current: python -m cuneiform.gold_rescore, CPU, nothing read), which
refuses a sign-level move outside the golds the two versions read otherwise."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .. import atf as A
from .. import evalsets as E
from .. import goldcheck as GC
from .. import ondisk_files as ODF

if TYPE_CHECKING:
    from .context import Ctx
    from .spec import Requirement, Spec

RESCORE = ("-m", "cuneiform.gold_rescore")


def parse_moved_on(key: str, got: object, want: object) -> bool:
    """Whether a pinned gold parse (KEY GOLD_PARSE or RECIPE_GOLD_PARSE) is one the recipe has since moved on from to
    the scorer's version: no mismatch of the pin itself; holds() then judges the job under it."""
    return key.endswith("GOLD_PARSE") and got == A.GOLD_PARSE != want


def holds(ctx: Ctx, written_for: str | None, codes: list[str], what: str) -> bool:
    """Whether a job written for gold parse WRITTEN_FOR still holds under the scorer's for the frozen read sets CODES
    (goldcheck.parse_holds; said so). Anything else stops."""
    sets = {c: ids for c, _r, ids, _s in E.frozen_sets()}
    ok, why = GC.parse_holds(written_for, codes, sets, ctx.path("data/gold"))
    if why:
        (ctx.say if ok else ctx.stop)(f"{what}: {why}")
    return ok


def recipe_holds(ctx: Ctx, spec: Spec, recipe_parse: object) -> None:
    """The recipe's gold parse (RECIPE_PARSE) is the scorer's, and a spec's expect GOLD_PARSE older than it holds where
    it reads no gold of the spec's reads otherwise."""
    ctx.check(recipe_parse == A.GOLD_PARSE, f"atf.GOLD_PARSE {A.GOLD_PARSE}, the recipe's {recipe_parse}")
    for want in sorted({keys["GOLD_PARSE"] for keys in spec.expect.values() if "GOLD_PARSE" in keys}):
        holds(ctx, want, [r.code for r in spec.reads], "expect GOLD_PARSE")


def constant_holds(ctx: Ctx, spec: Spec, q: Requirement) -> None:
    """A spec's constant requirement Q (q.constant: (full dotted path, value)) against the code's value: equal; for
    atf.GOLD_PARSE, holds() over the spec's reads (a later version that reads none of their gold otherwise). A path
    that does not exist stops."""
    if q.constant is None:
        raise ValueError(f"requirement {q.why!r}: no constant to check")
    name, want = q.constant
    mod, attr = name.rsplit(".", 1)
    m = importlib.import_module(mod)
    if not ctx.check(hasattr(m, attr), f"{name} does not exist: {q.why}"):
        return
    got = getattr(m, attr)
    if name == "cuneiform.atf.GOLD_PARSE":
        holds(ctx, want, [r.code for r in spec.reads], f"requirement {q.why!r} (atf.GOLD_PARSE)")
    else:
        ctx.check(got == want, f"{name} is {got!r}, not {want!r}: {q.why}")


def score_current(ctx: Ctx, run: str, argv: list[str]) -> None:
    """Score RUN with ARGV (its job's own scorer) when it has no summary yet or one scored under an older gold parse
    (a kept splice of a job that spans a gold parse change: coldetjob's pooled multi-column runs)."""
    sm = ctx.run_dir(run) / "summary.json"
    if not sm.is_file() or ODF.RunSummary.read(sm).as_dict().get("gold_parse", "v0") != A.GOLD_PARSE:
        ctx.run(argv, what=f"score {run}")


def keep_read_current(ctx: Ctx, run: str) -> None:
    """A kept read's summary scored under an older gold parse is re-scored under the scorer's (RESCORE: from its
    predictions, CPU; a sign-level move outside the golds the two versions read otherwise stops), so a job that spans a
    gold parse change compares reads scored under one version. A summary without "gold_parse" is v0."""
    was = ODF.RunSummary.read(ctx.run_dir(run) / "summary.json").as_dict().get("gold_parse", "v0")
    ctx.say(f"{run}: read and scored under gold parse {was}: kept (not re-read)")
    if was != A.GOLD_PARSE:
        ctx.run([*RESCORE, run], {"CUDA_VISIBLE_DEVICES": "-1"}, writes=f"runs/{run}/summary.json (re-scored)",
                what=f"rescore {run} under gold parse {A.GOLD_PARSE}")


def check_read_name(source: str, frozen: dict[str, list[str]]) -> str:
    """The name a job's inputs check (steps.check_read_inputs) gives its unwritten read of SOURCE: "_inputs_check", or
    for a gold version's source run (runs/_<code>, IDEAS I-367) a name of that set, since the reader takes a gold
    version's set from the read's name and refuses any other (records.read_set_code; I-404 found the check refused on
    nb-ebl-valv2, 2026-12-03). FROZEN: steps.frozen()."""
    from .. import records as RC
    code = source.removeprefix("_")
    return f"{code}._inputs_check.check" if code in frozen and RC.corrects_gold(code) else "_inputs_check"
