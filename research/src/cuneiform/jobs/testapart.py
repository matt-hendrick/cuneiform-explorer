"""The test-read flow's report-apart lists (src/cuneiform/jobs/testread.py; split from it for I-404's test step): per
planned read (set, model, LM) the tablets the leakage audits touch through the model's lineage (as the audit lists it,
or as the lineage's own training ids hold the other id) or the LM, the tablets the lineage guard warns about, and the
spec's later additions; frozen before the run (`cuneiform-test-reads freeze SPEC`) and checked against a
recomputation by the job. An arm a later job trains (testread.Pending) has its lists frozen at the pre-registration,
once it is trained: a freeze before skips it and keeps the lists frozen before."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from cuneiform.errors import StaleArtifactError
from .. import evalsets as E
from . import catchup as CU
from . import pending as PD
from . import steps as S
from .context import Stop

if TYPE_CHECKING:
    from .context import Ctx
    from .testread import TestRead


def lineage_ids(models_dir: Path, model: str) -> set[str]:
    ex = E.lineage_exposure(models_dir / model)
    return set[str]().union(set[str](), *ex["trained"].values())


def apart_for(tr: TestRead, read: tuple[str, str, str, str], audits: list[tuple[str, dict[str, Any]]],
              models_dir: Path) -> dict[str, list[str]]:
    """catchup's list for READ (set code, model, the LM read, the LM audited) (the audits through the model's lineage
    or the LM, the lineage guard's warned tablets), with the audits' links through the lineage computed from the
    lineage itself as well (an audit lists only the models that existed when it ran), plus the spec's later additions
    and I-474's (cleansubset.read_apart: the same-object records the model's lineage or the LM read trained on, and
    I-474's set-apart list for the lineage), as catchup.planned_lists adds them; an input I-474's rule cannot tell
    stops."""
    from .. import cleansubset as CL
    code, model, lm, lm_audit = read
    adds: Any = SimpleNamespace(apart_adds=tr.apart_adds)     # catchup's helpers read these fields only
    out = defaultdict(list, CU.apart_for(code, model, lm_audit, audits, models_dir, lineage=True))
    try:
        for t, why in CL.read_apart(S.frozen()[code], models_dir / model, lm).items():
            out[t] += why
    except ValueError as e:
        raise Stop(f"{code}, {model}: {e}") from e
    ids, trained = set(S.frozen()[code]), lineage_ids(models_dir, model)
    for label, a in audits:
        for r in a["rows"]:
            if r["eval"] in ids and model not in r["models"] and r["other"] in trained:
                out[r["eval"]].append(f"{label}: {r['kind']} {r['other']} via lineage of {model} (computed)")
    for t, why in CU.added_apart(adds, CU.apart_name(code, model, lm_audit), code).items():
        out[t] += why
    return {t: out[t] for t in sorted(out)}


def planned_lists(tr: TestRead, data_root: Path, models_dir: Path,
                  skip: frozenset[str] | set[str] = frozenset()) -> dict[str, dict[str, Any]]:
    """Each planned read's list (set, model, LM), but for the models in SKIP (pending arms not trained yet)."""
    spec: Any = SimpleNamespace(audits=tr.audits)          # catchup's helper reads this field only
    audits = CU.load_audits(spec, data_root)
    out = {}
    for r in tr.rows:
        for m in [x for x in (r.control, r.arm) if x not in skip]:
            n = CU.apart_name(r.code, m, r.lm_audit)
            out[n] = {"set": r.code, "model": m, "lm": r.lm, "lm_audit": Path(r.lm_audit).name, "role": "test",
                      "apart": apart_for(tr, (r.code, m, r.lm, r.lm_audit), audits, models_dir)}
    return out


def freeze(tr: TestRead, data_root: Path, models_dir: Path, spec_path: str, lib_root: Path) -> Path:
    """Write the frozen lists (a file with other content stops: frozen) and README.json; a pending arm not trained yet
    is skipped (said), and the lists README.json held before are kept."""
    from cuneiform.paths import repo_files as BF
    d = BF.benchmark_out(tr.apart_dir, lib_root)
    d.mkdir(parents=True, exist_ok=True)
    skip = PD.untrained(tr, models_dir)
    for m in sorted(skip):
        print(f"{m}: not trained yet: its lists are frozen at the pre-registration (freeze again once it is trained)")
    lists = planned_lists(tr, data_root, models_dir, skip)
    readme = d / "README.json"
    if readme.is_file():          # a later freeze (a pending arm trained since) keeps the lists frozen before
        for n, ent in json.loads(readme.read_text(encoding="utf-8")).get("reads", {}).items():
            lists.setdefault(n, ent)
    for n, ent in lists.items():
        text = "".join(f"{t}\n" for t in ent["apart"])
        f = d / n
        if f.exists() and f.read_text(encoding="utf-8") != text:
            raise StaleArtifactError(reason="other tablets: it is frozen (write a new folder)", path=str(f), exists=True,
                                     text=f"{f} exists with other tablets: it is frozen (write a new folder)")
        f.write_text(text, encoding="utf-8", newline="\n")
    note = (f"Per planned read of {tr.card} (set, model, LM; {spec_path}), frozen before the run: the tablets the "
            "leakage audits (" + ", ".join(lab for lab, _ in tr.audits) + ") touch through the model's lineage (as "
            "the audit lists it, or as the lineage's own training ids hold the other id) or the LM, the tablets the "
            "lineage guard warns about (near-copies in every list up to the newest, other records by museum number)"
            + "".join(f", plus {lab} (benchmark/{folder})" for lab, folder in tr.apart_adds)
            + ". Each pair is reported again without the union of its two models' lists, on both sides "
            "(src/cuneiform/jobs/testread.py).")
    readme.write_text(json.dumps({"note": note, "reads": lists}, indent=1, ensure_ascii=False) + "\n",
                      encoding="utf-8", newline="\n")
    return d


def check_apart(ctx: Ctx, tr: TestRead) -> None:
    """The frozen lists against a recomputation; a pending arm not trained yet is a stand-in (its lists are frozen at
    the pre-registration), a run checks every list."""
    ctx.head("the report-apart lists (frozen) against a recomputation")
    skip = {m for m in PD.pending_of(tr) if PD.waiting(ctx, tr, m) is not None} if ctx.mode != "run" else set()
    for m in sorted(skip):
        ctx.standin(f"{m}: not trained yet: its report-apart lists are frozen at the pre-registration "
                    f"(cuneiform-test-reads freeze SPEC, once it is trained)")
    try:
        lists = planned_lists(tr, E.data_dir(), ctx.models(), skip)   # noqa: SLF001 (the guards' data root)
    except Stop as e:
        ctx.stop(str(e))
        return
    frozen: Any = SimpleNamespace(apart_dir=tr.apart_dir)  # catchup's helper reads this field only
    for n, ent in lists.items():
        try:
            fz = CU.frozen_list(frozen, n)
        except Stop as e:
            ctx.stop(str(e).replace("catchup freeze", "testread freeze"))
            continue
        now = set(ent["apart"])
        ctx.check(fz == now, f"{n}: frozen {sorted(fz)}, recomputed {sorted(now)}: re-freeze (a new folder) and "
                             "re-check the job")
        ctx.say(f"{n}: {len(fz)} tablet(s) {' '.join(sorted(fz)) or '-'}")
