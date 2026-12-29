"""reg.py diff: two models' recipes compared field by field, a difference failing unless allowed
by name."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from cuneiform.paths import code_state as CS
from cuneiform.settings import feature_flags as FF
from cuneiform import ondisk as OD, ondisk_files as ODF
from cuneiform.registry import model_state as MS

from cuneiform.registry.model_history import junk_token

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
    from typing import Any
    from cuneiform.registry.database import Registry


# ---- recipe diff (reg.py diff) -------------------------------------------------------------------------------------------
# Recipe fields compared by diff(), in print order. A difference in any of them fails the check unless allowed by name.
RECIPE_FIELDS = ("data_dirs", "data_fingerprints", "n_train", "val_split", "vocab", "init", "encoder", "arch",
                 "encoder_init",
                 "exclude_pids", "seed", "epochs", "lr_scale", "keep", "keep_epochs", "averaged_epochs", "val_from",
                 "max_cells", "train_frac", "exclude_faces", "cr_ctc", "scale_blank", "channels_last", "blank_init",
                 "ctc_prior", "dctc", "production", "masking", "ctc_shortcut", "wildcard_ctc", "env_other")
# averaged_epochs (IDEAS I-462): a checkpoint average (average_checkpoints.py) is other weights than its run's kept
# epoch, so a diff between a model and its average fails unless the averaging is allowed by name; "none" on a model
# whose record is known (an average always records its epochs in meta.json), unknown otherwise (_field)
# fields set by an environment variable of the training command (unset is a known value when the command is known)
ENV_FIELDS = ("encoder_init", "exclude_pids", "keep", "keep_epochs", "val_from", "max_cells", "train_frac",
              "exclude_faces", "cr_ctc", "scale_blank", "ctc_prior", "dctc", "production", "masking", "ctc_shortcut",
              "wildcard_ctc")
# fail even when only one side is unknown (the rest are reported when recorded on one side only)
STRICT_FIELDS = ("data_dirs", "data_fingerprints", "n_train", "val_split", "vocab", "init", "seed")
# printed, never failing: outcomes and provenance
INFO_FIELDS = ("init_carries", "best_ser", "kept_epoch", "kept_ser", "train_s", "steps_per_epoch",
               "lineage_source", "recipe_source",
               "job", "job_how", "commit", "trained")


def _field(m: dict[str, Any], f: str) -> object:
    if f == "val_split":
        return None if m["val_pids_n"] is None else f"{m['val_pids_n']} tablets, sha1 {m['val_pids_sha1'][:10]}"
    if f == "vocab":
        return None if m["vocab_size"] is None else f"{m['vocab_size']} entries, sha1 {m['vocab_sha1'][:10]}"
    if f == "scale_blank" and m[f]:            # meta.json's record vs a trace's "count": compare the rule
        try:
            return json.loads(m[f]).get("rule", m[f])
        except ValueError:
            return m[f]
    v = m[f]
    if f in ("init", "averaged_epochs") and (v is None or pd.isna(v)) and m.get("lineage_source") != "unknown":
        return "none (from scratch)" if f == "init" else "none"      # averaged_epochs: the run's own weights (I-462)
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        # an option the training command did not set: "unset" when its whole environment is known (a meta.json recipe
        # or a trace trace_env could read: env_other is then recorded, "{}" at least), unknown otherwise (rule 4)
        known = m["recipe_source"] != "unknown" and isinstance(m.get("env_other"), str)
        return "unset" if f in ENV_FIELDS and known else None
    return v


PIPELINE_FIELD = "pipeline"   # meta.json "pipeline" (I-338): read from the model's meta.json, not a table column


def _meta_of(mdir: Path) -> dict[str, Any]:
    """A model's meta.json as read (empty when it has none)."""
    f = Path(mdir) / "meta.json"
    return OD.ModelMeta.read(f).as_dict() if f.is_file() else {}


def pipeline_of(mdir: Path) -> str | None:
    """A model's meta.json "pipeline" block as one line (behaviour versions, experiment flags, legacy overrides), or
    None for a model trained before the stamp (I-338)."""
    p = _meta_of(mdir).get("pipeline")
    if not p:
        return None
    parts = [f"{k} {v}" for k, v in sorted((p.get("behaviour") or {}).items())]
    parts += [f"{k}={v}" for k, v in sorted(FF.stamp_flags(p).items())]   # experiments today (featureflags v2)
    parts += [f"legacy {x}" for x in p.get("legacy") or []]
    return ", ".join(parts)


def _pipeline_raw(mdir: Path) -> dict[str, Any] | None:
    return _meta_of(mdir).get("pipeline")


def _pipeline_flags_covered(reg: Registry, A: dict[str, Any], B: dict[str, Any], a: str, b: str,
                            allow: Iterable[str]) -> bool:
    """True when the two stamps differ only in experiment flags (same behaviours, same legacy overrides) and each
    differing flag is the same setting as an allowed recipe difference: its name is that field's name (MASKING ->
    masking) or appears in the allowed field's differing values (BATCH_SHAPE in env_other). The stamp records the
    flag a second time (I-338), so allowing the setting allows its stamp; anything else in the stamp still fails."""
    pa, pb = (_pipeline_raw(reg.data / "models" / m) or {} for m in (a, b))
    if (pa.get("behaviour") or {}) != (pb.get("behaviour") or {}) or (pa.get("legacy") or []) != (pb.get("legacy") or []):
        return False
    fa, fb = FF.stamp_flags(pa), FF.stamp_flags(pb)
    differing = {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
    if not differing:
        return False
    moved = [f for f in allow if f in RECIPE_FIELDS and _field(A, f) != _field(B, f)]
    return all(any(k.lower() == f or k in str(_field(A, f)) or k in str(_field(B, f)) for f in moved)
               for k in differing)


# ---- word models (data/models/reading/, python -m cuneiform.word_model_train; IDEAS I-596) -------------------------------
# The registry's models table holds the sign readers only; a word model's recipe is its .meta.json. Compared fields, in
# print order: the training command's arguments (args) and the pairs' recipe stamps; "pairs" is the pair file with its
# SHA-1 (the training data). INFO fields are printed, never failing.
WORD_FIELDS = ("pairs", "code", "kind", "epochs", "seed", "noise", "source", "threads", "gold_words", "gold_parse",
               "script")
WORD_ARGS = ("code", "kind", "epochs", "seed", "noise", "source", "threads")
WORD_INFO = ("commit", "chosen_epoch", "heldout_sign_acc", "n_texts", "written")
WORD_SUFFIXES = (".pt", ".pkl")


def word_model_file(reg: Registry, m: str) -> Path | None:
    """The word model M names under data/models/reading/ (its file name, or its stem when exactly one of WORD_SUFFIXES
    exists); None when M is no word model there."""
    d = reg.data / "models" / "reading"
    if Path(m).suffix in WORD_SUFFIXES:
        return d / m if (d / m).is_file() else None
    got = [d / f"{m}{s}" for s in WORD_SUFFIXES if (d / f"{m}{s}").is_file()]
    return got[0] if len(got) == 1 else None


def word_fields(f: Path) -> dict[str, object]:
    """The compared and INFO fields of the word model F, from its .meta.json (a missing one stops: FileNotFoundError)."""
    meta = f.with_name(f.stem + ".meta.json")
    if not meta.is_file():
        raise FileNotFoundError(f"{meta} missing: the word model's recipe is unknown")
    d = ODF.WordModelMeta.read(meta).as_dict()
    args = d.get("args") or {}
    out: dict[str, object] = {k: args.get(k) for k in WORD_ARGS}
    out["pairs"] = f"{d.get('pairs')} (sha1 {str(d.get('pairs_sha1'))[:10]})"
    out.update({k: d.get(k) for k in ("gold_words", "gold_parse", "script", *WORD_INFO)})
    return out


def word_recipe_diff(fa: Path, fb: Path, allow: Collection[str]) -> tuple[list[str], int]:
    """The two word models' recipes: each WORD_FIELDS field equal or allowed by name; INFO fields printed."""
    A, B = word_fields(fa), word_fields(fb)
    out, fail = [f"recipe diff {fa.name} -> {fb.name} (word models)"
                 + (f" (allowed: {', '.join(allow)})" if allow else "")], False
    for f in (f for f in WORD_FIELDS if A[f] != B[f]):
        ok = f in allow
        fail |= not ok
        out.append(f"  {'ok' if ok else 'XX'} {f}: {A[f]} -> {B[f]}" + ("" if ok else "   <- not allowed"))
    out.extend(f"  .  {f}: {A[f]} -> {B[f]}" for f in WORD_INFO if A[f] != B[f])
    out.append("RESULT: " + ("DIFFERENT beyond the allowed fields" if fail else "same recipe up to the allowed fields"))
    return out, int(fail)


def word_diff(reg: Registry, a: str, b: str, allow: Collection[str]) -> tuple[list[str], int] | None:
    """diff() when A or B is a word model (data/models/reading/, by file name or stem): word_recipe_diff, or status 2
    for a word model against a sign reader or an allowed name that is no WORD_FIELDS field; None when neither is."""
    wa, wb = word_model_file(reg, a), word_model_file(reg, b)
    if wa is None and wb is None:
        return None
    if wa is None or wb is None:
        return [(f"{a if wa is None else b}: no such word model under {reg.rel(reg.data / 'models' / 'reading')} "
                 "(a word model is compared with a word model)")], 2
    bad = [x for x in allow if x not in WORD_FIELDS]
    if bad:
        return [f"--allow {', '.join(bad)}: not a word model recipe field (fields: {', '.join(WORD_FIELDS)})"], 2
    return word_recipe_diff(wa, wb, allow)


def diff(reg: Registry, a: str, b: str, allow: Collection[str] = ()) -> tuple[list[str], int]:
    """(lines to print, exit status) comparing the recipes of models A and B: two word models by word_diff, two sign
    readers by reader_diff."""
    w = word_diff(reg, a, b, allow)
    return w if w is not None else reader_diff(reg, a, b, allow)


def reader_diff(reg: Registry, a: str, b: str, allow: Collection[str] = ()) -> tuple[list[str], int]:
    """(lines to print, exit status) comparing the recipes of models A and B. Status 1 when a RECIPE_FIELDS field
    (or the "pipeline" stamp of both meta.json files, I-338) differs and is not in `allow`, when either model was
    trained from uncommitted code (meta.json "code_state", I-393) and "dirty" is not in `allow`, when either vocabulary
    holds junk tokens (never allowable: a garbled label is a bug, not a recipe choice), or when a model is missing; a
    field unknown on both sides is reported, not failed.
    A model still unfinished (models "unfinished": no meta.json yet, its recipe read from state.pt and its traced
    command) makes the diff PROVISIONAL: said at the top, a field it has not recorded yet is reported as such (not as a
    difference), and the status is 1 whatever else holds (an unfinished model is never compared as finished)."""
    bad = [x for x in allow if x not in (*RECIPE_FIELDS, PIPELINE_FIELD, CS.ALLOW)]
    if bad:
        return [(f"--allow {', '.join(bad)}: not a recipe field (fields: "
                 f"{', '.join((*RECIPE_FIELDS, PIPELINE_FIELD, CS.ALLOW))})")], 2
    ms = {}
    for m in (a, b):
        df = reg.df("SELECT * FROM models WHERE model = ?", [m])
        if df.empty:
            return [f"{m}: no such model under {reg.rel(reg.data / 'models')}"], 1
        ms[m] = df.iloc[0].to_dict()
    A, B = ms[a], ms[b]
    out = [f"recipe diff {a} -> {b}" + (f" (allowed: {', '.join(allow)})" if allow else ""),
           *MS.diff_notes(unf := MS.diff_unfinished(ms))]
    fail = _recipe_lines(out, (a, A), (b, B), allow, unf)
    fail |= _pipeline_lines(out, reg, (a, A), (b, B), allow)
    fail |= CS.diff_report(out, {m: _meta_of(reg.data / "models" / m) for m in (a, b)}, CS.ALLOW in allow)   # I-393
    fail |= _vocab_lines(out, reg, a, b)
    for f in INFO_FIELDS:
        va, vb = _field(A, f), _field(B, f)
        if va != vb:
            out.append(f"  .  {f}: {va} -> {vb}")
    out.append((res := MS.diff_result(fail, unf))[0])
    return out, res[1]


def _recipe_lines(out: list[str], ma: tuple[str, dict[str, Any]], mb: tuple[str, dict[str, Any]],
                  allow: Collection[str], unf: dict[str, str]) -> bool:
    """reader_diff's RECIPE_FIELDS lines, appended to OUT; True when a difference is not allowed. MA, MB: (model, its
    models row); UNF: MS.diff_unfinished's answer."""
    (a, A), (b, B) = ma, mb
    fail = False
    for f in RECIPE_FIELDS:
        va, vb = _field(A, f), _field(B, f)
        if va == vb:
            if va is None:
                out.append(f"  ?  {f}: unknown for both")
            continue
        if (va is None) != (vb is None) and (f not in STRICT_FIELDS or unf):
            # recorded on one side only (an older model whose recipe was never recorded, against one trained since
            # train_face writes meta.json "recipe"): reported, not failed, or every comparison with an older control
            # would stop on options nobody wrote down. The data, val split, vocabulary, init and seed (STRICT_FIELDS)
            # still fail when one side is unknown: a comparison cannot vouch for data or labels it cannot see. With an
            # unfinished model (its end not recorded yet) the result is PROVISIONAL and never passes (modelstate).
            out.append(MS.one_side(f, (a, va), (b, vb), unf))
            continue
        ok = f in allow
        fail |= not ok
        out.append(f"  {'ok' if ok else 'XX'} {f}: {va if va is not None else 'unknown'} -> "
                   f"{vb if vb is not None else 'unknown'}" + ("" if ok else "   <- not allowed"))
        if f == "data_dirs" and _field(A, "data_fingerprints") == _field(B, "data_fingerprints"):
            out.append("       (same fingerprints: the same rows and tablets under other names)")
    return fail


def _pipeline_lines(out: list[str], reg: Registry, ma: tuple[str, dict[str, Any]], mb: tuple[str, dict[str, Any]],
                    allow: Collection[str]) -> bool:
    """reader_diff's line for the two meta.json "pipeline" stamps (I-338: behaviour versions, legacy overrides),
    appended to OUT when they differ; True when the difference is not allowed."""
    (a, A), (b, B) = ma, mb
    pa, pb = (pipeline_of(reg.data / "models" / m) for m in (a, b))
    if pa == pb:
        return False
    if pa is None or pb is None:
        out.append(f"  ?  {PIPELINE_FIELD}: {pa or 'not stamped'} -> {pb or 'not stamped'}   (stamped on one side "
                   "only: a model trained before I-338; not failed)")
        return False
    covered = _pipeline_flags_covered(reg, A, B, a, b, allow)
    ok = PIPELINE_FIELD in allow or covered
    out.append(f"  {'ok' if ok else 'XX'} {PIPELINE_FIELD}: {pa} -> {pb}" + ("" if ok else "   <- not allowed")
               + ("   (only experiment flags whose setting is an allowed difference above)"
                  if covered and PIPELINE_FIELD not in allow else ""))
    return not ok


def _vocab_lines(out: list[str], reg: Registry, a: str, b: str) -> bool:
    """reader_diff's vocabulary lines for models A and B, appended to OUT; True when either holds junk tokens."""
    fail = False
    va = [t for (t,) in reg.rows("SELECT token FROM vocab WHERE model = ? ORDER BY idx", [a])]
    vb = [t for (t,) in reg.rows("SELECT token FROM vocab WHERE model = ? ORDER BY idx", [b])]
    if va != vb:
        only_a, only_b = sorted(set(va) - set(vb)), sorted(set(vb) - set(va))
        out.append(f"     vocabulary: {len(va)} -> {len(vb)} entries; only in {a}: {len(only_a)} {only_a[:8]}; "
                   f"only in {b}: {len(only_b)} {only_b[:8]}"
                   + ("; same entries in another order" if not only_a and not only_b else ""))
    for m, v in ((a, va), (b, vb)):
        j = [t for t in v if junk_token(t)]
        if j:
            fail = True
            out.append(f"  XX {m}: {len(j)} JUNK vocabulary entries (UTF-8 read as cp1252, FINDINGS §86 item 75), "
                       f"e.g. {j[:5]}   <- never allowed")
    return fail
