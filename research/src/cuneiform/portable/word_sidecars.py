"""The public copy of a word model's pairs sidecar, for a model release (IDEAS I-725).

A word model's pairs sidecar (<code>_<version>.sources.json, cuneiform.wordpairs.write_sources) is a research record:
beside the ids of the texts that trained the model it lists the evaluation tablets the pairs were guarded against
("guarded"), every text each guard left out ("left_out": exclusions, sealed sets, relatives, re-screen hits), the
near-copy screen's pairs of a candidate text and an evaluation tablet ("screen_hits", "content_hits") and the build's
lineage. A release ships the sidecar so the portable read can mark a tablet whose text trained the model (cuneiform.
word_layer --sidecar-only --mark-trained: trained_tablets, wordpairs.tablet_problem with scoring=False, both read only
"ids" and "pairs"), and the sidecar is checked against the model's meta.json there (its pairs' SHA-1 and its ids' SHA-1).
The evaluation side identifies held-out tablets and has no use in a portable read, so the public copy keeps:

  form        PUBLIC_FORM, so no reader takes the copy for a research sidecar
  code, version, pairs, pairs_sha1, ids, ids_sha1, n_texts, by_source
  recipe      only cdli_snapshot, gold_words and gold_parse (each only when the sidecar has it)

Fields are copied by name from these allowlists (KEEP, KEEP_RECIPE), so a research field added later is left out until
someone adds it here. The input must be a research sidecar this module knows: a top-level or recipe key outside
KNOWN / KNOWN_RECIPE, a missing required field, a wrong type, ids that do not match their SHA-1, a training id that is
also an evaluation id the sidecar names, or a sidecar that is not the one META's model trained on stops (ConfigError,
CheckFailedError, GuardError, StaleArtifactError), never a partial copy.

portable.release.word_files stages this copy (stage_word_sidecar) in place of the research sidecar. The reader: the portable read's word step (word_layer.add_words with sidecar_only, via
model_sources) takes the copy through wordpairs.read_portable_sources, which checks its fields, its ids against their
SHA-1 and n_texts, its version and gold stamps, and model_sources then checks its pairs_sha1 and ids_sha1 against the
meta.json; its words.json record has no "all_guarded" (pairs_checked ondisk_reads.PUBLIC_SIDECAR_CHECK). Every other
reader refuses the copy (wordpairs.read_sources, and tablet_problem with scoring), so nothing is scored, trained or
frozen with it. For a source-filtered model, the public ids cover fitting and epoch selection
within that source. The private sidecar continues to guard every text in the pair file. Local filenames are not
catalogue identities. Absence from the list does not establish unseen status. With public catalogues the list
can still identify untrained texts, including evaluation tablets."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from cuneiform import wordpairs as W
from cuneiform.errors import CheckFailedError, ConfigError, GuardError, MissingInputError, StaleArtifactError

PUBLIC_FORM = W.PUBLIC_SOURCES_FORM        # the reader's (wordpairs.read_portable_sources)
KEEP = ("form", "code", "version", "pairs", "pairs_sha1", "ids", "ids_sha1", "n_texts", "by_source", "recipe")
KEEP_RECIPE = ("cdli_snapshot", "gold_words", "gold_parse")
# every key a research sidecar on disk holds (data/derived/reading_pairs/*.sources.json, 2026-12-19); one outside them
# stops, so a new research field is looked at before a copy is made
KNOWN = frozenset({"code", "version", "script", "recipe", "n_texts", "n_lines", "n_signs", "by_source", "left_out",
                   "screen_hits", "content_hits", "ids", "guarded", "pairs", "pairs_sha1", "ids_sha1", "guarded_sha1",
                   "written", "rows_of", "retokenized", "base_provenance"})
KNOWN_RECIPE = frozenset({"cdli_periods", "ebl_script_periods", "cdli_snapshot", "ebl_export", "ebl_converter",
                          "near_copies", "same_object", "edited_before", "museum_key_rule", "screen", "gold_words",
                          "gold_parse", "texts_of"})
REQUIRED = ("code", "version", "recipe", "n_texts", "by_source", "ids", "guarded", "pairs", "pairs_sha1", "ids_sha1",
            "guarded_sha1")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_SNAPSHOT = re.compile(r"[0-9]{4}")


def _refuse(model: str, reason: str, setting: str | None = None) -> ConfigError:
    return ConfigError(subject=model, reason=reason, setting=setting)


def _str_list(v: object, model: str, key: str) -> list[str]:
    items = cast("list[object]", v) if isinstance(v, list) else None
    out = [x for x in items or () if isinstance(x, str) and x]
    if items is None or len(out) != len(items):
        raise _refuse(model, f"sidecar {key!r} is not a list of non-empty strings", key)
    return out


def _strings(v: object) -> set[str]:
    """The strings of V: V itself, or the strings of a list V."""
    if isinstance(v, str):
        return {v}
    return {x for x in cast("list[object]", v) if isinstance(x, str)} if isinstance(v, list) else set()


def _evaluation_ids(sidecar: Mapping[str, object], model: str) -> set[str]:
    """The evaluation-side ids SIDECAR names: its guarded ids, every left-out list and the screen pairs' ids."""
    out = set(_str_list(sidecar["guarded"], model, "guarded"))
    left = sidecar.get("left_out", {})
    if not isinstance(left, Mapping):
        raise _refuse(model, "sidecar 'left_out' is not a mapping", "left_out")
    for k, v in cast("Mapping[str, object]", left).items():
        out |= set(_str_list(v, model, f"left_out.{k}"))
    for key in ("screen_hits", "content_hits"):
        hits = sidecar.get(key, [])
        if not isinstance(hits, list) or not all(isinstance(h, Mapping) for h in cast("list[object]", hits)):
            raise _refuse(model, f"sidecar {key!r} is not a list of records", key)
        for h in cast("list[Mapping[str, object]]", hits):
            for v in h.values():
                out |= _strings(v)
    return out


def _known_fields(sidecar: Mapping[str, object], model: str) -> Mapping[str, object]:
    """SIDECAR's recipe, after its keys are checked against KNOWN, KNOWN_RECIPE and REQUIRED and its kept strings."""
    if "form" in sidecar:
        raise _refuse(model, f"the sidecar has a 'form' ({sidecar['form']!r}): only a research sidecar is copied",
                      "form")
    unknown = sorted(set(sidecar) - KNOWN)
    if unknown:
        raise _refuse(model, f"the sidecar has fields this module does not know: {unknown} (decide whether each is "
                             "public, then add it to KNOWN, and to KEEP only if it is)", "sidecar")
    missing = [k for k in REQUIRED if k not in sidecar]
    if missing:
        raise _refuse(model, f"the sidecar lacks {missing}", "sidecar")
    if not isinstance(sidecar["recipe"], Mapping):
        raise _refuse(model, "sidecar 'recipe' is not a mapping", "recipe")
    recipe = cast("Mapping[str, object]", sidecar["recipe"])
    unknown = sorted(set(recipe) - KNOWN_RECIPE)
    if unknown:
        raise _refuse(model, f"the sidecar's recipe has fields this module does not know: {unknown}", "recipe")
    bad = [f"recipe.{k}" for k in KEEP_RECIPE if k in recipe and not isinstance(recipe[k], str)]
    bad += [k for k in ("code", "version", "pairs") if not isinstance(sidecar[k], str) or not sidecar[k]]
    bad += [k for k in ("pairs_sha1", "ids_sha1", "guarded_sha1") if not _SHA1.fullmatch(str(sidecar[k]))]
    if "cdli_snapshot" in recipe and not _SNAPSHOT.fullmatch(str(recipe["cdli_snapshot"])):
        bad.append("recipe.cdli_snapshot")
    if bad:
        raise _refuse(model, f"sidecar fields {bad} are not non-empty strings (40-hex SHA-1s, a 4-digit snapshot "
                             "where named so)", bad[0])
    version = sidecar["version"]
    if version not in W.RECIPES:
        raise _refuse(model, f"pair version {version!r} has no recipe (wordpairs.RECIPES)", "version")
    # the stamps wordpairs.read_sources holds a sidecar to (a sidecar without gold_words was built under v1)
    stamps = {"gold_words": recipe.get("gold_words", "v1"), "gold_parse": recipe.get("gold_parse")}
    want = {"gold_words": W.RECIPES[str(version)]["gold_words"], "gold_parse": W.RECIPES[str(version)].get("gold_parse")}
    if stamps != want:
        raise CheckFailedError(subject=model, check="agreement",
                               reason=f"sidecar stamps {stamps} are not pair version {version}'s {want} "
                                      "(wordpairs.RECIPES)")
    return recipe


def _training_ids(sidecar: Mapping[str, object], model: str) -> tuple[list[str], dict[str, int]]:
    """SIDECAR's training ids and its count per source, checked against n_texts, their SHA-1 and its evaluation side."""
    by_source = sidecar["by_source"]
    if not isinstance(by_source, Mapping):
        raise _refuse(model, "sidecar 'by_source' is not a mapping of source to count", "by_source")
    counts = {k: v for k, v in cast("Mapping[object, object]", by_source).items()
              if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)}
    if len(counts) != len(by_source):
        raise _refuse(model, "sidecar 'by_source' is not a mapping of source to count", "by_source")
    ids = _str_list(sidecar["ids"], model, "ids")
    n = sidecar["n_texts"]
    if not isinstance(n, int) or isinstance(n, bool) or n != len(ids) or sum(counts.values()) != n:
        raise CheckFailedError(subject=model, check="agreement",
                               reason=f"sidecar n_texts {n!r}, {len(ids)} ids and by_source total "
                                      f"{sum(counts.values())} do not agree")
    if ids != sorted(set(ids)):
        raise CheckFailedError(subject=model, check="agreement", reason="sidecar ids are not sorted and unique")
    if W.ids_sha(ids) != sidecar["ids_sha1"]:
        raise CheckFailedError(subject=model, check="agreement", reason="sidecar ids do not match their SHA-1")
    if W.ids_sha(_str_list(sidecar["guarded"], model, "guarded")) != sidecar["guarded_sha1"]:
        raise CheckFailedError(subject=model, check="agreement", reason="sidecar guarded ids do not match their SHA-1")
    both = set(ids) & _evaluation_ids(sidecar, model)
    if both:
        raise GuardError(subject=model, guard="evaluation-text", ids=tuple(sorted(both)),
                         reason=f"{len(both)} training ids are also evaluation-side ids in the sidecar: the public "
                                "copy would name them")
    return ids, counts


def _same_model(sidecar: Mapping[str, object], meta: Mapping[str, object], model: str) -> None:
    """Stop unless SIDECAR is the sidecar of the pairs META's model trained on (what the sidecar-only read checks)."""
    pairs_name = str(meta.get("pairs", "")).replace("\\", "/").rsplit("/", 1)[-1]
    for got, want, what in ((sidecar["pairs"], pairs_name, "pairs"),
                            (sidecar["pairs_sha1"], meta.get("pairs_sha1"), "pairs_sha1"),
                            (sidecar["ids_sha1"], meta.get("sources_ids_sha1"), "sources_ids_sha1")):
        if got != want:
            raise StaleArtifactError(subject=model, reason=f"the sidecar's {what} {got!r} is not the meta.json's "
                                                           f"{want!r}: not the pairs this model trained on")


def _selected_ids(pairs: Path | None, source: object, meta: Mapping[str, object],
                  sidecar: Mapping[str, object], counts: Mapping[str, int]) -> list[str]:
    """Replay the training source filter only after authenticating the full private pair file."""
    from cuneiform.word_model_train import heldout, rows

    model = str(meta.get("model"))
    if not isinstance(source, str) or source not in ("cdli", "ebl"):
        raise _refuse(model, "unknown word model source")
    if pairs is None or not pairs.is_file():
        raise MissingInputError(reason="source-filtered word model needs its original pairs", path=str(pairs))
    if W.sha1_file(pairs) != sidecar["pairs_sha1"]:
        raise _refuse(model, "wrong pair file for source filter")
    ids = sorted(str(r["pid"]) for r in rows(pairs, source))
    if (not ids or len(set(ids)) != len(ids) or len(ids) != counts.get(source)
            or len(ids) != meta.get("n_texts") or not set(ids).issubset(cast("list[str]", sidecar["ids"]))):
        raise _refuse(model, "source filter disagrees with word model text inventory")
    if meta.get("kind") == "bilstm":
        selected = heldout(ids)
        if len(selected) != meta.get("n_heldout_texts") or W.ids_sha(selected) != meta.get("heldout_pids_sha1"):
            raise _refuse(model, "source filter disagrees with word model epoch selection")
    return ids


def public_word_sidecar(sidecar: Mapping[str, object], *, meta: Mapping[str, object],
                        pairs: Path | None = None) -> dict[str, object]:
    """The public copy of the research pairs sidecar SIDECAR of the word model whose meta.json is META (the module doc):
    only the allowlisted fields, checked first. Pure: SIDECAR and META are not changed."""
    if not isinstance(sidecar, Mapping) or not isinstance(meta, Mapping):
        raise _refuse("word model", "the sidecar and the meta.json must be mappings (parsed JSON objects)")
    model = str(meta.get("model", "word model"))
    recipe = _known_fields(sidecar, model)
    ids, counts = _training_ids(sidecar, model)
    _same_model(sidecar, meta, model)
    source = meta.get("source")
    if source is not None:
        ids = _selected_ids(pairs, source, meta, sidecar, counts)
        counts = {str(source): len(ids)}
    elif meta.get("n_texts", len(ids)) != len(ids):
        raise _refuse(model, "word model text count differs without a source filter")
    out: dict[str, object] = {"form": PUBLIC_FORM, "code": sidecar["code"], "version": sidecar["version"],
                              "pairs": None, "pairs_sha1": sidecar["pairs_sha1"], "ids": ids,
                              "ids_sha1": W.ids_sha(ids), "n_texts": len(ids), "by_source": counts,
                              "recipe": {r: recipe[r] for r in KEEP_RECIPE if r in recipe}}
    if tuple(out) != KEEP:
        raise CheckFailedError(subject=model, check="invariant", reason=f"public fields {list(out)} are not KEEP")
    return out


def dumps(public: Mapping[str, object]) -> str:
    """The public copy's file text: sorted keys, UTF-8 characters as they are, one newline at the end."""
    return json.dumps(public, indent=0, ensure_ascii=False, sort_keys=True) + "\n"


def stage_word_sidecar(src: Path, dest: Path, *, meta: Mapping[str, object],
                       pairs: Path | None = None) -> str:
    """Write DEST, the public copy (public_word_sidecar) of the research sidecar SRC of META's model. SRC is only
    read; DEST is written through a temporary file beside it and must not be SRC."""
    src, dest = Path(src), Path(dest)
    if dest.resolve() == src.resolve():
        raise ConfigError(subject=str(dest), reason="the public copy would overwrite the research sidecar",
                          setting="dest")
    if not src.is_file():
        raise MissingInputError(reason=f"{src} missing: the word model's pairs sidecar", path=str(src))
    try:
        sidecar = json.loads(src.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as x:
        raise ConfigError(subject=str(src), reason=f"not a JSON sidecar ({x})", setting="src") from None
    public = public_word_sidecar(sidecar, meta=meta, pairs=pairs)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(dumps(public))
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return str(public["ids_sha1"])
