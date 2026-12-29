"""One output vocabulary for paired training arms, its rows mapped from a parent reader (IDEAS I-472, F-0339).

Two arms that should differ only in their data (I-472's five-period control and its treatment with the D6 periods
added) must start from one output layer: the same classes in the same rows, each row with the same weights. train_face
alone gives them different layers: its vocabulary is the init's classes, <nl>, then each sign seen >= 3 times in that
arm's own training rows (face_ctc.train_vocab), so each arm grows its own tail, and it copies the init's output rows by
position, so a parent class that the arms' gold parse renames (v7's OSL numeral glyphs and sign entries) keeps a dead
row while the same sign under its new name starts from nothing.

shared_tokens   one vocabulary from the arms' pooled training rows (each row once: pooled_rows), threshold 3 as
                train_vocab's: the parent's classes that occur, in the parent's order, <nl>, then the other signs,
                sorted. Parent classes that no longer occur (renamed, or rare under the new labels) get no row.
aliases         {class: parent classes naming the same sign}: a parent class written as a prediction and read under the
                arms' gold parse as one other sign (writing.class_token, score.token_options; v7 rule glyph: 2(U) is
                |U.U|), and an OSL value that v7 rule entry names by another sign than the parent's parse did (hi: DIN
                under v5, HI under v7; oslentries.entry_names).
row_sources     each shared row's source: "exact" (the parent's row of the same name; blank and unknown included),
                "alias" (the mean of its alias rows' weights and biases), else "fresh" (one seeded initialisation,
                built once and given to both arms).
mapped_head     the output layer's weight and bias from those sources.
arm_problem     why train_face would not train an arm on exactly the shared rows: its own train_vocab, given the
                shared vocabulary as the init's, must return it unchanged (then a face_init_dir holding the mapped head
                trains both arms on identical rows with train_face as it is: its positional copy is the identity).
unknown_tokens  the arm tokens that the shared vocabulary encodes as <unk> (a sign seen fewer than 3 times in the pool),
                per period: train_face trains them as the unknown class, so they are counted, never dropped."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from cuneiform.errors import CheckFailedError, ConfigError, StaleArtifactError
from cuneiform import atf as A
from cuneiform import writing as W
from cuneiform.reader.vocab import UNREAD, Vocab

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

Row = dict[str, Any]              # a training row: "signs", "period", and the key pooled_rows reads ("path")
NL = "<nl>"                       # face_arrays.NL
MIN_COUNT = 3                     # face_ctc.train_vocab's threshold


def pooled_rows(arms: Mapping[str, Sequence[Row]], key: Callable[[Row], str] = lambda r: r["path"]) -> list[Row]:
    """The arms' training rows, each once (by KEY; an arm row seen in two arms counts once, as train_vocab counts it
    in either). Two rows under one key with different signs stop (rule 4): the arms must read the same labels."""
    seen: dict[str, Row] = {}
    for rows in arms.values():
        for r in rows:
            k = key(r)
            if k in seen and seen[k]["signs"] != r["signs"]:
                raise CheckFailedError(subject=f"row {k}", reason="the arms hold different signs for it; build both from "
                                                                  "one label version", check="agreement")
            seen.setdefault(k, r)
    return list(seen.values())


def shared_tokens(parent: Sequence[str], rows: Iterable[Sequence[str]], min_count: int = MIN_COUNT) -> list[str]:
    """Vocab tokens (no blank, no unknown) of the pooled ROWS (each a training row's signs): the PARENT's classes
    seen >= MIN_COUNT times, in the parent's order, <nl>, then the other signs seen as often, sorted."""
    cnt: Counter[str] = Counter(t for r in rows for t in r)
    if UNREAD in cnt:
        raise ConfigError(reason=f"training rows hold {cnt[UNREAD]:,} {UNREAD} targets (IDEAS I-537's retired class)",
                          setting="UNREAD_TARGET")
    kept = [t for t in parent if t != NL and cnt[t] >= min_count]
    rest = sorted(t for t, c in cnt.items() if c >= min_count and t != NL and t not in set(kept))
    return [*kept, NL, *rest]


def read_as(name: str, gold_parse: str) -> tuple[str, ...]:
    """The visible signs the class NAME stands for when a reader writes it (writing.class_token) and it is read
    under GOLD_PARSE, with the options score.load_prediction reads a predicted line under (score.token_options: the
    parse's options less dollar_surfaces; cuneiform.score is a layer above this one); <nl> is itself."""
    if name == NL:
        return (NL,)
    opts = {k: v for k, v in A.gold_parse_options(gold_parse).items() if k != "dollar_surfaces"}
    toks = A.tokenize(W.class_token(name), **opts)
    return tuple(t.sign for t in toks if isinstance(t, A.Sign) and t.visible and t.reading != "x")


def entry_renames(parent_parse: str, gold_parse: str) -> dict[str, list[str]]:
    """{sign under GOLD_PARSE: the signs under PARENT_PARSE it takes values from, sorted} for the OSL values v7 rule
    entry names by another sign (oslentries.entry_names; empty unless GOLD_PARSE holds numeral_v7 and PARENT_PARSE
    does not). A rename moves one reading, not the whole parent class: an alias from it seeds a row, nothing more."""
    if not A.gold_parse_options(gold_parse)["numeral_v7"] or A.gold_parse_options(parent_parse)["numeral_v7"]:
        return {}
    from cuneiform import oslentries as OE
    out: dict[str, set[str]] = {}
    for val in OE.entry_names(A.REF):
        r = A.to_ascii(val).lower()
        old, new = A.sign_name(r), A.sign_name(r, True)
        if old != new:
            out.setdefault(new, set()).add(old)
    return {k: sorted(v) for k, v in out.items()}


def aliases(parent: Sequence[str], parent_parse: str, gold_parse: str) -> dict[str, list[str]]:
    """{sign: the PARENT classes (its vocab tokens) that name it under GOLD_PARSE, other than itself}: classes read
    as exactly one other sign (read_as), and the sign each v7 entry rename moved off a parent class (entry_renames).
    A class read as several signs (v7 rules sixty and unit split a count) is nobody's alias."""
    have = set(parent)
    out: dict[str, list[str]] = {}
    for c in parent:
        r = read_as(c, gold_parse)
        if len(r) == 1 and r[0] != c:
            out.setdefault(r[0], []).append(c)
    for new, olds in entry_renames(parent_parse, gold_parse).items():
        for old in olds:
            if old in have and old not in out.get(new, []):
                out.setdefault(new, []).append(old)
    return out


def row_sources(shared: Vocab, parent: Vocab, alias: Mapping[str, Sequence[str]]) -> list[tuple[str, list[int]]]:
    """Per row of SHARED: ("exact", [the parent's row of the same name]), ("alias", [the parent rows of ALIAS[name]])
    or ("fresh", []). Blank and unknown are rows 0 and 1 of both, exact."""
    out: list[tuple[str, list[int]]] = []
    for t in shared.itos:
        if t in parent.stoi:
            out.append(("exact", [parent.stoi[t]]))
        elif t in alias and len(alias[t]):
            out.append(("alias", [parent.stoi[a] for a in alias[t]]))
        else:
            out.append(("fresh", []))
    return out


def mapped_head(sources: Sequence[tuple[str, list[int]]], weight: torch.Tensor, bias: torch.Tensor,
                fresh: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """The shared output layer (weight V x D, bias V) from the parent's WEIGHT and BIAS by SOURCES: a row from several
    parent rows takes their mean weight and the logsumexp of their biases (the merged classes' prior mass); a fresh
    row is FRESH's row of the same index (one seeded initialisation of the shared size, the same for both arms)."""
    fw, fb = fresh
    if fw.shape != (len(sources), weight.shape[1]) or fb.shape != (len(sources),):
        raise CheckFailedError(reason=f"fresh head {tuple(fw.shape)} does not fit {len(sources)} rows of width "
                                      f"{weight.shape[1]}", check="invariant")
    w, b = fw.clone(), fb.clone()
    for i, (_, rows) in enumerate(sources):
        if rows:
            w[i] = weight[rows].mean(0)
            b[i] = torch.logsumexp(bias[rows], 0)
    return w, b


def fresh_head(n_in: int, n_out: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """nn.Linear(N_IN, N_OUT)'s default initialisation under SEED, drawn from a generator of its own (the global
    streams untouched)."""
    g = torch.Generator().manual_seed(seed)
    bound = 1 / n_in ** 0.5                         # nn.Linear.reset_parameters: kaiming_uniform(a=sqrt 5) = U(+-1/sqrt n)
    w = torch.empty((n_out, n_in)).uniform_(-bound, bound, generator=g)
    b = torch.empty((n_out,)).uniform_(-bound, bound, generator=g)
    return w, b


def arm_problem(shared: Vocab, arms: Mapping[str, Sequence[Row]]) -> str | None:
    """Why train_face, started from a face_init_dir whose vocab.json is SHARED, would not train some arm on exactly
    SHARED's rows (face_ctc.train_vocab, its own function), or None."""
    from cuneiform.reader import face_ctc as F
    for name, rows in arms.items():
        got = F.train_vocab(list(rows), shared).itos
        if got != shared.itos:
            extra = [t for t in got if t not in shared.stoi][:5]
            return f"arm {name}: train_vocab gives {len(got)} rows, not the shared {len(shared)} (new: {extra})"
    return None


def unknown_tokens(rows: Iterable[Row], vocab: Vocab) -> dict[str, dict[str, int]]:
    """Per period (row["period"]): tokens, tokens encoded as <unk>, rows holding one, and rows."""
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        s = out.setdefault(r["period"], {"tokens": 0, "unknown": 0, "rows_with_unknown": 0, "rows": 0})
        n = sum(t not in vocab.stoi for t in r["signs"])
        s["tokens"] += len(r["signs"]); s["unknown"] += n; s["rows_with_unknown"] += n > 0; s["rows"] += 1
    return out


def digest(tokens: Sequence[str]) -> str:
    """SHA-256 of a vocabulary's tokens as vocab.json writes them (Vocab.save: json.dump of the list)."""
    return hashlib.sha256(json.dumps(list(tokens)).encode()).hexdigest()


def record(shared: Vocab, parent: Vocab, sources: Sequence[tuple[str, list[int]]], seed: int) -> dict[str, Any]:
    """The mapping as a JSON record: vocabulary digests, counts by source kind, each alias row's parent classes,
    the fresh rows' names and the parent classes left without a row."""
    kinds = Counter(k for k, _ in sources)
    return {"shared_vocab_sha256": digest(shared.itos[2:]), "parent_vocab_sha256": digest(parent.itos[2:]),
            "rows": len(shared), "parent_rows": len(parent), "by_source": dict(kinds), "fresh_seed": seed,
            "alias": {shared.itos[i]: [parent.itos[j] for j in rows]
                      for i, (k, rows) in enumerate(sources) if k == "alias"},
            "fresh": [shared.itos[i] for i, (k, _) in enumerate(sources) if k == "fresh"],
            "parent_without_row": [t for t in parent.itos if t not in shared.stoi]}


def state_digest(state: Mapping[str, torch.Tensor]) -> str:
    """Hash names, shapes, dtypes and values, including buffers, independently of torch.save's container."""
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(json.dumps([key, list(value.shape), str(value.dtype)]).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class PairedInit:
    """Load once per arm before training. Keep the export as face_init for lineage and put recipe in both records."""

    vocab: Vocab
    state: dict[str, torch.Tensor]
    recipe: dict[str, Any]

    def load(self, model: torch.nn.Module, train_vocab: Vocab) -> None:
        """Check the actual training vocabulary, then copy (never share) all parameters and buffers."""
        if digest(train_vocab.itos) != self.recipe["ordered_rows_sha256"]:
            raise StaleArtifactError(reason="train_vocab differs from the paired initialization")
        model.load_state_dict(self.state, strict=True)
        if state_digest(model.state_dict()) != self.recipe["state_sha256"]:
            raise StaleArtifactError(reason="loaded model differs from the paired initialization")


@dataclass(frozen=True)
class HeadMapping:
    parent_parse: str
    gold_parse: str
    seed: int


def paired_init(  # strict-ok: unused-symbol called by hand in the I-472 CPU preflight before actual v7 crops exist
    export: Path, pins: Mapping[str, str], original: Sequence[Row], expanded: Sequence[Row], mapping: HeadMapping,
) -> PairedInit:
    """I-472, after splitting and filtering, before sampling. Each path denotes one whole training face.

    Use the reviewed export's file SHA-256s, never a bare remapped directory. The caller still checks guard,
    split and crop provenance and constructs both networks with the exported architecture and blank init off.
    """
    for name in ("face.pt", "vocab.json", "arch.json", "meta.json"):
        with (export / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != pins.get(name):
                raise StaleArtifactError(subject=str(export / name), reason="expected the pinned parent export",
                                         path=str(export / name))
    arms = {"A": original, "B": expanded}
    pooled = pooled_rows(arms)
    periods = {r["period"] for r in original}
    base = {r["path"]: r for r in original}
    common = {r["path"]: r for r in expanded if r["period"] in periods}
    if (not original or len(original) != len(base) or len(expanded) != len({r["path"] for r in expanded})
            or len(expanded) <= len(original) or common != base):
        raise CheckFailedError(reason="expected distinct faces and identical original rows in the expanded arm",
                               check="agreement")
    parent = Vocab.load(export / "vocab.json")
    shared = Vocab(shared_tokens(parent.itos[2:], (r["signs"] for r in pooled)))
    if (why := arm_problem(shared, arms)) is not None:
        raise SystemExit(why)
    sources = row_sources(shared, parent, aliases(parent.itos[2:], mapping.parent_parse, mapping.gold_parse))
    state = torch.load(export / "face.pt", map_location="cpu", weights_only=True)
    w, b = state["fc.weight"], state["fc.bias"]
    if w.shape[0] != len(parent) or b.shape != (len(parent),) or len(parent.stoi) != len(parent):
        raise CheckFailedError(reason="parent vocabulary and head do not identify unique rows", check="agreement")
    fresh = fresh_head(w.shape[1], len(shared), mapping.seed)
    state["fc.weight"], state["fc.bias"] = mapped_head(sources, w, b, fresh)
    recipe = {**record(shared, parent, sources, mapping.seed), "parent": export.name, "export_sha256": dict(pins),
              "parent_parse": mapping.parent_parse, "gold_parse": mapping.gold_parse,
              "ordered_rows_sha256": digest(shared.itos), "state_sha256": state_digest(state)}
    return PairedInit(shared, state, recipe)
