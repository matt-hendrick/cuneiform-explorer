"""A period's measured numbers for a release (IDEAS I-529), all read or computed from scored reads, none typed by hand:

  measure        a set's read (its read of record, or a named read of that set with the reason) under the status the
                 config gives it (final_test / validation / historical, checked against the set's frozen role):
                 sign P / R / F1, the SER with its CI and the wrong-tablet control, the CER with the words (its
                 ser.json); whole lines and numeral signs (its scorecard.parquet, cuneiform.scorecard: counted on
                 validation and dev reads only); the scored tablets' languages (the release's CDLI catalogue); the
                 reader and decoder that made the read. A figure with no source is None and named in the measure's
                 missing with the reason; each figure given names its record (public sources, provenance sources).
                 Nothing is scored here.
  calibration    FINDINGS §65's isotonic map, confidence -> P(right), fitted on a scored read of the drafts' model
                 (cuneiform.calibration; VERSION names the method)
  precision_at   sign precision of the lines at or over the line threshold, and the precision of each kind of fact
                 (cuneiform.facts) those lines give, against the facts of the gold (the definition of the deleted
                 4fd99a9e0e:scripts/metrics/index_eval.py, which §51 quoted), with tablet-bootstrap CIs

The gold is read as each read was scored (runs.RunGold); a missing gold file stops (runs.fetch_gold: never fetched
here)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from cuneiform.errors import CheckFailedError, ConfigError, CuneiformError, MissingInputError, StaleArtifactError
from cuneiform import atf as A
from cuneiform import facts as FX
from cuneiform import ondisk as OD
from cuneiform import records as RC
from cuneiform import runs as RU
from cuneiform import score as S
from cuneiform import calibration as CAL
from cuneiform import edition as EDN
from cuneiform import scorecard as SCF
from cuneiform.paths import repo_files as AR
from cuneiform.release import receipt as RCP
from . import exclusions as EX
from . import public as PUB
from . import years as YR
from cuneiform import ondisk_reads as ORD
from .figures import LanguageCounts, LineCounts, Measure, MeasureProvenance, NumeralCounts
from .files import Calibration, Doubt, Precision

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .config import MeasureConfig, ReleaseConfig

CALIBRATION_VERSION = CAL.VERSION              # cuneiform.calibration.fit_isotonic(hits, bins=20), FINDINGS §65
CALIBRATION_METHOD = "isotonic regression over 20 bins of the model's confidence"   # the same, for readers
BOOT_N, BOOT_SEED = 2000, 0


def run_model(d: Path) -> tuple[str, str]:
    """(model, reader) of the read in folder D: config.json's model (its folder name), else the model named in the
    predictions' reader ("facectc:<model>:<detector>", the reads before config.json); a read naming neither stops."""
    preds = RU.preds(d)
    readers = {p.get("reader") for p in preds.values()}
    if len(readers) != 1:
        raise CheckFailedError(subject=str(d), reason=f"{len(readers)} readers in one read "
                                                      f"({sorted(map(str, readers))[:3]})", check="agreement")
    reader = str(readers.pop())
    cfg = OD.RunConfig.read_if(d / "config.json")
    if cfg is not None and cfg.model is not None:
        return Path(cfg.model).name, reader
    parts = reader.split(":")
    if len(parts) < 2 or not parts[1]:
        raise MissingInputError(subject=str(d), reason=f"no config.json model and the reader {reader!r} names none")
    return parts[1], reader


def decoder(d: Path) -> str:
    """The decoder of the read in folder D: its decode_witness version (cuneiform.settings.feature_flags.BEHAVIOURS,
    I-604; recipebehaviour.decode_witness_of), "off" for a read before it (the frozen-snapshot confidences). A
    calibration fitted on one decoder's confidences does not describe the other's."""
    from cuneiform import recipebehaviour as RB
    cfg = OD.RunConfig.read_if(d / "config.json")
    return RB.decode_witness_of(cfg.as_dict() if cfg is not None else None)


def check_calibration_inputs(drafts: Path, calibration_dir: Path) -> None:
    """Compare actual reader inputs before fitting a calibration, even for identically named models."""
    from cuneiform import recipebehaviour as RB

    def inputs(folder: Path) -> dict[str, Any]:
        cfg = OD.RunConfig.read_if(folder / "config.json")
        identity = RB.calibration_input(cfg.as_dict()) if cfg is not None else None
        if identity is None:
            raise ConfigError(reason=f"{folder.name}: incomplete reader, vocabulary or decoding identity for "
                                     "calibration", setting="calibration.run")
        return identity

    actual, fitted = inputs(drafts), inputs(calibration_dir)
    if actual != fitted:
        diff = sorted(k for k in actual.keys() | fitted.keys() if actual.get(k) != fitted.get(k))
        raise ConfigError(reason=f"calibration read {calibration_dir.name} differs from {drafts.name} in "
                                 f"{', '.join(diff)}", setting="calibration.run")


@dataclass(frozen=True)
class Drafts:
    """What a measure is compared with: the period drafts' model (its research name, and model_identity's SHA-1s),
    its public label, the drafts' decoder settings (decoder_settings), whether the period publishes words (False:
    sign-only, no CER) and the scorecard counting rules a measure's line counts must have been counted under
    (scorecard_report.rules(), passed in: scorecard_report imports line_tally, which imports this module)."""
    model: str
    label: str
    decoder: dict[str, str | int | float | None]
    words: bool
    identity: dict[str, str | None] = field(default_factory=dict)
    rules: dict[str, Any] = field(default_factory=dict)


# the statuses a set's frozen role (evalsets.frozen_sets; None: not a frozen set) allows: a validation figure is never
# a test figure, and only a historical one may come from tablets outside the frozen sets (coordinator 2026-12-18:
# lb-val-pilot149 stays historical, no benchmark promotion)
STATUS_ROLES: dict[str, tuple[str | None, ...]] = {"final_test": ("test",), "validation": ("val", "dev"),
                                                   "historical": ("test", "val", "dev", None)}
IDENTITY = ("model_sha1", "weights_vocab_sha1")     # the reader's bytes (recipebehaviour.calibration_input's)
NO_SCRIPT = "No source the release reads records each tablet's script."
NO_WORDS = "This period publishes signs only, without words, so no character error rate is given."
NO_CER = "No character error rate: these readings were not split into words."
TEST_LINES = ("Whole lines and numeral signs are counted on validation readings only; none were counted on these "
              "test tablets.")
NO_COUNTS = "No whole-line or numeral counts were made for this reading."
NO_NUMERAL = "The reader wrote no numeral sign on these tablets, so there is no numeral precision."
GLYPH_NUMERAL_WHY = ("These figures are glyph recovery at reference numeric positions: the transliterations were read "
                     "with each numeral named by its glyph, which a number shares with other readings (1(disz) and "
                     "disz are one glyph), so the reader's own numerals cannot be told apart from those glyphs and "
                     "its intended value is not inferred.")
NO_NUMERAL_PREDICTED = "No count of the reader's numerals is given. " + GLYPH_NUMERAL_WHY
NO_NUMERAL_PRECISION = "No numeral precision is given. " + GLYPH_NUMERAL_WHY
NO_GOLD = "No published transliteration of this tablet was available to score against."
NO_DECODER ="The scored readings record no decoding settings."
NO_DECODING = ("The scored readings or the drafts record no decoding settings, so whether they were decoded alike is "
               "not known.")
PUBLIC_SOURCES = {
    "sign": "The sign scores of the scored readings against the published transliterations of these tablets.",
    "cer": "The character error rate of the scored readings' words against the published transliterations.",
    "lines": "The line counts of the scored readings against the published transliterations.",
    "numerals": ("The numeral sign counts of the scored readings against the published transliterations: each "
                 "numeral sign is its count and unit together, and a match is that sign read at its place."),
    "numerals_glyph": ("Glyph recovery at reference numeric positions: the positions where the published "
                       "transliterations read a numeral, and those where the scored readings wrote the same glyph."),
    "model": "The reader recorded with the scored readings.",
    "decoder": "The decoding settings recorded with the scored readings.",
}


def frozen_sets() -> list[tuple[str, str, list[str], str]]:
    """The frozen evaluation sets, (code, role, ids, source) as evalsets.frozen_sets gives them."""
    from cuneiform import evalsets as E
    return E.frozen_sets()


def set_role(set_code: str) -> str | None:
    """SET_CODE's frozen role (test, val or dev; frozen_sets), None for a set that is not frozen."""
    return {c: r for c, r, _ids, _src in frozen_sets()}.get(set_code)


def read_set(d: Path, frozen: Callable[[str], str | None] | None = None) -> str:
    """The set the read in folder D names, as word_measure.run_set names it: config.json's set_code, else its source
    run's name, else the run's name before its first dot, each without a -sel / -seld suffix (a selection reads its
    set); the first that is a frozen set (FROZEN: set_role), else the first named. A read before config.json is named
    by its run name. A read naming none stops. For a set that is not frozen: a frozen set's read is found by its
    tablets (tablets())."""
    cfg = OD.RunConfig.read_if(d / "config.json")
    c = cfg.as_dict() if cfg is not None else {}
    names = [c.get("set_code"), (c.get("source_run") or "").lstrip("_"), d.name.split(".", 1)[0]]
    codes = [re.sub(r"-seld?$", "", str(n)) for n in names if n not in (None, "")]
    if not codes:
        raise ConfigError(subject=d.name, reason="the read names no set", setting="measured.run")
    is_frozen = frozen or set_role
    return next((x for x in codes if is_frozen(x) is not None), codes[0])


def pred_pids(d: Path) -> list[str]:
    """The tablets the read in folder D has predictions for (runs.pred_pids)."""
    return RU.pred_pids(d)


def ser_stale(run: str, runs_root: Path) -> str | None:
    """Why RUN's ser.json no longer matches its predictions, words and gold (ser.stale), None when it does."""
    from cuneiform import ser as SR
    return SR.stale(run, runs_root)


def pid_sha1(pids: Iterable[str]) -> str:
    """The SHA-1 of tablet ids PIDS, sorted, one per line."""
    return hashlib.sha1("\n".join(sorted(pids)).encode()).hexdigest()


def model_identity(d: Path) -> dict[str, str | None]:
    """The reader's bytes as config.json of the read in folder D records them (IDENTITY; None each when not)."""
    cfg = OD.RunConfig.read_if(d / "config.json")
    c = cfg.as_dict() if cfg is not None else {}
    return {k: (str(c[k]) if c.get(k) else None) for k in IDENTITY}


def decoder_settings(d: Path) -> dict[str, str | int | float | None]:
    """The decoder of the read in folder D as two reads are compared: config.json's decoding and scale, its
    decode_witness (decoder()) and its sign LM's SHA-1 and weights (None each when not recorded)."""
    cfg = OD.RunConfig.read_if(d / "config.json")
    c = cfg.as_dict() if cfg is not None else {}
    raw = c.get("lm")
    lm: dict[str, Any] = raw if isinstance(raw, dict) else {}
    return {"decoding": c.get("decoding"), "scale": c.get("scale"), "decode_witness": decoder(d),
            **{f"lm_{k}": lm.get(k) for k in ("sha1", "alpha", "beta", "blank")}}


def public_decoder(d: Path) -> str:
    """How the read in folder D was decoded, in plain words (public.decode; "not recorded" before config.json)."""
    cfg = OD.RunConfig.read_if(d / "config.json")
    return PUB.decode(None if cfg is None else cfg.as_dict())


@dataclass(frozen=True)
class Expect:
    """What a read's scorecard must agree with: its set, the tablets ser.json scored, ser.json's inputs (the
    predictions' SHA-1 and gold) and the counting rules (scorecard_report.rules()); base: the set the scorecard may
    name for a read of part of a forward version (Tablets.base), else None."""
    set_code: str
    pids: frozenset[str]
    inputs: dict[str, Any]
    rules: dict[str, Any]
    base: str | None = None


def line_counts(run: str, runs_root: Path, expect: Expect
                ) -> tuple[LineCounts, NumeralCounts, dict[str, str], str] | None:
    """(lines, numerals, missing, the record) of RUN's scorecard.parquet (cuneiform.scorecard, arm "all": every line
    the reader wrote), None when the read has none. A stale file (scorecard.load: its inputs; EXPECT's rules, the
    caller's scorecard_report.rules(), passed in because scorecard_report imports line_tally, which imports this
    module) stops, as does one of another set, other tablets or other predictions or gold than ser.json's, or one
    without the reference counts."""
    f = AR.run_dir(run, runs=runs_root) / SCF.FILE
    if not f.is_file():
        return None
    df, meta = SCF.load(run, runs_root)
    if meta.get("rules") != expect.rules:
        raise StaleArtifactError(reason=f"counted under other rules than scorecard_report.rules(): uv run python "
                                        f"{SCF.SCRIPT} count {run} --force", path=str(f), exists=True)
    if meta.get("set_code") not in {expect.set_code, expect.base} - {None} or meta.get("tablets") != len(expect.pids):
        raise CheckFailedError(subject=run, reason=f"its {SCF.FILE} counts {meta.get('tablets')} tablets of "
                                                   f"{meta.get('set_code')}, its ser.json {len(expect.pids)} of "
                                                   f"{expect.set_code}", check="agreement")
    if differ := [k for k in ("preds_sha1", "gold_parse", "gold_revision") if meta.get(k) != expect.inputs.get(k)]:
        raise CheckFailedError(subject=run, reason=f"its {SCF.FILE} and ser.json differ in {', '.join(differ)}",
                               check="agreement")
    df = df[(df.arm == "all") & (df.grp == "all")]
    if (got := set(map(str, df.pid))) != expect.pids:
        raise CheckFailedError(subject=run, reason=f"its {SCF.FILE} counts other tablets than ser.json scored "
                                                   f"({len(got - expect.pids)} not scored, "
                                                   f"{len(expect.pids - got)} uncounted)", check="agreement")
    tot = df.groupby("metric").value.sum()
    if absent := [k for k in ("refs", "explicit_num") if k not in tot.index]:
        raise CheckFailedError(subject=run, reason=f"its {SCF.FILE} has no {', '.join(absent)} count",
                               check="agreement")

    def n(metric: str) -> int:        # a count the tally only adds to when it occurs: absent under these rules is 0
        return int(tot.get(metric, 0))
    lines = LineCounts(reference=n("refs"), omitted=n("omitted"), eligible=n("eligible"), exact=n("exact"))
    record = (f"runs/{run}/{SCF.FILE} arm all ({meta['version']}, preds {meta['preds_sha1']}, gold "
              f"{meta['gold_parse']} {meta['gold_revision']})")
    refs, hits = n("explicit_num"), n("recovered_explicit_num")
    if glyph_numerals(str(meta["gold_parse"])):      # pred_num / false_num find no numeral by its glyph: withheld
        return (lines, NumeralCounts(kind="glyphs_at_reference_numerals", references=refs, matches=hits,
                                     predicted=None, precision=None),
                {"numerals.predicted": NO_NUMERAL_PREDICTED, "numerals.precision": NO_NUMERAL_PRECISION}, record)
    pred = n("pred_num")
    nums = NumeralCounts(kind="numeral_signs", references=refs, matches=hits, predicted=pred,
                         precision=round((pred - n("false_num")) / pred, 4) if pred else None)
    return lines, nums, ({} if pred else {"numerals.precision": NO_NUMERAL}), record


def glyph_numerals(parse: str) -> bool:
    """Whether gold parse PARSE names a numeral by its glyph (numeral_v7: 1(disz) and disz are DISZ), so a predicted
    numeral cannot be told from that glyph: the numerals are then glyph recovery at reference numeric positions."""
    return bool(A.gold_parse_options(parse)["numeral_v7"])


@dataclass(frozen=True)
class Tablets:
    """A measure's tablets: those scored (ser.json), the frozen set's (None: not frozen), the excluded and the refused
    ids with their reasons, how the read's set was found, and the set records.read_set_code gives a read of part of
    a forward version (_set_of; None otherwise)."""
    scored: frozenset[str]
    set_ids: frozenset[str] | None
    excluded: dict[str, str]
    refused: dict[str, str]
    how: str
    base: str | None = None


def forward_chain(code: str) -> list[str]:
    """CODE and the sets it is a forward version of, newest first (evalsets.forward_chain)."""
    from cuneiform import evalsets as E
    return E.forward_chain(code)


def versioned_part(mc: MeasureConfig, d: Path, how: str) -> str:
    """How a read (folder D) of part of the forward version MC.set (records.read_set_code found its base, or several
    sets: HOW) is that version's: only for an approved validation figure (status validation on a frozen val or dev
    version) whose non-held-out exclusions are a pinned screen (MC.screen); the config names the version, which holds
    every tablet read, and tablets() then requires its exclusions and refusals to state exactly the rest (the exact
    roster), and measure() the per-tablet gold bytes of the regen receipt (corrections included). A version that
    corrects gold (runs.set_gold) needs the read scored on its corrections (summary.json gold_set, as the read's name
    gives it). Anything else stops."""
    code = mc.set
    if mc.status != "validation" or set_role(code) not in ("val", "dev"):
        raise ConfigError(subject=code, reason=f"{d.name} reads part of the forward version {code}: measured as that "
                                               "version only for a validation figure on a frozen validation set",
                          setting="measured.status")
    if mc.screen is None:
        raise ConfigError(subject=code, reason=f"{d.name} reads part of the forward version {code}: name the pinned "
                                               "screen its exclusions are (screen)", setting="measured.screen")
    sj = d / "summary.json"         # its gold_set read directly: runs.RunGold would open the gold files to check them
    scored_on = json.loads(sj.read_text(encoding="utf-8")).get("gold_set") if sj.is_file() else None
    if RU.set_gold(code) and scored_on != code:
        raise ConfigError(subject=code, reason=f"{d.name} reads part of {code}, whose gold it corrects, but was not "
                                               f"scored on those corrections: name the read {code}.<...> (rule 4)")
    return f"{how}; named {code}, a forward version holding all its tablets"


def _set_of(mc: MeasureConfig, role: str, read: tuple[str, Path, set[str]]
            ) -> tuple[frozenset[str] | None, str, str | None]:
    """(MC's frozen set's ids or None, how, the set records.read_set_code named for a read of part of a forward
    version, else None) when the read (run, folder, its predicted tablets) reads MC's set: a frozen set's read by its
    tablets (records.read_set_code: all of them, or part of the one frozen set holding them; or part of MC's set, a
    forward version, when the rule finds its base or several sets: versioned_part), another set's by its name
    (read_set)."""
    use, d, read_pids = read
    ids = {c: frozenset(i) for c, _r, i, _s in frozen_sets()}.get(mc.set)
    if ids is None:
        code, how = read_set(d), "named by the read"
    else:
        cfg = OD.RunConfig.read_if(d / "config.json")
        source = cfg.as_dict().get("source_run") if cfg is not None else None
        code, how = RC.read_set_code(read_pids, source, use, frozen_sets())
        older = forward_chain(mc.set)[1:]
        if code != mc.set and older and read_pids <= ids and (code is None or code in older):
            return ids, versioned_part(mc, d, how), code
    if code != mc.set:
        raise ConfigError(subject=mc.set, reason=f"{use} reads {code} ({how}), not {mc.set}: one measure, one set",
                          setting=f"measured.{role}.run")
    return ids, how, None


def tablets(mc: MeasureConfig, role: str, use: str, d: Path, ser: dict[str, Any]) -> Tablets:
    """The tablets of MC's read USE (folder D, its ser.json SER), checked: the roster (the frozen set less MC's
    exclusions and less the refusals: MC's stated ones, and the predicted tablets ser.json left unscored for want of
    gold, NO_GOLD, as many as its no_gold count) is exactly the tablets ser.json scored, and the scorecard's
    (line_counts); every scored tablet was predicted; an excluded tablet is neither read, scored nor refused; every
    tablet of the set in a held-out benchmark set (valgold.held_out) is excluded, whatever the gold. Any other
    difference stops: a part of a set is never measured as the whole."""
    read_pids = set(pred_pids(d))
    scored = frozenset(ser["ser"].get("per_tablet") or {})
    if len(scored) != ser["ser"]["tablets"]:
        raise CheckFailedError(subject=use, reason=f"ser.json lists {len(scored)} scored tablets, counts "
                                                   f"{ser['ser']['tablets']}", check="agreement")
    ids, how, base = _set_of(mc, role, (use, d, read_pids))
    for kind, stated in (("refusals", mc.refusals), ("exclusions", mc.exclusions)):
        if stated and ids is None:
            raise ConfigError(subject=mc.set, reason=f"{kind} are tablets of a frozen set; this set is not frozen",
                              setting=f"measured.{role}.{kind}")
    out = set(mc.exclusions)
    unscored = read_pids - scored          # read, not scored: ser.json's no-gold tablets (counted below)
    refused = {**dict.fromkeys(sorted(unscored - out), NO_GOLD), **mc.refusals} if ids is not None else {}
    roster = scored if ids is None else ids - set(refused) - out
    problems = EX.accounting(mc, ids or frozenset(), read_pids, held=EX.manifest_held(mc))
    problems += [f"{len(x)} {what} ({', '.join(sorted(x)[:3])})" for x, what in (
        (roster - scored, "roster tablets ser.json did not score"),
        (scored - roster, "tablets ser.json scored outside the roster"),
        (scored - read_pids, "scored tablets without a prediction"),
    ) if x]
    if len(unscored) != ser.get("no_gold", 0):
        problems.append(f"{len(unscored)} predicted tablets not scored, ser.json counts {ser.get('no_gold')} "
                        "without gold")
    if problems:
        raise CheckFailedError(subject=use, reason=f"its tablets disagree with {mc.set}: {'; '.join(problems)}",
                               check="agreement")
    return Tablets(scored=scored, set_ids=ids, excluded=dict(sorted(mc.exclusions.items())), refused=refused, how=how,
                   base=base)


PNUM = re.compile(r"^P\d{6}$")


def languages(pids: list[str], catalogue: tuple[str, dict[str, dict[str, Any]]],
              aliases: dict[str, set[str]] | None = None) -> LanguageCounts | None:
    """PIDS by the language CATALOGUE (snapshot name, catalogue) gives them, each looked up under every id of its
    object (cuneiform.idaliases; ALIASES: its table, default the frozen one): the catalogue entries' distinct
    languages, joined by "; " when they differ; no_language, a tablet whose entries give none; not_in_catalogue, a
    tablet with no entry. None when no tablet has a language."""
    from cuneiform import idaliases as IA
    _name, cat = catalogue
    table = IA.load() if aliases is None else aliases
    counts: Counter[str] = Counter()
    none = absent = 0
    for pid in pids:
        entries = [cat[x] for x in sorted(IA.close([pid], table)) if PNUM.match(x) and x in cat]
        langs = sorted({str(e.get("language") or "").strip() for e in entries} - {""})
        if langs:
            counts["; ".join(langs)] += 1
        elif entries:
            none += 1
        else:
            absent += 1
    if not counts:
        return None
    return LanguageCounts(counts=dict(sorted(counts.items())), no_language=none, not_in_catalogue=absent)


@dataclass
class Sources:
    """A measure's figures' sources, public (plain words, Measure.sources) and exact (the record, run and version,
    MeasureProvenance.sources), and the figures it lacks with the reason (Measure.missing)."""
    public: dict[str, str]
    exact: dict[str, str]
    missing: dict[str, str]

    def give(self, key: str, public: str, exact: str) -> None:
        self.public[key], self.exact[key] = public, exact


def same_reader(got: str, ident: dict[str, str | None], drafts: Drafts) -> bool:
    """Whether a read of model GOT (its IDENTITY SHA-1s IDENT) is the drafts' model: by the SHA-1s both reads record
    (a file name is no identity), else by the model's name."""
    shared = [k for k in IDENTITY if ident.get(k) is not None and drafts.identity.get(k) is not None]
    if shared:
        return all(ident[k] == drafts.identity[k] for k in shared)
    return got == drafts.model


def _reader(mc: MeasureConfig, role: str, drafts: Drafts, read: tuple[str, Path]
            ) -> tuple[str, str, bool, dict[str, str | None]]:
    """(model, reader, same model as the drafts, its identity) of READ (run, its folder) for MC, with the checks
    measure() names."""
    use, d = read
    got, reader = run_model(d)
    ident = model_identity(d)
    same = same_reader(got, ident, drafts)
    if not same and mc.status == "final_test":
        raise ConfigError(subject=mc.set, reason=f"{use} is a read by {got} {ident}, the drafts are {drafts.model}'s "
                                                 f"{drafts.identity}: name a read of the drafts' model on {mc.set} in "
                                                 "the config (run, and why it stands in for the read of record)")
    if not same and not (mc.model_label or "").strip():
        raise ConfigError(subject=mc.set, reason=f"{use} is a read by {got}, not the drafts' {drafts.model}: give its "
                                                 "public model_label", setting=f"measured.{role}.model_label")
    if same and mc.model_label is not None:
        raise ConfigError(subject=mc.set, reason=f"{use} is the drafts' own model's read: its label is the period's "
                                                 "(model_label null)", setting=f"measured.{role}.model_label")
    PUB.plain({f"measured.{role}.model_label": mc.model_label}, mc.set, (got, use, mc.set))
    return got, reader, same, ident


def _counts(src: Sources, read: tuple[str, str | None], runs_root: Path, expect: Expect, note: str
            ) -> tuple[LineCounts | None, NumeralCounts | None]:
    """The line and numeral counts of READ (run, its set's frozen role): none for a test read (the scorecard counts
    validation and dev reads only) or a read never counted, each lack in SRC with its reason; NOTE ends their public
    sources (gold_note)."""
    use, srole = read
    counted = None if srole == "test" else line_counts(use, runs_root, expect)
    if counted is None:
        why = TEST_LINES if srole == "test" else NO_COUNTS
        src.missing |= {"lines": why, "numerals": why}
        return None, None
    lines, nums, lacks, record = counted
    src.missing |= lacks
    src.give("lines", PUBLIC_SOURCES["lines"] + note, record)
    glyph = nums.kind == "glyphs_at_reference_numerals"
    src.give("numerals", PUBLIC_SOURCES["numerals_glyph" if glyph else "numerals"] + note, record)
    return lines, nums


def _languages(src: Sources, use: str, pids: list[str],
               catalogue: tuple[str, dict[str, dict[str, Any]]]) -> LanguageCounts | None:
    """The scored tablets PIDS of USE by their catalogue language, or the lack in SRC."""
    from cuneiform import idaliases as IA
    lang = languages(pids, catalogue)
    if lang is None:
        src.missing["languages"] = (f"No scored tablet has a language in the CDLI catalogue of {catalogue[0]}, under "
                                    "any number it carries.")
    else:
        src.give("languages", f"The language column of the CDLI catalogue of {catalogue[0]}, for the scored tablets "
                              "under every number they carry.",
                 f"CDLI catalogue snapshot {catalogue[0]} column language, the tablets of runs/{use}/ser.json "
                 f"ser.per_tablet with their aliases ({IA.ALIASES_FILE})")
    return lang


def _decoder(src: Sources, use: str, d: Path, drafts: Drafts) -> tuple[str | None, bool | None,
                                                                         dict[str, str | int | float | None]]:
    """(the read's decoder in plain words, whether it is the drafts', its settings), each lack in SRC."""
    dec = decoder_settings(d)
    if dec["decoding"] is None:
        src.missing["decoder"] = NO_DECODER
        plain = None
    else:
        src.give("decoder", PUBLIC_SOURCES["decoder"],
                 f"runs/{use}/config.json decoding, scale, lm, pipeline decode_witness")
        plain = public_decoder(d)
    same = None if dec["decoding"] is None or drafts.decoder.get("decoding") is None else dec == drafts.decoder
    if same is None:
        src.missing["same_decoder_as_drafts"] = NO_DECODING
    return plain, same, dec


def _ser(use: str, d: Path) -> dict[str, Any]:
    """USE's ser.json (folder D), read: a missing one stops. _current checks it is current."""
    f = d / "ser.json"
    if not f.is_file():
        raise MissingInputError(reason=f"{f} missing: its SER, CI and control come from it (python -m "
                                       f"cuneiform.ser_records {use})", path=str(f))
    return ORD.RunSer.read(f).as_dict()


def _current(use: str, d: Path, runs_root: Path) -> None:
    """Stop when USE's ser.json (folder D) is stale: its predictions, words or gold changed since (ser_stale)."""
    if (why := ser_stale(use, runs_root)) is not None:
        raise StaleArtifactError(reason=why, path=str(d / "ser.json"), exists=True)


def gold_of(mc: MeasureConfig, role: str) -> tuple[Path, dict[str, str]]:
    """(the gold folder MC's read was scored on, its provenance): the data root's gold, or MC's validation-only gold
    folder (release.valgold), verified against the pinned set files and MC's manifest SHA-256; it must hold MC's set,
    whose held-out tablets MC must state as exclusions."""
    if mc.gold is None:
        return Path(RU.GOLD), {"source": "data root"}
    from . import valgold as VG
    folder = Path(mc.gold.dir)
    sha, man = VG.verify(folder)
    where = f"measured.{role}.gold"
    if sha != mc.gold.manifest_sha256:
        raise ConfigError(subject=mc.set, reason=f"{folder}'s manifest SHA-256 is {sha}, the config pins "
                                                 f"{mc.gold.manifest_sha256}", setting=where)
    entry = man["sets"].get(mc.set)
    if entry is None:
        raise ConfigError(subject=mc.set, reason=f"{folder} holds no gold of {mc.set} (it holds "
                                                 f"{', '.join(man['sets'])})", setting=where)
    if missing := sorted(set(entry["excluded"]) - set(mc.exclusions)):
        raise ConfigError(subject=mc.set, reason=f"{folder} holds out {', '.join(missing)}: state each as an "
                                                 "exclusion with its reason", setting=f"measured.{role}.exclusions")
    return folder, {"source": "validation sets", "dir": folder.name, "manifest_sha256": sha,
                    "version": str(man["version"])}


def settle(mc: MeasureConfig, role: str, runs_root: Path
           ) -> tuple[str, dict[str, Any] | None, str | None, Path, dict[str, Any], Tablets]:
    """(the read used, its record when it is the read of record (else None), the set's frozen role, its runs root, its ser.json, its
    checked tablets) of MC (ROLE) from ids alone, before any gold file is opened or anything scored: the status the
    set's frozen role allows (STATUS_ROLES: an unfrozen set is historical only), a stand-in's reason, and tablets()'s
    roster and accounting (MC.runs: the isolated runs root it was regenerated into, default RUNS_ROOT)."""
    srole = set_role(mc.set)
    if srole not in STATUS_ROLES[mc.status]:
        kind = f"a {srole} set" if srole is not None else "a set that is not frozen"
        raise ConfigError(subject=mc.set, reason=f"{kind} cannot give a {mc.status} figure: validation and test "
                                                 "figures stay separate, and only a historical figure may come from "
                                                 "tablets outside the frozen sets", setting=f"measured.{role}.status")
    use, rec = _read(mc, role, srole)
    if rec is None and not (mc.why or "").strip():
        raise ConfigError(subject=mc.set, reason=f"{use} is not its read of record, and the config gives no reason",
                          setting="why")
    root = Path(mc.runs) if mc.runs is not None else runs_root
    d = AR.run_dir(use, runs=root)
    ser = _ser(use, d)
    return use, rec, srole, root, ser, tablets(mc, role, use, d, ser)


def preflight(planned: Iterable[tuple[str, str, MeasureConfig]], runs_root: Path) -> None:
    """Every PLANNED measure (period code, role, config) of a build settled from ids alone (settle) before any of
    them, or anything else of the build, opens a gold file or scores: a bad roster or accounting in one period stops
    the build before another's test measure is read. A validation figure of a set a pinned screen covers names it
    (screen_problem), whatever the release."""
    for code, role, mc in planned:
        if (why := EX.screen_problem(mc)) is not None:
            raise ConfigError(subject=mc.set, reason=why, setting=f"periods.{code}.measured.{role}.screen")
        settle(mc, role, runs_root)


def planned(cfg: ReleaseConfig, runs_root: Path) -> ReleaseConfig:
    """CFG once every measure of every period settled (preflight), before the build reads any edition, gold or
    score."""
    preflight(((code, role, mc) for code, pc in sorted(cfg.periods.items()) for role, mc in pc.measured.items()),
              runs_root)
    return cfg


def gold_note(inputs: dict[str, Any], gold: dict[str, str]) -> str:
    """The sentence a measure's scored figures' sources end with: the parse version and gold revision its gold was
    read under, and which gold (GOLD: gold_of's provenance)."""
    where = ("the frozen transliterations kept with the validation set's own file"
             if gold["source"] == "validation sets" else "the project's frozen transliteration files")
    return (f" The transliterations are {where}, read with transliteration parse version {inputs['gold_parse']} "
            f"(gold revision {inputs['gold_revision']}).")


def _read(mc: MeasureConfig, role: str, srole: str | None) -> tuple[str, dict[str, Any] | None]:
    """(run, the set's read of record or None) of MC: MC's run when named (a stand-in, never the read of record:
    its record is not looked up, so a set whose read of record is pending can be measured), else the set's read of
    record (a set that is not frozen, or one without a read of record, stops: name its run and why)."""
    if mc.run is not None:
        return mc.run, None
    if srole is None:
        raise ConfigError(subject=mc.set, reason="not a frozen set, so it has no read of record: name its run",
                          setting=f"measured.{role}.run")
    try:
        rec = RC.read_of_record(mc.set)
    except KeyError as e:
        raise ConfigError(subject=mc.set, reason=f"{e.args[0]}: name a read of it (run) and why it stands in",
                          setting=f"measured.{role}.run") from None
    return str(rec["run"]), rec


def measure(mc: MeasureConfig, role: str, drafts: Drafts, runs_root: Path,
            catalogue: tuple[str, dict[str, dict[str, Any]]]) -> tuple[Measure, MeasureProvenance]:
    """(the figures of MC (a configured set, its label and status) for a release of DRAFTS; their provenance): the
    set's read of record, or MC's run (a read of that set, with MC's why: why it stands in; published as not the read
    of record, with no record finding). Refused: a status the set's frozen role does not allow (STATUS_ROLES: an
    unfrozen set is historical only), a read of another set, tablets that disagree (tablets()), a final_test read by
    another model than the drafts' (a release confirms the model that wrote its drafts; a final test decoded
    otherwise is allowed and says so in same_decoder_as_drafts), a read by another model without its public
    model_label, a model_label on the drafts' own model, a stand-in without its reason, a gold folder that does not
    verify, a validation read without its regen receipt, or gold bytes other than its receipt's (gold_of, receipt.bound).
    The order: the status, the read and its ser.json's scored ids, the tablet accounting (tablets(), accounting():
    ids only), and only then anything that opens a gold file (ser.json's staleness, the gold folder, the gold bytes).
    MC.runs: the isolated runs root the read was regenerated into (default RUNS_ROOT). Each scored figure's public
    source ends with its gold parse, revision and gold (gold_note). CATALOGUE: the release's CDLI catalogue (snapshot name, catalogue), for
    the scored tablets' languages. A build settles every planned measure first (preflight)."""
    use, rec, srole, root, ser, tabs = settle(mc, role, runs_root)  # ids alone: before any gold is opened
    of_record = rec is not None
    d = AR.run_dir(use, runs=root)
    _current(use, d, root)                           # its staleness check reads the gold (a version's corrections)
    got, reader, same_model, ident = _reader(mc, role, drafts, (use, d))
    gold_dir, gold = gold_of(mc, role)
    files, digest, receipt = RCP.bound({"status": mc.status, "set": mc.set, "source": gold["source"],
                                        "manifest_sha256": gold.get("manifest_sha256")}, use, root, ser, gold_dir)
    note = gold_note(ser["inputs"], gold)
    src = Sources({}, {}, {"scripts": NO_SCRIPT})
    src.give("sign", PUBLIC_SOURCES["sign"] + note, f"runs/{use}/ser.json sign, ser ({ser['ser']['version']}; gold "
                                                    f"{ser['inputs']['gold_parse']} {ser['inputs']['gold_revision']}, "
                                                    f"{gold})")
    src.give("model", PUBLIC_SOURCES["model"],
             f"{got} (runs/{use}: config.json model, else the predictions' reader {reader}; SHA-1s {ident})")
    plain, same_decoder, dec = _decoder(src, use, d, drafts)
    c = ser.get("cer") if drafts.words else None
    if c:
        src.give("cer", PUBLIC_SOURCES["cer"] + note,
                 f"runs/{use}/ser.json cer ({c['version']}, words {c.get('word_model')})")
    else:
        src.missing["cer"] = NO_CER if drafts.words else NO_WORDS
    expect = Expect(mc.set, tabs.scored, ser["inputs"], drafts.rules, tabs.base)
    lines, nums = _counts(src, (use, srole), root, expect, note)
    lang = _languages(src, use, sorted(tabs.scored), catalogue)
    m = Measure(label=mc.label, role=role, status=mc.status, frozen_set=srole is not None,
                why=None if of_record else mc.why, model=drafts.label if same_model else str(mc.model_label),
                decoder=plain, same_model_as_drafts=same_model, same_decoder_as_drafts=same_decoder,
                set_tablets=None if tabs.set_ids is None else len(tabs.set_ids), excluded=len(tabs.excluded),
                excluded_reasons=dict(sorted(Counter(tabs.excluded.values()).items())),
                eligible=None if tabs.set_ids is None else len(tabs.set_ids) - len(tabs.excluded),
                unavailable=len(tabs.refused), unavailable_reasons=dict(sorted(Counter(tabs.refused.values()).items())),
                scored=len(tabs.scored),
                sign_p=ser["sign"]["p"], sign_r=ser["sign"]["r"], sign_f1=ser["sign"]["f1"], ser=ser["ser"]["rate"],
                ser_ci=list(ser["ser"]["ci"]), ser_control=ser["ser"]["control"],
                cer=c["rate"] if c else None, cer_ci=list(c["ci"]) if c else None,
                cer_control=c["control"] if c else None, lines=lines, numerals=nums,
                languages=lang, scripts=None, sources=src.public, missing=src.missing)
    prov = MeasureProvenance(set=mc.set, set_role=srole, status=mc.status, run=use, runs_root=str(root),
                             of_record=of_record,
                             set_how=tabs.how, tablets_sha1=pid_sha1(tabs.scored),
                             set_sha1=None if tabs.set_ids is None else pid_sha1(tabs.set_ids),
                             excluded=tabs.excluded, unavailable=dict(sorted(tabs.refused.items())),
                             screen=mc.screen,
                             preds_sha1=ser["inputs"]["preds_sha1"],
                             finding=rec.get("finding") if rec is not None else None, model=got,
                             model_identity=ident, reader=reader, decoder=dec,
                             gold_parse=str(ser["inputs"]["gold_parse"]),
                             gold_revision=str(ser["inputs"]["gold_revision"]), gold=gold, gold_files=files,
                             gold_digest=digest, receipt=receipt,
                             ser_version=ser["ser"]["version"],
                             cer_version=c["version"] if c else None,
                             cer_word_model=c.get("word_model") if c else None, sources=src.exact)
    return m, prov


def _scored(run: str, runs_root: Path) -> tuple[RU.RunGold, list[tuple[str, dict[str, Any], A.Text]]]:
    tabs, _no_gold = RU.scored_tablets(run, runs_root)
    G = RU.RunGold(run, runs_root)
    return G, [(pid, pr, G(pid, gp)) for pid, pr, gp in tabs]


def calibration(run: str, why: str, runs_root: Path, drafts: Path) -> tuple[Calibration, Doubt]:
    """§65's map fitted on every scored sign of RUN (a scored read of the drafts' model), and the draft edition's
    doubt rule on the same signs (cuneiform.edition.doubt_below: the lowest DOUBT_BUDGET share by confidence)."""
    check_calibration_inputs(drafts, AR.run_dir(run, runs=runs_root))
    G, tabs = _scored(run, runs_root)
    hits = [h for _pid, pr, gold in tabs for h in S.calibration_hits(gold, pr, G.version)]
    edges, ps = CAL.fit_isotonic(hits, digits=5)
    return (Calibration(method=CALIBRATION_METHOD, why=why, n_signs=len(hits),
                        edges=[round(float(e), 5) for e in edges], p=[round(float(p), 4) for p in ps]),
            Doubt(below=EDN.doubt_below([float(h[0]) for h in hits]), share=EDN.DOUBT_BUDGET, n_signs=len(hits)))


def p_right(cal: Calibration, conf: float) -> float:
    return round(CAL.p_right(conf, (cal.edges, cal.p)), 4)


def _fact_set(lines: list[A.Line]) -> set[tuple[str, tuple[str, ...]]]:
    out = set()
    for L in lines:
        s = [x.sign for x in L.signs if x.reading != "x"]
        for kind, _q, (v0, v1) in FX.facts(s):
            out.add((kind, tuple(s[v0:v1])))
    return out


def _boot(num: np.ndarray, den: np.ndarray) -> list[float]:
    """The 95% tablet-bootstrap interval of sum(num) / sum(den)."""
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(num), size=(BOOT_N, len(num)))
    d = den[idx].sum(axis=1)
    r = np.where(d > 0, num[idx].sum(axis=1) / np.maximum(d, 1), np.nan)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


WHAT = {
    "sign": "Of the signs on lines the release includes, the share that are right.",
    "year": ("Of the year facts, the share that name the regnal year the tablet's catalogue entry gives (the year a "
             "formula names is looked up among the year formulas of edited tablets; a formula naming no known year "
             "counts as wrong)."),
    "year_verbatim": "Of the year facts, the share whose formula is written exactly as in the edition.",
    "month": "Of the month facts, the share whose month name is written exactly as in the edition.",
    "commodity": "Of the commodity facts, the share whose item is written exactly as in the edition.",
}


def _precision(num: list[int], den: list[int], run: str, what: str) -> Precision:
    """sum(NUM) / sum(DEN) with its tablet-bootstrap CI; no item counted stops (a precision of nothing is no number)."""
    n, d = np.array(num, dtype=float), np.array(den, dtype=float)
    if not d.sum():
        raise CuneiformError(subject=run, reason=f"no item to measure the {what} precision on")
    return Precision(value=round(float(n.sum() / d.sum()), 4), ci=_boot(n, d), n=int(d.sum()), what=WHAT[what])


def kept_lines(run: str, pr: dict[str, Any], thr: float) -> list[dict[str, Any]]:
    """PR's lines whose confidence is at least THR; a line without a confidence stops."""
    for i, L in enumerate(pr["lines"]):
        if not isinstance(L.get("conf"), (int, float)):
            raise MissingInputError(subject=f"{run} {pr.get('pid')} line {i}", reason="no line confidence (conf)")
    return [L for L in pr["lines"] if L["conf"] >= thr]


def _signs(lines: list[A.Line]) -> list[list[str]]:
    return [[x.sign for x in L.signs if x.reading != "x"] for L in lines]


def precision_at(run: str, thr: float, runs_root: Path,
                 years_by: tuple[YR.Namer, dict[str, dict[str, str]]] | None) -> tuple[Precision, dict[str, Precision], int]:
    """(sign precision of RUN's lines with confidence >= THR; {fact measure: precision of the facts they give}, empty
    without YEARS_BY (no facts); the year facts left out of the year measure: their tablet's catalogue names no year).
    The year measure is by the year named (cuneiform.release.years: YEARS_BY's namer, judged by its catalogue's
    dates_referenced), year_verbatim by the exact formula."""
    G, tabs = _scored(run, runs_root)
    sm, sn = [], []
    fk: dict[str, tuple[list[int], list[int]]] = {k: ([], []) for k in ("year_verbatim", "month", "commodity")}
    years: list[tuple[str, list[list[str]]]] = []
    for pid, pr, gold in tabs:
        pred = G.prediction({**pr, "lines": kept_lines(run, pr, thr)})
        sc = S.score(gold, pred, "sign")
        sm.append(sc.matched_pred)
        sn.append(sc.pred_signs)
        if years_by is not None:
            gf = _fact_set(gold.lines)
            got = _fact_set(pred.lines)
            for k, (num, den) in fk.items():
                mine = [f for f in got if f[0] == (k if k != "year_verbatim" else "year")]
                num.append(sum(f in gf for f in mine))
                den.append(len(mine))
            years.append((pid, _signs(pred.lines)))
    if years_by is None:
        return _precision(sm, sn, run, "sign"), {}, 0
    yn, yd, unjudged = YR.identity_counts(years_by[0], years, years_by[1])
    facts = {"year": _precision(yn, yd, run, "year"),
             **{k: _precision(n, d, run, k) for k, (n, d) in fk.items()}}
    return _precision(sm, sn, run, "sign"), facts, unjudged


def describe(m: Measure) -> dict[str, Any]:
    """A measure as one line of the build's report."""
    return {"set": m.label, "F1": m.sign_f1, "SER": m.ser, "CI": m.ser_ci, "control": m.ser_control}
