"""Feature flags (IDEAS I-338): one declarative list of every environment variable that switches or tunes what the
pipeline computes, of the behaviour that used to sit behind a flag and now always runs, and of the only way to run an
old behaviour again. Nothing to remember (AGENTS.md rule 4): adopted behaviour is not a setting.

  FLAGS       a flag that is still a setting, with its status:
                experiment  an open card's experiment (owning card required). get() refuses it once that card is done
                            or killed: an experiment is adopted (its flag retired, below) or dropped (notebook/REMOVED.md,
                            cuneiform.settings.removed_options), never left as a switch;
                choice      a genuine value a period's recipe or a job chooses: the model's LM and its weights, the blank
                            penalty, the seed, KEEP, LR_SCALE, the data a model trains on ...;
                guard       an explicit, recorded exception to a guard (LINEAGE_UNKNOWN_OK, PRE_TEST2 ...): a job sets it
                            with its reason, and the run records it.
              Code reads a flag only through get(NAME): an undeclared name, a value outside the declared ones, a value of
              the wrong type and an experiment whose card is closed all stop (FlagError).
  BEHAVIOURS  adopted behaviour that always runs, with its version. Its old flag is retired: set to the adopted value it
              is accepted and changes nothing (an old config.json / meta.json env replays), set to anything else the
              script stops. Every run's config.json and every model's meta.json carry a "pipeline" block (pipeline():
              the behaviour versions of that script, the experiment flags set, the legacy overrides in force), and
              `reg.py diff` / `recipe.py check` show it.
  LEGACY      the only way to run an old behaviour: a declared override (id, owning card, the behaviours it turns off
              or pins to an earlier version, the reason, the jobs that use it), named by the job in
              PIPELINE_LEGACY=<id>[,<id>]. Its card must be open; the stamp records it. Used where a paired comparison
              must match a read or a model made before the behaviour was adopted (off) or changed (pinned: the view
              filter's v0 beside its v1). When its card closes it is retired (RETIRED_LEGACY, I-419): no job names it
              again, and it stays declared only to describe the outputs made under it.
  The typed accessor is generated from FLAGS with pydantic-settings (settings_class: one class per script, its fields
  the flags it reads, named and read as the same environment variables, so jobs and `recipe.py env` are unchanged);
  get() validates one value by the same declared type. FLAGS stays the one source; nothing declares a flag twice.
  REMOVED     experiment flags deleted with their code after their verdict (I-632; owner 2026-12-13: a flag lives only
              while its test runs): the card, the finding, the last commit that had the code and the scripts that read
              it. Each script that read one stops when it is set (cuneiform.settings.removed_options, its ledger
              notebook/REMOVED.md); get() names the commit to run to reproduce it.
  INPUTS      environment variables that are not flags: paths, id lists, worker counts, a dry run, the data root, the
              GPU's visibility, a study's or a metric's own parameters. Each has its reason.
tests/repo/test_featureflags.py fails on a direct environment read (os.environ, os.getenv) of a declared flag outside this
module, on a name read that is neither a flag nor an input, on a declared flag nothing reads (or read by a file it does
not list), on an experiment or legacy override whose card is done or killed, on a retired flag still read anywhere, and
on a queued or pending job that sets a retired flag. `reg.py featureflags` lists the registry;
docs/reference/feature-flags.md has the generated table (cuneiform.build_featureflags)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from pydantic import TypeAdapter
    from pydantic_settings import BaseSettings

from cuneiform.errors import ConfigError
from cuneiform.settings import edge_versions as EDV
from cuneiform.paths import repo_files as AR
from cuneiform.paths.data_root import REPO

ROOT = REPO
LEGACY_ENV = "PIPELINE_LEGACY"
STATUSES = ("experiment", "choice", "guard")
KINDS = ("str", "int", "float", "path", "bit", "bool")  # bit: "1" | "0" -> True | False; bool: a recipe boolean
CARRIERS = ("env", "recipe")
CLOSED = ("done", "killed")
VERSION = "featureflags v2 (I-419)"                     # stamped with every pipeline block (v2: I-079's PERIODS,
#                                                         PERIOD_BALANCE, PERIOD_REPLAY are choices, no longer in "flags")


class FlagError(ValueError):
    """A flag read or set against the registry: stop, never fall back."""


@dataclass(frozen=True)
class Flag:
    name: str
    kind: str
    status: str
    card: str | None            # the owning card (required for an experiment)
    read_by: tuple[str, ...]    # the files that read it through get()
    what: str
    values: tuple[str, ...] | None = None   # the allowed values (None: any of its kind; the reader may parse further)
    default: object = None                  # what get() returns when unset
    recipe: str | None = None               # the recipe key (benchmark/current_recipe.json) that sets it
    carrier: str = "env"                    # env: an environment variable read through get(); recipe: a recipe key
    #                                         only (a job acts on it: which script or input it runs), never in the env


@dataclass(frozen=True)
class Behaviour:
    name: str                   # the stamp's key
    version: str                # the version stamped while it runs
    card: str
    finding: str
    since: str
    flag: str | None            # the retired flag
    accepted: tuple[str, ...]   # the retired flag's values accepted as no-ops (its adopted value)
    scripts: tuple[str, ...]    # the scripts whose outputs it shapes (and whose pipeline block stamps it)
    what: str
    exact: bool = False         # numerically identical: no legacy override can turn it off
    also: tuple[tuple[str, tuple[str, ...]], ...] = ()   # more retired flags folded into it, each with its accepted
    #                                                      values (EDGE_SCALE into edges)
    per_script: tuple[tuple[str, str], ...] = ()   # (script, version): a script that runs another version than
    #                                                `version` (the view filter: v1 in the face-set builder, v0 in reads)

    def version_of(self, script: str | None) -> str:
        """The version SCRIPT runs (per_script, else `version`)."""
        return dict(self.per_script).get(script, self.version) if script else self.version

    def retired_flags(self) -> dict[str, tuple[str, ...]]:
        """{retired flag: its accepted values} (flag, then also)."""
        return {**({self.flag: self.accepted} if self.flag else {}), **dict(self.also)}


@dataclass(frozen=True)
class Removed:
    name: str
    card: str
    finding: str
    last: str                   # the last commit that had the flag and its code (run it to reproduce)
    read_by: tuple[str, ...]    # the scripts that read it (each stops on it: removed_options)
    what: str


@dataclass(frozen=True)
class Legacy:
    id: str
    card: str
    off: tuple[str, ...]        # the behaviours it turns off (stamped "off")
    reason: str
    jobs: tuple[str, ...]       # the jobs (jobs/*.sh, jobs/specs/*.py) and scripts that name it
    pin: tuple[tuple[str, str], ...] = ()   # (behaviour, an earlier version) it runs instead of the current one
    retired_at: str | None = None           # RETIRED_LEGACY: the last commit that ran it, when not RETIRED_AT (I-632)

    def touches(self) -> set[str]:
        """The behaviours it turns off or pins."""
        return set(self.off) | {b for b, _v in self.pin}


OFF = "off"
FI, TF, BM = "scripts/recog/face_infer.py", "scripts/recog/train_face.py", "scripts/recog/batch_memory.py"
PD = "scripts/jobs/plan_diff.py"   # its train_face stub reads STOP_AFTER (a stopped run is no finished model) and ENCODER
BFD, BC, VS = "scripts/data/build_face_dataset.py", "src/cuneiform/crop_set_build.py", "src/cuneiform/view_select.py"
ES = "src/cuneiform/evalsets.py"
BSL = "src/cuneiform/sign_lm_fit.py"
SR = "scripts/ext/sparse_redetect.py"


def _f(name: str, kind: str, status: str, card: str | None, read_by: Iterable[str], what: str,
       values: tuple[str, ...] | None = None, default: object = None, recipe: str | None = None, carrier: str = "env"
       ) -> Flag:
    return Flag(name, kind, status, card, tuple(read_by), what, values, default, recipe, carrier)


FLAGS: dict[str, Flag] = {f.name: f for f in (
    # ---- face_infer.py: the read -----------------------------------------------------------------------------------
    _f("NSCALE", "str", "choice", None, [FI], "how a face is scaled to line pitch (§43: detr)",
       ("oracle", "nsel", "est", "detr"), default="nsel", recipe="NSCALE"),
    _f("DETR_K", "float", "choice", None, [FI], "NSCALE=detr: n = face height / (DETR_K x median box height)",
       default=1.0, recipe="DETR_K"),
    _f("NSCALE_MULT", "float", "choice", None, [FI], "a multiplier on the chosen line count (scale sweeps)",
       default=1.0),
    _f("LM_PATH", "path", "choice", None, [FI, "src/cuneiform/line_read.py"], "the sign LM", recipe="LM_PATH"),
    _f("LM_ALPHA", "float", "choice", None, [FI], "the LM weight (unset: greedy CTC)", recipe="LM_ALPHA"),
    _f("LM_BETA", "float", "choice", None, [FI], "the line-count bonus of the beam", default=1.0, recipe="LM_BETA"),
    _f("LM_BLANK", "float", "choice", None, [FI], "the CTC blank penalty", recipe="LM_BLANK"),
    _f("NEAR_COPIES", "str", "guard", "I-309", [ES, BSL], "the LM guard's near-copy lists "
       "(version): unset is the list in force (evalsets.DEFAULT_NEAR_COPIES), which face_infer records; a job names "
       "an older one only to read an LM built before it, with its reason (no recipe key since I-506)"),
    _f("LM_SAME_OBJECT", "str", "guard", "I-252", [ES], "the LM guard's same-object check (version): unset is the "
       "check in force (evalsets.DEFAULT_SAME_OBJECT), which face_infer records; a job names an older one only to read "
       "an LM built before it, with its reason (no recipe key since I-506)"),
    _f("COLUMNS", "str", "choice", None, [FI, BFD], "face_infer: width | detector | oracle | oracle-prop | "
       "oracle-gap (columns read apart; detector is the trained column detector with COLUMN_DIR, I-349; the oracle "
       "arms know the gold column count, I-023); build_face_dataset: 1 (a column face set)",
       ("width", "detector", "oracle", "oracle-prop", "oracle-gap", "1", "0"), recipe="COLUMNS"),
    _f("READ_PERIOD", "str", "choice", "I-340", [FI], "period code for reads outside frozen sets. Chooses the edge "
       "surfaces (edge_versions.TABLE). A contradiction with the frozen period stops the read",
       EDV.PERIODS),
    _f("FACE_CLAHE", "float", "choice", None, [FI], "the CLAHE clip of the input (§77; 0 = raw grey)"),
    _f("FACE_MAX_CELLS", "int", "choice", None, [FI], "the largest scaled sample "
       "read in one pass (GPU memory; the I-537 CPU re-read bands as face_infer.py does)",
       default=2200 * 2200),
    _f("LIVE_CROP", "str", "choice", "I-269", ["src/cuneiform/facecrops.py", FI], "the live cut: v0 decoded, v1 through "
       "a q95 JPEG round trip", ("v0", "v1")),
    _f("LM_UNRECORDED", "bit", "guard", "I-229", [FI, "src/cuneiform/line_read.py"],
       "an LM without recorded source texts passes the LM guard (recorded)"),
    _f("LM_SOURCES_FROM_SNAPSHOT", "bit", "guard", "I-269", [ES], "the LM guard rebuilds the LM's sources from the "
       "CDLI snapshot"),
    _f("LINEAGE_UNKNOWN_OK", "bit", "guard", "I-208", [ES, "src/cuneiform/column_files.py"],   # it records them (I-384)
       "unknown lineage passes the lineage guard (recorded)"),
    _f("LINEAGE_APART", "path", "guard", "I-308", [ES, FI, "src/cuneiform/jobs/firstread.py", "src/cuneiform/column_files.py"], "a frozen report-apart file the lineage guard lets through"),
    _f("PORTABLE_READ", "bit", "guard", "I-586", [FI], "a portable read (cuneiform read sets it): the research guards "
       "off, honoured only in a portable home (cuneiform.portable.guards; recorded in config.json, refused by scoring)"),
    # ---- train_face.py (batch_memory.py replays its batches with the same flags) ------------------------------------
    _f("TRAIN_SEED", "int", "choice", "I-093", [TF, BM], "the seed (required)", recipe="TRAIN_SEED"),
    _f("KEEP", "str", "choice", "I-107", [TF], "which epoch face.pt is (required)", ("best", "last"), recipe="KEEP"),
    _f("LR_SCALE", "float", "choice", None, [TF], "the learning-rate scale (continuations < 1)", default=1.0),
    _f("MAX_CELLS", "int", "choice", None, [TF], "the training batch area (default 24000)"),
    _f("TRAIN_FRAC", "float", "choice", None, [TF], "a seeded subset of the training tablets (learning curves)",
       default=1.0),
    _f("EXCLUDE_PIDS", "path", "choice", None, [TF, BM, "scripts/recog/i454_replay.py", "scripts/recog/average_checkpoints.py",
                                                 "scripts/recog/merge_models.py"], "tablets never trained on (a file)"),
    _f("EXCLUDE_FACES", "path", "choice", "I-091", [TF], "faces dropped from training only (a file)"),
    _f("SAME_OBJECT_KNOWN", "path", "choice", "I-474", [TF], "same-object records a lineage trained on before the "
       "guard, allowed in that lineage only (a file naming its root model; its evaluation tablets set apart)"),
    _f("VAL_FROM", "str", "choice", "I-107", [TF, BM], "the selection set: val, or train:<frac>"),
    _f("VAL_SPLIT_FROM", "path", "choice", "I-276", [TF], "the val split of another model (batch_memory replays it "
       "through train_face.split_for); under PERIODS <period>:<model dir>[,...] (I-337)"),
    _f("KEEP_EPOCHS", "str", "choice", "I-063", [TF], "keep the last k epochs' weights (checkpoint averaging)"),
    _f("STOP_AFTER", "str", "choice", "I-207", [TF, PD], "stop after epoch k on the full run's schedule (a diagnostic)"),
    _f("PROFILE_STEPS", "str", "choice", "I-451", [TF], "measure the first N training steps into OUT_DIR/profile.json, "
       "then exit with nothing saved (a diagnostic: cuneiform.runlimits)"),
    _f("BLANK_INIT", "str", "choice", "I-243", [TF], "the blank's output-bias init", ("prior", "none"),
       recipe="BLANK_INIT"),
    _f("COLLAPSE_GUARD", "str", "guard", "I-243", [TF], "the epoch-1 collapse guard (on unless 0: train through a "
       "collapse to observe it)", ("0", "1")),
    _f("PRE_TEST2", "bit", "guard", "I-114", [TF], "train although the data holds Ur III test2 (an old model)"),
    _f("PRE_CARVE", "bit", "guard", "I-114", [TF], "train although the data holds a carved-out set (an old model)"),
    _f("PARSE_HELD", "str", "guard", "I-541", [TF], "the job's reason for training on face sets built before gold "
       "parse v6 whose place-value targets the scorer reads otherwise (cuneiform.facetarget.parse_problem); unset "
       "stops on such sets"),
    _f("PRE_SEAL", "bit", "guard", "I-460", ["src/cuneiform/sealedguard.py", "src/cuneiform/sealedsets.py"],
       "train although the data holds a sealed set's tablets, relatives or text (a lineage built before the carve "
       "continues or is reproduced: training_exclusions without the sets, its splits as before; it never reads a "
       "sealed set: cuneiform.sealedsets)"),
    _f("INTERMEDIATE_CTC", "str", "experiment", "I-454", [TF], "fresh heads with a training-only local CTC loss "
       "or its matched control", ("control", "aux")),
    _f("BATCH_SHAPE", "str", "experiment", "I-451", [TF], "padding-aware batches", ("bucket",)),
    _f("MASKING", "str", "experiment", "I-472", [TF], "noise-filled random erasing (facectc.parse_masking)"),
    _f("LINE_CUT", "str", "experiment", "I-554", [TF], "rows whose ink stops mid-row: a training line cut after a "
       "random sign at its forced-aligned position, the rest of its row blurred and its targets dropped "
       "(cuneiform.reader.linecut; the alignment by scripts/data/align_faces.py)"),
    # I-421's since 2026-12-10: I-423's own arms are written up (F-0209, F-0210: not yet adopted). Kept by I-632
    # (2026-12-13) although I-421 is parked: the running GPU job I-451 (jobs/specs/i451_bucket_accuracy.py) trains
    # both its arms as I-423's aug arm A did, under AUGMENT
    _f("AUGMENT", "str", "experiment", "I-421", [TF], "a mild geometric warp of training faces: shear, perspective, "
       "shift, elastic (facectc.parse_augment; designed in I-423, F-0209 / F-0210; I-451's arms train with it)"),
    _f("FACE_BANDS", "str", "experiment", "I-472", [TF, BM], "faces over 400 target tokens trained as line bands "
       "instead of dropped (cuneiform.facefilter; the next trunk, I-472)", ("v1",)),
    _f("TRAIN_STRICT", "str", "experiment", "I-472", [TF], "train_face's silent drops made explicit: the val SER "
       "counts a gold <unk> as an error, and CTC-unalignable faces (loss zeroed) are counted per epoch "
       "(cuneiform.trainstrict; the next trunk, I-472)", ("v1",)),
    # choices since I-404 (F-0206, 2026-12-10): I-081's encoder path was adopted (the wholesale ConvNeXt-S trunk W,
    # mp-face-30, is the model of record in every period), but the encoder and its init are a job's description of its
    # model (the older models stay cnn / r50 and their replays read them; the defaults are what those models ran
    # unset), not a switch with one right value. reg.py diff compares them through their recipe fields (encoder,
    # encoder_init); stamp_flags drops them from the "flags" of stamps recorded while they were experiments
    _f("ENCODER", "str", "choice", "I-404", [TF, BM, PD], "the encoder (cnxt: pretrained ConvNeXt, its size "
       "ENCODER_SIZE; cnxface)", ("cnn", "r50", "r50d2", "cnxt"), default="cnn"),
    _f("ENCODER_INIT", "path", "choice", "I-404", [TF], "the R50 / ConvNeXt trunk's init (none: random)"),
    # a choice since I-403 (F-0178, 2026-12-03): S won its probe and the wholesale trunk runs on it, but the size is a
    # job's description of its model (T's models stay T, and their replays read t), not a switch with one right value
    _f("ENCODER_SIZE", "str", "choice", "I-403", [TF, BM],
       "the ConvNeXt size of ENCODER=cnxt (cnxface.SIZES: t ConvNeXt-T, s ConvNeXt-S, b ConvNeXt-B)",
       ("t", "s", "b"), default="t"),
    # I-079's multi-period options: adopted with the trunk (F-0143, F-0154) as per-job choices (I-419): which data dir
    # is which period, how an epoch shares the periods and a fine-tune's replay share are a job's description of its
    # data and sampling, not a switch with one right value (unset: one period, its own 5% val split)
    _f("PERIODS", "str", "choice", "I-079", [TF, BM, "scripts/recog/i454_replay.py"], "one model over several periods: a period per data dir (unset: "
       "one period; the trunk's specs set it, train_face's per-period val split and SER follow)"),
    _f("PERIOD_BALANCE", "str", "choice", "I-079", [TF, BM], "the periods' shares of an epoch under PERIODS: e[:cap] "
       "(the trunk recipe 0.5:3; unset: every face once, in proportion to the data)"),
    _f("PERIOD_REPLAY", "str", "choice", "I-079", [TF, BM], "a fine-tune on one period with a replay share of the "
       "others under PERIODS and PERIOD_BALANCE: p:r (the NA recipe model, na-face-01: na:0.5, I-231)"),
    _f("PRODUCTION", "path", "experiment", "I-472", [TF, BM], "a production reader: the held-out model it stands for"),
    # ---- the face and crop builders -----------------------------------------------------------------------------------
    _f("EXCLUSIONS", "str", "choice", "I-212", [BFD], "which exclusions a face set holds out (production: only what a "
       "production reader must not train on)", ("training", "production"), default="training"),
    _f("GOLD_PARSE", "str", "choice", "I-260", [BFD, BSL, "scripts/data/new_pairs_fetch.py"],
       "the gold parse the targets and a sign LM's texts are read under (default atf.GOLD_PARSE; new_pairs.py build "
       "refuses one)"),
    _f("SAME_OBJECT", "str", "choice", None, [ES, BFD, "src/cuneiform/word_pairs_build.py", "src/cuneiform/lmbuild.py"],
       "builders: the opt-in same-object lists in training_exclusions (version); the policy every build runs is the "
       "frozen_relatives behaviour (no recipe key since I-506)"),
    _f("VIEW_SCORE", "str", "choice", None, [VS], "view_select's score: detr (eBL detector boxes)", ("detr",)),
    # ---- the v7 word display (release, ATF editions, read.tsv and the viewer) ----------------------------------------
    _f("NUMERAL_WORDS", "str", "experiment", "I-710", ["src/cuneiform/word_abstention.py"], "an opt-in candidate "
       "display rule: v1 withholds words that read a v7 numeral sign as a syllable (Ur III, OB, MB) and, in OB only, "
       "as a determinative; the sign is marked '?'. v2 is v1 keeping ina on ASZ, ana on DISZ, ki-min and the -kam "
       "ordinals (word_abstention.NUMERAL_RULES; unset: the current display). Local evaluation only: no output "
       "records it yet", ("v1", "v2")),
)}

BEHAVIOURS: dict[str, Behaviour] = {b.name: b for b in (
    Behaviour("view_filter", "v0", "I-330", "F-0138; F-0159", "2026-11-30", "VIEW_FILTER", ("v0",), (FI, BC, VS, BFD),
              "which views can be faces (cuneiform.viewfilter, one entry point for every path): photographic "
              "artefacts never, the tablet of a tablet-and-envelope photo, a stacked pair over a side-by-side one; "
              "v1 (I-330's four defects: the BM scale bar and small print out, the centre column of a fat cross, "
              "overlapping views one view, the face-size rule in the layout rule) runs in the face-set builder since "
              "2026-12-01 for every new face set of every period (per_script; drops.json stamps it); reads, their "
              "crop sets and view_select stay at v0 (F-0159: v1 neutral on the val reads, not adopted there at the "
              "adopt-cheap tier); saved crops must have been built with it (faces.json builder). v0 adopted 2026-11-30 "
              "(F-0138)",
              per_script=((BFD, "v1"),)),
    Behaviour("view_face_size", "v0", "I-353", "F-0157", "2026-12-01", "VIEW_FACE_SIZE", ("v0",), (VS,),
              "view_select select keeps the best-scoring inscribed view and a second one only when its area is >= "
              "viewfilter.FACE_AREA (.5) of the best one's: an inked edge, a corner split off by a shadow or a "
              "collection logo is no face (adopt-cheap, I-354); stamped in the crop set's builder "
              "(\"VIEW_FACE_SIZE=v0\"); the view-selected sets built before are not rebuilt (their next build uses it)"),
    Behaviour("envelope", "v0", "I-329", "F-0139", "2026-11-30", "ENVELOPE", ("v0",), (FI,),
              "the CDLI envelope photo (_e) read as two more surfaces of every tablet that has one "
              "(cuneiform.envelope)"),
    Behaviour("channels_last", "v1", "I-214", "§86 item 93", "2026-11-28", "CHANNELS_LAST", ("1",), (TF,),
              "the face model and its batches in channels_last memory format (~1.13x faster steps)"),
    Behaviour("pin_memory", "v1", "I-258", "§86 item 105", "2026-11-28", "PIN_MEMORY", ("1",), (TF,),
              "page-locked batches, non-blocking copies", exact=True),
    Behaviour("one_sync", "v1", "I-258", "§86 item 105", "2026-11-28", "ONE_SYNC", ("1",), (TF,),
              "one host-device synchronisation per step", exact=True),
    Behaviour("cache_release", "v1", "I-267", "§86 item 108", "2026-11-29", "CACHE_RELEASE", ("1",), (TF,),
              "the CUDA cache freed around peak batches (cuneiform.gpumem)", exact=True),
    Behaviour("lone_column1", "v0", "I-206", "§86 item 61; I-207", "2026-11-26", "LONE_COLUMN1", ("single",), (BFD,),
              "a face naming only `@column 1` is single-column: the tablet goes to the single-column face builder "
              "(before I-207 the column builder took it and dropped it, SINGLE_ON_MULTI); drops.json \"lone_column1\": "
              "\"single\""),
    Behaviour("long_bands", "v1", "I-096", "§86 item 19", "2026-11-28", "LONG_BANDS", ("1",), (BFD,),
              "a face with more lines than MAX_LINES is cut into bands, not dropped"),
    Behaviour("sparse_redetect", "v0", "I-118", "§86 items 24, 45", "2026-11-25", "SPARSE_REDETECT", ("1",), (FI,),
              "the detector boxes that scale a read (NSCALE=detr, DETR_DIR) hold the sparse faces re-detected at 2x: "
              "a face with < 3 boxes at 1333x800 is re-run at 2666x1600 and takes those boxes when they reach 3 "
              "(scripts/ext/sparse_redetect.py run, DETR_DIR <plain>_up2 with its redetect.json); face_infer stops on "
              "a DETR_DIR without the record. The envelope's boxes stay plain (no rule measured "
              "for them). SPARSE_REDETECT was a recipe key (RECIPE_SPARSE_REDETECT in `recipe.py env`)",
              also=(("RECIPE_SPARSE_REDETECT", ("1",)),)),
    Behaviour("detr_backend", "v0", "I-334", "F-0141", "2026-12-12", "RECIPE_DETR_BACKEND", ("transformers",), (SR,),
              "every detector pass that makes boxes runs the transformers port of the eBL detector in this Python "
              "(scripts/ext/ebl_detr_hf.py, cuneiform.detr_hf; detr_inputs.DETECTOR): the WSL route (mmdet-wsl) was "
              "removed with I-493. Each box file records its backend (that is its stamp); folders the WSL route made "
              "still read. DETR_BACKEND was a recipe key (RECIPE_DETR_BACKEND in `recipe.py env`)"),
    Behaviour("frozen_relatives", "v5", "I-474", "record 2026-12-13_guard-consolidation", "2026-12-13",
              "FROZEN_RELATIVES", ("v5",), (BFD, BSL),
              "one leak guard for every training input (cuneiform.leakguard; the owner's call of 2026-12-13, F-0187's "
              "relatives policy): out of every face set, LM, pseudo-label pool and pair set the same object as an "
              "evaluation or held-out tablet (other ids, museum twins, hedged joins: compositions.same_object), the "
              "tablet's own text and a near-verbatim duplicate of it (copygrams.near_verbatim: sign 3-gram Jaccard "
              ">= .8, or .8 of a gold of >= 20 3-grams held), by every id of them; benchmark/guards/"
              "frozen_relatives_v5.json. Other manuscripts of a composition, composites and shared formulae stay in "
              "training, flagged: the scorers report every set on all its tablets and on its clean subset "
              "(cuneiform.cleansubset). train_face stops on a data row that is one (judged by the version its set was "
              "built under), or that a set built under the guard holds unmeasured, and no override lets one through. "
              "v4 (2026-12-05: a derived composite and a near-identical whole text out as well, the held-out sets' "
              "composition relatives out) stays readable for what was built under it. mc-ob-test1 is read only by a "
              "lineage and an LM built with a version of it"),
    Behaviour("edges", "v3", "I-699", "F-0648", "2026-12-17", "EDGES", ("left", "left,bottom,top"), (FI, BC),
              "the tablet's edges read as surfaces of their own, per period (cuneiform.edges.TABLE v3: OA left, bottom, "
              "top, F-0648; Ur III left, "
              "F-0112; OB left, bottom, top, F-0145 (v0, 2026-11-30); MB left, bottom, top, F-0161 (v1, I-361); NB left, "
              "bottom, top, F-0163 (v2, I-366; v1 measured none); NA measured, none read, F-0163; v0 had MB, NB and NA "
              "unmeasured; v2 also: a strip that is a face view is no edge, imaging.face_view, applied where strips are "
              "cut and to saved strips at read time): strips around the view "
              "filter's obverse, cut live at read time or read from the edge set build_crops writes with every face "
              "set (EDGES_DIR for saved crops), scaled by the obverse's detector boxes; EDGES is accepted at a "
              "period's surfaces (face_infer checks the period), EDGE_SCALE at detr_face",
              also=(("EDGE_SCALE", ("detr_face",)),)),
    Behaviour("decode_witness", "v1", "I-604", "I-604 card note 2026-12-13 (740 Ur III val regions)", "2026-12-13",
              "DECODE_WITNESS", ("1",), (FI,),
              "each decoded sign's confidence and frame come from one legal CTC path of its prefix "
              "(cuneiform.reader.ctc_witness, in decode.beam_lines and the line reader's decode.beam) instead of "
              "snapshots frozen when the prefix was made, which could report frames no path allows; signs and beam "
              "scores are unchanged (740 Ur III val regions: text and n-best scores identical, 2.1% of sign "
              "confidences changed). A read stamped without it has the old confidences and frames: its calibration, "
              "line inclusion at the threshold and sign positions describe those (release.build stops on drafts and a "
              "calibration read of different decoders). recog_infer.py records no pipeline block: its config's code "
              "state dates it"),
)}

LEGACY: dict[str, Legacy] = {x.id: x for x in (
    Legacy("i289-chain-as-trained", "I-289", ("channels_last", "view_filter", "envelope", "edges", "sparse_redetect"),
           "the clean Ur III chain 10e-12e repeats 10d-12d exactly as trained (NCHW, before channels_last), and its "
           "val check is paired with ur3-face-12d's read of record on unfiltered crops and plain detector boxes "
           "(ur3_val_read, iclr34) with no envelope read and no edges",
           ("jobs/2026-11-29_i289-iclr34-clean.sh",)),
    Legacy("i349-mcob-plain-boxes", "I-349", ("sparse_redetect",),
           "F-0150's column ceiling re-measured with mp-face-01o: the mc-ob-val1 arms read the plain boxes mc_ob_val "
           "F-0150 read (every arm the same boxes; its 2x re-detection needs the WSL detector, ~9 GB, not beside a "
           "trainer: a deviation stated on the card); the ob-genres-valv3 arms read the re-detected boxes",
           ("scripts/studies/i349_ceiling_mp.py",)),
)}

# Legacy overrides whose card closed (I-419, 2026-12-02), or that no open card's test needs any more (I-632, 2026-12-13:
# retired_at, the last commit with them): no job may name them any more (legacy() stops, naming the last commit that
# ran them, RETIRED_AT unless retired_at), and no open card needs them. They stay declared only so that the outputs
# made under them keep their meaning: a run, model or face set whose "pipeline" stamp names one is read as that
# exception by recipe.compare_behaviour, never as a deviation.
RETIRED_AT = "eb963cae76"
RETIRED_LEGACY: dict[str, Legacy] = {x.id: x for x in (
    Legacy("i127-paired-unfiltered", "I-127", ("view_filter", "envelope", "edges", "sparse_redetect"),
           "the fourth-stage arm is paired with ur3-face-12d's read of record on the same unfiltered ur3-val-read "
           "crops and plain detector boxes with no envelope read and no edges", ("jobs/2026-11-28_i127-ur3-fourth-stage.sh",)),
    Legacy("i072-paired-unfiltered", "I-072", ("view_filter", "envelope", "edges", "sparse_redetect"),
           "the column-sample arms are paired with I-127's ur3-face-13d reads on the same unfiltered saved crops "
           "and plain detector boxes (ur3-val-read, mc-ur3-val-dev) with no envelope read and no edges; the column "
           "set faces_ur3_cols_d is cut with faces_ur3_d's bare layout rule (built before the face builder's view "
           "filter), so the arm adds column samples and nothing else",
           ("jobs/2026-11-28_i072-ur3-column-samples.sh",)),
    Legacy("i340-record-splice", "I-340", ("view_filter", "envelope", "sparse_redetect"),
           "the OB edge strips are read on the CPU beside the reads of record of ob-val and ob-genres-val (ob-face-05 "
           "+ LM v2, read before the view filter and the envelope read, on the plain detector boxes ob_val_v2 and "
           "ob_genres_val): the faces are re-read as the record read them "
           "for the CPU/GPU parity check, and only the edge lines are spliced into a copy of the record",
           ("jobs/2026-11-30_i340-ob-edges.sh",)),
    Legacy("i023-record-crops", "I-023", ("view_filter", "envelope", "edges", "sparse_redetect"),
           "the false-split arm splices CPU re-reads (no split and the width split) into the reads of record of "
           "ob-val (unfiltered saved crops ob_val_v2) and ob-genres-valv3 (unfiltered live crops), neither of which "
           "read an envelope or an edge, both on plain detector boxes (ob_val_v2, ob_genres_val)",
           ("scripts/studies/i023_column_ceiling.py",)),
    Legacy("i330-repro-unfiltered", "I-330", ("view_filter",),
           "the reproduction check before the view-filtered rebuild of the NA / NB training face sets: one original "
           "set (cut before the face builder applied the view filter) is rebuilt with the bare layout rule and must "
           "match it row for row and byte for byte, so the filtered rebuild differs from the original by the filter "
           "alone", ("scripts/data/view_filter_rebuild.py",)),
    Legacy("i330-view-filter-v0", "I-330", (),
           "the first view-filtered rebuild of the NA / NB training face sets (the vf sets, cut under v0 before v1 "
           "ran in the face-set builder) remade or checked as it was built: the builder runs the view filter v0",
           ("scripts/data/view_filter_rebuild.py",), pin=(("view_filter", "v0"),)),
    Legacy("i330-view-filter-v1-read", "I-330", (),
           "the arm of the read-side measurement of the view filter v1 (F-0159): the val tablets v1 changes re-read "
           "on the CPU with each read of record's model and decode, the crops cut and read under v1 (the control "
           "reads under the reads' v0)", ("4fd99a9e0e:scripts/studies/view_filter_v1_eval.py",), pin=(("view_filter", "v1"),)),
    Legacy("i041-chroma-as-grey", "I-041", ("view_filter",),
           "the chroma copies of OB's training sets (faces_ob1sbv, faces_ebl5, faces_ob_cdlip2) must be the grey sets "
           "plus colour, row for row (chroma_sets.py check): the grey sets were cut before the face builder applied the "
           "view filter, so the copies are cut the same way; retired with INPUT (I-632: no chroma set was built)",
           ("3246b3182c:scripts/data/chroma_sets.py",), retired_at="3246b3182c"),
)}

# Experiment flags deleted with their code after the verdict (I-632). REMOVED_LAST: the last commit with all of them.
REMOVED_LAST = "3246b3182c"
REMOVED: dict[str, Removed] = {r.name: r for r in (
    Removed("FACE_CUT", "I-592", "F-0280: not adopted", REMOVED_LAST, (BC,),
            "the face cut's I-592 fixes v1 in a crop set (cuneiform.facecut: views the close joined across a "
            "background gap split, a ruler along a view's edge trimmed)"),
    Removed("WILDCARD_CTC", "I-421", "F-0222: parked, self-training did not beat its control", REMOVED_LAST, (TF,),
            "the wildcard + star CTC on pseudo-labelled rows with a \"wild\" list (cuneiform.wildctc; designed in "
            "I-355, F-0158); train_face now stops on such rows"),
    Removed("MOMENTUM_PL", "I-421", "F-0222: parked, self-training did not beat its control", REMOVED_LAST, (TF,),
            "online momentum pseudo-labelling: an EMA teacher of the model relabelled the pseudo-labelled faces every "
            "step (cuneiform.momentumpl; its EMA teacher is the machinery I-455 planned to reuse)"),
    Removed("INPUT", "I-041", "I-041(c): the chroma arm was never run; (b) is to be re-based on the encoder trunk",
            REMOVED_LAST, (TF, BFD),
            "the chroma model input: the grey sample plus Lab a*, b* (face_arrays.INPUTS, face_ctc.chroma_stem, "
            "chroma face sets from build_face_dataset); grey (or empty) is accepted"),
)}

INPUTS: dict[str, str] = {}   # filled below: name -> why it is not a flag


def _inputs(why: str, *names: str) -> None:
    for n in names:
        if n in INPUTS:
            raise ValueError(f"{n} declared twice as an input")
        INPUTS[n] = why


_inputs("the data root (cuneiform.paths.data_root, I-326)", "CUNEIFORM_DATA")
_inputs("the reason to run without the cold drive (cuneiform.paths.data_root.cold_guard, I-572)", "COLD_ABSENT_OK")
_inputs("the timing record (cuneiform.processes.timings, I-526) sees whether it runs under pytest and in which "
        "worker, so tests never write the real record; it records time only, changes no number",
        "PYTEST_CURRENT_TEST", "PYTEST_XDIST_WORKER", "CUNEIFORM_TEST_TIMINGS")
_inputs("the job worktree a GPU job runs in, set by jobrun.job_env: writers refuse a path in it outside data/ runs/ "
        "logs/ (cuneiform.paths.job_output, I-488; where a file may go, not what is computed)", "CUNEIFORM_JOB_RUN")
_inputs("the repository whose commits the queue check looks up when the build runs on a copy outside git, set by "
        ".githooks/regenerate (workqueue.job_at, I-590; which git answers, not what)", "CUNEIFORM_QUEUE_GIT_DIR")
_inputs("which GPU a process sees (tests and CPU reads hide it)", "CUDA_VISIBLE_DEVICES")
_inputs("the CPU threads of the ONNX reader (onnxruntime: cuneiform.reader.face_onnx.onnx_threads; the portable read "
        "sets it from --threads, I-546): how fast it reads, not what (I-546 gate 3: the same output)", "OMP_NUM_THREADS")
_inputs("PyTorch's cuDNN plan-cache size, which only encoder_shape_probe.py sets (a cache changes no number; I-081 profile)",
        "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT")
_inputs("an input path or a file of ids the script reads (named by the job; recorded in its config)",
        "DETR_DIR", "FACES_DIR", "EDGES_DIR", "ENVELOPE_DIR", "ENVELOPE_DETR_DIR", "LINE_MODEL",
        "TEXTS_FILE", "IDS_FILE", "SWAP_FILE", "DROP_FILE", "PHOTOS", "LIST", "BASE_FACES", "BASE_DETR",
        "LAYOUT_IDS", "TRAIN_DIR", "MANIFEST", "PHOTO_DIR", "READINGS", "RUNS_DIR", "COMPARE", "BN_DATA", "PIDS",
        "SIGNS", "OVERLAY_IDS", "AGREE_RUN", "NLINES_FROM", "COLUMN_DIR", "OBJECT_TYPES",
        "GATE_VERDICT", "VAL_PIDS_FROM", "READER_ONNX")
_inputs("the SHA-1 of the reader's face.pt when an ONNX-only portable release ships its model folder without it (the "
        "portable read passes it from the manifest, I-586): READER_ONNX must be an export of those weights", "READER_SHA1")
_inputs("the portable ONNX reader identity for unread rows (SHA-1 of face.pt plus vocab.json)", "READER_WITH_VOCAB_SHA1")
_inputs("an output path the script writes (a dump, a journal, a cache)", "NBEST_DUMP", "SWAPS_OUT", "I119_CACHE",
        "LOGP_CACHE", "OMISSION_CACHE", "JSON")
_inputs("the device a LOGP_CACHE's posteriors were computed on, for a read that decodes them on another device "
        "(evaluation only, I-453: read-only, the same stored numbers decoded)", "LOGP_CACHE_DEVICE")
_inputs("the registry's cache: where it lives and how many code versions it keeps side by side (I-333; a cache changes no number)", "CUNEIFORM_REGISTRY_CACHE", "CUNEIFORM_REGISTRY_VERSIONS")
_inputs("the portable reader's home, release source and photo sources (I-335; where files come from, not what is "
        "computed)", "CUNEIFORM_HOME", "CUNEIFORM_RELEASE_URL", "CUNEIFORM_RELEASE_TOKEN", "CUNEIFORM_CDLI_URL",
        "CUNEIFORM_EBL_API")
_inputs("operational: continue a stopped run, or say what would be done without doing it", "RESUME", "DRY",
        "DRY_RUN", "STAGE", "INPUTS_ONLY")
_inputs("speed only: worker, thread and process counts change no number", "TRAIN_WORKERS", "WORKERS",
        "REGISTRY_WORKERS", "AUDIT_THREADS", "TORCH_THREADS", "MISMATCH_WORKERS", "RR_THREADS", "THREADS", "EQ_THREADS", "MIN_FREE_GB")
_inputs("the strict checks' declared raise of their baseline, with its reason (scripts/dev/strict_checks.py, I-371)",
        "STRICT_RESET")
_inputs("a crop builder's JPEG quality (recorded in faces.json; the read checks its crop route)", "QUALITY")
_inputs("the checkout a spawned worker was started from, set by cuneiform.processes.pool only while it starts one; the orphan "
        "sweep reads it (I-433; changes no number)", "PARALLEL_WORKER_CHECKOUT")
_inputs("a metric's or a comparison's own parameter, printed with its result (paired_ci, by_kind, seed_gate)",
        "EQUIV", "SIGMA_SEED", "EXCLUDE", "SWAP_CHECK", "STRATA", "BY", "ALLOW_SUBSET", "ALLOW_DETR_DIFF",
        "ALLOW_GOLD_PARSE_DIFF")
_inputs("a study's or a one-off tool's own parameter (scripts/studies, scripts/wsl, checkpoint tools), recorded in "
        "its output", "MODE", "WHICH", "SEED", "REPEATS", "POOL", "N_OVERLAYS", "OVERLAYS", "AGREE_MIN", "TAGGER",
        "PRIORITY", "BUCKET", "COMPILE", "DYNAMIC", "BENCH_CHANNELS_LAST", "EQ_DEVICE", "AVG_PRIOR", "BN_RECOMPUTE",
        "BN_BATCHES", "INK_MIN", "NSEL", "SWAP_DROP", "ORIENT")
_inputs("the CDLI catalogue snapshot a data build reads (cuneiform.corpus; recorded in its output)", "CDLI_SNAPSHOT")
_inputs("fetch a missing gold file from CDLI, recorded (runs.fetch_gold, I-269)", "GOLD_FETCH")
_inputs("a job's own parameter (the job library: catchup ROWS; plan_diff's stubs)", "ROWS", "PLAN_ENV", "PLAN_LOG",
        "PLAN_MODELS", "PLAN_PY", "PLAN_ROOT", "PLAN_STUB")
_inputs("what `recipe.py env` assigns for a step the script runs itself (detr_inputs.redetect_device)",
        "RECIPE_REDETECT_DEVICE")
_inputs("the legacy override list (this module)", LEGACY_ENV)
_inputs("the GPU queue's scheduler (cuneiform.runner.pueue_client, scripts/docs/runner.py, I-377): where Windows keeps per-user "
        "programs and settings, pueue's own config variable, and the group pueue runs a task in (a task checks it "
        "runs under pueue); none changes a number", "LOCALAPPDATA", "APPDATA", "PUEUE_CONFIG_PATH", "PUEUE_GROUP", "XDG_CONFIG_HOME", "HOME")


# ---- the accessor ----------------------------------------------------------------------------------------------------
def _notebooks(root: str | None) -> list[Path]:
    """Where a card is looked up: ROOT (or this module's checkout), then the checkout of the running script (a test or
    a tool that runs a copy of src/ from another folder runs a checkout's script), then the working directory."""
    out = [Path(root)] if root else [ROOT]
    import sys
    if sys.argv and sys.argv[0].endswith(".py"):
        out.append(Path(sys.argv[0]).resolve().parents[2])
    out.append(Path.cwd())
    return out


@cache
def card_status(card: str, root: str | None = None) -> str:
    """A card's status from notebook/ideas/<card>.md (front matter). A card found nowhere stops (FlagError)."""
    for r in _notebooks(root):
        f = AR.card_path(card, r)
        if f.is_file():
            m = re.search(r"^status:\s*(\S+)", f.read_text(encoding="utf-8"), re.M)
            if not m:
                raise FlagError(f"{f}: no status in its front matter")
            return m.group(1).strip('"')
    raise FlagError(f"{card}: no card notebook/ideas/{card}.md under {', '.join(str(r) for r in _notebooks(root))} "
                    "(cuneiform.settings.feature_flags checks an experiment flag's card)")


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


# ---- the typed accessor: pydantic-settings classes generated from FLAGS (the one declarative source) -----------------
def _py_type(f: Flag) -> Any:
    """The pydantic type of flag F: its kind, its declared values a Literal (a bit is "0" | "1"), or None (unset)."""
    from typing import Literal
    if f.kind == "bit":
        t = Literal["0", "1"]
    elif f.values is not None:        # built at run time from the registry, so subscripted as a call (not a type form)
        values: Any = Literal.__getitem__(f.values)
        t = values
    else:
        t = {"str": str, "path": str, "int": int, "float": float, "bool": bool}[f.kind]
    return t | None


def _settings_base() -> type[BaseSettings]:
    from pydantic_settings import BaseSettings, SettingsConfigDict

    class FlagSettings(BaseSettings):
        """The env flags of one script, generated from cuneiform.settings.feature_flags.FLAGS (settings_class)."""
        model_config = SettingsConfigDict(case_sensitive=True, env_prefix="", env_ignore_empty=True, extra="ignore",
                                          frozen=True)
    return FlagSettings


@cache
def settings_class(script: str | None = None) -> Any:     # a model generated at run time (create_model)
    """A pydantic-settings class generated from FLAGS: one field per env flag read by SCRIPT (every env flag when
    None), named and read as its environment variable, typed by its kind, its declared values a Literal, its default
    and its description from the registry. FLAGS stays the single source; the class validates a whole environment
    at a script's start (start(): a bad value stops before any work, rule 4) and gives --help / the recorded config
    (model_json_schema(), model_dump())."""
    from pydantic import Field, create_model
    fields: dict[str, Any] = {f.name: (_py_type(f), Field(default=None, description=f.what))
              for f in FLAGS.values() if f.carrier == "env" and (script is None or script in f.read_by)}
    name = "Flags_" + re.sub(r"\W", "_", Path(script).stem if script else "all")
    return create_model(name, __base__=_settings_base(), **fields)


@cache
def _adapter(name: str) -> TypeAdapter:
    from pydantic import TypeAdapter
    return TypeAdapter(_py_type(FLAGS[name]))


def _validated(f: Flag, raw: str) -> Any:
    """RAW validated by the pydantic type the registry declares for F, then typed (a bit as a bool)."""
    from pydantic import ValidationError
    try:
        v = _adapter(f.name).validate_python(raw)
    except ValidationError as e:
        want = f"one of {', '.join(f.values)}" if f.values else ("0 or 1" if f.kind == "bit" else f"a {f.kind}")
        raise FlagError(f"{f.name}={raw!r}: expected {want} (cuneiform.settings.feature_flags; "
                        f"{e.errors()[0].get('msg', 'invalid')})") from None
    return v == "1" if f.kind == "bit" else v


def check_script_flags(script: str, env: Mapping[str, str] | None = None) -> None:
    """Every env flag SCRIPT reads, validated at once by its generated settings class (FlagError on a bad value)."""
    from pydantic import ValidationError
    cls = settings_class(script)
    e = _env(env)
    data = {k: e[k] for k in cls.model_fields if e.get(k) not in (None, "")}
    try:
        cls.model_validate(data) if env is not None else cls()
    except ValidationError as err:
        bad = "; ".join(f"{'.'.join(map(str, x['loc']))}={x.get('input')!r}: {x['msg']}" for x in err.errors())
        raise FlagError(f"bad flag value(s): {bad} (cuneiform.settings.feature_flags)") from None


def get(name: str, env: Mapping[str, str] | None = None) -> Any:
    """The flag NAME from ENV (default os.environ), typed (Flag.kind, validated by the pydantic type the registry
    declares: the same as settings_class's field); its default when unset or empty. An undeclared name, a value
    outside Flag.values or not of its kind, or an experiment whose card is closed stops (FlagError)."""
    f = FLAGS.get(name)
    if f is None:
        raise FlagError(f"{name}: not a declared feature flag (cuneiform.settings.feature_flags.FLAGS)"
                        + (f"; it is an input ({INPUTS[name]}): read it directly" if name in INPUTS else "")
                        + (f"; removed with its code ({r.card}, {r.finding}): run commit {r.last} to reproduce it"
                           if (r := REMOVED.get(name)) else "")
                        + (f"; retired by I-338: {r.name} always runs" if (r := retired(name)) else ""))
    if f.carrier != "env":
        raise FlagError(f"{name}: a recipe key, not an environment variable (recipe.py; a job acts on it)")
    raw = _env(env).get(name)
    if raw is None or raw == "":
        return f.default
    if f.status == "experiment":
        st = card_status(f.card)
        if st in CLOSED:
            raise FlagError(f"{name}: its card {f.card} is {st}: an experiment flag lives only while its card is open "
                            "(adopt it as behaviour or remove it: IDEAS I-338)")
    return _validated(f, raw)


def retired(name: str) -> Behaviour | None:
    return next((b for b in BEHAVIOURS.values() if name in b.retired_flags()), None)


def accepted(name: str) -> tuple[str, ...]:
    """The values retired flag NAME is accepted at (its adopted values); () for a name that is not retired."""
    b = retired(name)
    return b.retired_flags()[name] if b else ()


def replayed(name: str, env: Mapping[str, str] | None = None) -> str | None:
    """The value retired flag NAME is set to in ENV (an old config replayed at an accepted value; check_retired has
    stopped on any other), or None. For a behaviour whose adopted value depends on the read (EDGES: the period's
    surfaces), the script checks it against what runs."""
    if retired(name) is None:
        raise FlagError(f"{name}: not a retired flag")
    v = _env(env).get(name)
    return None if v in (None, "") else v


def legacy(env: Mapping[str, str] | None = None) -> list[Legacy]:
    """The legacy overrides PIPELINE_LEGACY names; an undeclared id or a closed card stops (FlagError)."""
    raw = _env(env).get(LEGACY_ENV) or ""
    out = []
    for i in [x.strip() for x in raw.split(",") if x.strip()]:
        x = LEGACY.get(i)
        if x is None and i in RETIRED_LEGACY:
            r = RETIRED_LEGACY[i]
            raise FlagError(f"{LEGACY_ENV}={i}: retired ({r.card}; I-419, I-632); it describes outputs made before, no "
                            f"new run names it: run commit {r.retired_at or RETIRED_AT} to reproduce them")
        if x is None:
            raise FlagError(f"{LEGACY_ENV}={i!r}: not a declared legacy override (cuneiform.settings.feature_flags.LEGACY: "
                            f"{', '.join(LEGACY)})")
        st = card_status(x.card)
        if st in CLOSED:
            raise FlagError(f"{LEGACY_ENV}={i}: its card {x.card} is {st}: the override is no longer allowed")
        out.append(x)
    return out



def recorded_legacy(i: str) -> Legacy | None:
    """The declared override a recorded "pipeline" stamp names: a live one (LEGACY) or a retired one (RETIRED_LEGACY,
    which only describes outputs made under it); None for an id never declared."""
    return LEGACY.get(i) or RETIRED_LEGACY.get(i)


def behaviour(name: str, env: Mapping[str, str] | None = None, script: str | None = None) -> str:
    """The version of behaviour NAME this process runs: BEHAVIOURS[name]'s version (SCRIPT's, Behaviour.per_script),
    "off" under a legacy override that turns it off, or the version a legacy override pins (two overrides that disagree
    stop)."""
    b = BEHAVIOURS[name]
    got = {OFF for x in legacy(env) if name in x.off} | {v for x in legacy(env) for n, v in x.pin if n == name}
    if len(got) > 1:
        raise FlagError(f"{name}: the legacy overrides in {LEGACY_ENV} disagree ({', '.join(sorted(got))})")
    return got.pop() if got else b.version_of(script)


def on(name: str, env: Mapping[str, str] | None = None) -> bool:
    return behaviour(name, env) != OFF


def check_retired(env: Mapping[str, str] | None = None) -> None:
    """Stop (FlagError) when a retired flag is set to anything but its adopted value."""
    e = _env(env)
    bad = [f"{k}={e[k]!r}" for b in BEHAVIOURS.values() for k, ok in b.retired_flags().items()
           if e.get(k) not in (None, "", *ok)]
    if bad:
        raise FlagError(f"{', '.join(bad)}: retired (IDEAS I-338): the adopted behaviour always runs; to reproduce "
                        f"the old one for a paired comparison name a declared legacy override, {LEGACY_ENV}=<id> "
                        f"(cuneiform.settings.feature_flags.LEGACY), or run the commit before the adoption")


def stamp_flags(p: dict) -> dict:
    """The experiment flags a recorded "pipeline" stamp P lists, less those that have since become choices or guards
    (v2, I-419: I-079's PERIODS, PERIOD_BALANCE and PERIOD_REPLAY; since I-404: ENCODER, ENCODER_INIT): a choice is compared through its recipe field
    (env_other), like every choice, so a model stamped under v1 and one stamped under v2 with the same setting do not
    differ by the stamp's version alone (registry.diff). A flag no longer declared (a removed experiment) stays."""
    return {k: v for k, v in (p.get("flags") or {}).items() if not (k in FLAGS and FLAGS[k].status != "experiment")}


def pipeline(script: str, env: Mapping[str, str] | None = None) -> dict:
    """The "pipeline" block a run's config.json or a model's meta.json carries: the behaviour versions of SCRIPT, the
    experiment flags set for it, the legacy overrides in force and the registry's version."""
    e = _env(env)
    lg = legacy(e)
    beh = {b.name: behaviour(b.name, e, script) for b in BEHAVIOURS.values() if script in b.scripts}
    flags = {f.name: e[f.name] for f in FLAGS.values()
             if f.status == "experiment" and script in f.read_by and e.get(f.name) not in (None, "")}
    for b in beh:
        if beh[b] == OFF and BEHAVIOURS[b].exact:
            raise FlagError(f"{b}: numerically identical; no legacy override turns it off")
    return {"behaviour": beh, "flags": flags, "legacy": [x.id for x in lg if x.touches() & set(beh)],
            "registry": VERSION}


def start(script: str, env: Mapping[str, str] | None = None) -> dict:
    """A script's first call: retired flags, legacy overrides and every flag SCRIPT reads checked (its generated
    pydantic-settings class, settings_class); returns pipeline(SCRIPT). Stops the process (SystemExit) on a
    FlagError."""
    try:
        check_retired(env)
        check_script_flags(script, env)
        return pipeline(script, env)
    except FlagError as e:
        raise ConfigError(subject=Path(script).name, reason=str(e)) from None


def table_rows() -> list[dict]:
    """One row per flag, behaviour and legacy override, for the generated table and `reg.py featureflags`."""
    rows = []
    for f in sorted(FLAGS.values(), key=lambda f: (STATUSES.index(f.status), f.name)):
        rows.append({"name": f.name, "kind": f"flag: {f.status}", "values": ", ".join(f.values) if f.values else f.kind,
                     "card": f.card or "", "read_by": ", ".join(Path(r).name for r in f.read_by),
                     "stamps": "pipeline.flags" if f.status == "experiment" else "config env / meta recipe",
                     "what": f.what + (f" (recipe {f.recipe})" if f.recipe else "")})
    for b in BEHAVIOURS.values():
        rows.append({"name": ", ".join(b.retired_flags()) or b.name, "kind": "retired: always on",
                     "values": f"{b.name} {b.version}",
                     "card": b.card, "read_by": ", ".join(Path(s).name for s in b.scripts),
                     "stamps": f"pipeline.behaviour.{b.name}", "what": f"{b.what} ({b.finding}, since {b.since}"
                     + ("; numerically identical" if b.exact else "") + ")"})
    rows.extend({"name": r.name, "kind": f"removed experiment ({r.last})", "values": "", "card": r.card,
                 "read_by": ", ".join(Path(s).name for s in r.read_by), "stamps": "",
                 "what": f"{r.what} ({r.finding}; set, it stops)"} for r in REMOVED.values())
    for x in (*LEGACY.values(), *RETIRED_LEGACY.values()):
        rows.append({"name": x.id, "kind": "legacy override" if x.id in LEGACY
                     else f"retired legacy ({x.retired_at or RETIRED_AT})",
                     "values": ", ".join([f"{o} off" for o in x.off] + [f"{b} {v}" for b, v in x.pin]),
                     "card": x.card, "read_by": ", ".join(Path(j).name for j in x.jobs),
                     "stamps": "pipeline.legacy", "what": x.reason})
    return rows
