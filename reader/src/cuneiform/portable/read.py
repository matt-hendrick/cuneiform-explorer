"""`cuneiform read`: photos to a run the viewer opens, with an installed release (IDEAS I-335).

The steps are the research pipeline's own scripts, run with the home as the working directory and its data/ as the
data root, so a portable read is the research read of record with the release's settings, not a second
implementation. The adopted behaviours run as in every read (cuneiform.settings.feature_flags.BEHAVIOURS: the view filter, the
edge read, the envelope read); no legacy override is set. The research guards do not run (owner 2026-12-12, IDEAS
I-586): every step gets PORTABLE_READ=1, the one switch (cuneiform.portable.guards: nothing a portable read writes is
scored; honoured only in a portable home), so any tablet reads, a frozen val or test tablet too.

  1. photos   cuneiform.portable.photos: local files, CDLI P-numbers, eBL museum numbers into data/img/<id>.jpg; the
              source run runs/_<run>/tablets/<id>/, and runs/_<run>/object_types.json, the CDLI object type of each
              P-number as the CDLI API gives it (artifact_type, the field of the 2026 catalogue's object_type), which
              the view filter reads through OBJECT_TYPES (cuneiform.objecttypes.provided_types) instead of the catalogue
              snapshot a collaborator does not have
  2. crops    python -m cuneiform.crop_set_build _<run> <run> (PHOTOS=data/img QUALITY=95 OBJECT_TYPES=...): the view
              filter's faces as saved q95 crops, data/ext/detr_in/<run>/ (and its edge set beside it), the detector's
              input
  3. detector scripts/ext/ebl_detr_hf.py (eBL's Deformable DETR in transformers, score >= .3) on the crops ->
              data/ext/detr_out/<run>/; faces with < 3 boxes are detected again at 2x (the behaviour sparse_redetect,
              always on since I-338: scripts/ext/sparse_redetect.py prepare / merge around ebl_detr_hf.py
              --test-scale 2666 1600) on the read's own device, as the 1x pass (F-0229 hazard A; portable.json
              redetect_device), and the read uses <run>_up2 (a release that does not name its version stops:
              check_release)
  4. envelope the tablets that may have a CDLI envelope photo (cuneiform.envelope.candidates: the tracked list of
              CDLI's 2026 envelope asset records, benchmark/records/cdli_envelope_assets_2026.json, or a HEAD that
              answered with a photo): scripts/data/envelope_photos.py head / fetch / crops for this run (HEAD and GET
              of /dl/photo/<P>_e.jpg into data/ext/cdli_envelope/), the detector over the envelope crops; skipped when
              no tablet is a candidate (the reader then needs no envelope input)
  5. reader   python -m cuneiform.face_read MODEL _<run> <run>, the faces cut live from the photo (LIVE_CROP=v1: the
              same pixels as the q95 crops the detector saw; face_infer checks every face's size against its box
              file), the edge strips cut live beside them (the period's edges, READ_PERIOD=<period>), the envelope
              crops, NSCALE=detr with DETR_DIR, the release's LM and decode settings -> runs/<run>/preds.parquet and
              config.json; each prediction records where each face was cut ("crops"), so the viewer shows it from
              the source photo
  6. words    python -m cuneiform.word_layer <run> --model <the release's word model> --sidecar-only --mark-trained:
              each line's sign names to readings, determinatives and words (IDEAS I-293) -> runs/<run>/words.json,
              which the viewer shows beside the signs; skipped with --no-words (signs only). Nothing in a portable
              read is scored, so a tablet whose text trained the word model gets its words too (words.json lists it)
  6b. edition python -m cuneiform.edition_write <run> --doubt <the release's rule> (or --no-doubt <why>, when the release
              has no rule for its model) --out runs/<run>/atf: one C-ATF draft edition per tablet (readings and words,
              '?' on the signs at or below the rule's confidence, the edition's surfaces and line numbers, a
              provenance header; cuneiform.edition, IDEAS I-239), signs.tsv (each sign's confidence, P(right) and
              '?') and atf.json; with the words, never without them (--no-words: no edition)
  7. record   runs/<run>/portable.json: the inputs (id, kind, URL, SHA-256, object type, cache hit or fetched), the
              release (version, manifest SHA-256), the device, the envelope candidates, the words, the small faces
              and the release's deviations; runs/<run>/read.tsv, one row per line with its signs, words and
              confidences (cuneiform.runlines, IDEAS I-383); runs/<run>/read.log, what the read printed

Small faces (IDEAS I-383): a face cut smaller than SMALL_FACE_PX on its longer side is named in a warning, printed and
in read.log and portable.json ("small_faces"). On the validation reads of record, 5 of the 8 tablets with faces under
200 px read at F1 0 (the portable-release assessment, 2026-12-01); the guide says that photos with less than about
300 px per face read worse.

Engine (IDEAS I-546): the release's (its manifest's "engine": onnx for a release built with the networks' ONNX files,
torch otherwise; a manifest from before I-546 names none and was read on PyTorch), or --engine. A release with the ONNX
files ships the PyTorch weights in its optional PyTorch pack (IDEAS I-586, cuneiform.portable.release): --engine torch
without the pack installed stops and names it; the ONNX engine passes the reader's weights' SHA-1 from the manifest
(READER_SHA1), as the release ships no face.pt. With onnx the
detector (both passes, the 2x one too), the reader and the word tagger run their ONNX files on onnxruntime, on the
CPU with --threads threads, and every step runs through cuneiform.portable.torchless: a step that imports PyTorch
stops, so the read needs no PyTorch and never falls back to it. The same scripts run for both engines; only the model
call differs (cuneiform.engines). --engine onnx with a release that has no ONNX files stops.

Device: --device cpu | cuda | auto (cuda when torch sees a GPU, else cpu; the onnx engine: cpu, without asking torch);
cuda that is not there, or cuda with the onnx engine, stops. A step that fails stops the read with its own message
(rule 4): nothing is read on another scale or another model."""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform import ondisk_portable as OP, ondisk_reads as ORD, provisional as PV

from . import guards as PG, photos as PH, release as RL
from .home import Home

if TYPE_CHECKING:
    from collections.abc import Callable

RUN_NAME_OK = PH.SAFE
TYPES_SOURCE = ("the CDLI API, /artifacts/<n>.json artifact_type, fetched with each photo by cuneiform read "
                "(cuneiform.portable.photos)")
# inputs of the caller's shell a read never inherits (besides every flag, inherited_drop): set here, or not at all
NEVER_INHERITED = ("COLUMNS", "EDGES", "EDGES_DIR", "EDGE_SCALE", "VIEW_FILTER", "LIVE_CROP", "RESUME", "ENVELOPE",
                   "ENVELOPE_DIR", "ENVELOPE_DETR_DIR", "FACES_DIR", "PIPELINE_LEGACY",
                   "READ_PERIOD", "OBJECT_TYPES", "INPUTS_ONLY", "LINEAGE_UNKNOWN_OK", "LINEAGE_APART", "READER_ONNX",
                   "READER_SHA1", "READER_WITH_VOCAB_SHA1", "LOGP_CACHE", "LOGP_CACHE_DEVICE", "NBEST_DUMP")


SMALL_FACE_PX = 200
ONNX_PATHS = ("onnx_detector", "onnx_reader")    # a release's ONNX files (onnxfiles.onnx_entries; onnx_words: a tagger's)


@dataclass(frozen=True)
class ReadOptions:
    """How a read runs (cuneiform read's options): DEVICE auto|cpu|cuda, the CPU THREADS of every step, WORDS (False:
    signs only, --no-words), ENGINE onnx|torch (None: the release's, engine_of)."""
    device: str = "auto"
    threads: int = 4
    words: bool = True
    engine: str | None = None
    local_only: bool = False
    envelope: str | None = None


DEFAULT_OPTIONS = ReadOptions()


class ReadError(Exception):
    pass


@dataclass(frozen=True)
class FaceAdvisories:
    """What a read's saved predictions warn of: small cuts (portable.json small_faces), the per-surface review
    advisories of each tablet (cuneiform.advisories; portable.json advisories) and the read log's lines for them."""
    small: list[dict[str, Any]]
    surfaces: dict[str, list[dict[str, Any]]]
    said: list[str]


def face_advisories(run_dir: Path, expected: set[str], detr_dir: Path | None = None) -> FaceAdvisories:
    """Check every input has a prediction (possibly zero lines), then flag small cuts, and per surface repeated signs
    and, from the detector's box files in DETR_DIR, faces with detector boxes but no sign read. Without DETR_DIR (no detector
    report) every missing-text advisory is unchecked, never passed."""
    from cuneiform import advisories as AV, predstore as PS
    preds = PS.preds(run_dir)
    if preds.keys() != expected:
        raise ReadError(f"{run_dir}: prediction IDs differ from inputs. Missing {sorted(expected - preds.keys())[:5]}, "
                        f"unexpected {sorted(preds.keys() - expected)[:5]}")
    out = []
    for pid, pred in preds.items():
        if pred.get("pid") != pid or not isinstance(pred.get("lines"), list):
            raise ReadError(f"{run_dir}: expected a prediction for {pid} with matching pid and a list of lines")
        for surface, (x0, y0, x1, y1) in ((pred.get("crops") or {}).get("faces") or {}).items():
            w, h = round(x1 - x0), round(y1 - y0)
            if max(w, h) < SMALL_FACE_PX:
                out.append({"tablet": pid, "surface": surface, "width": w, "height": h})
    surfaces = {pid: AV.surface_advisories(pid, pred, detr_dir) for pid, pred in preds.items()}
    said = [line for kind in (AV.REPEAT, AV.MISSING_TEXT) if (line := AV.summary(surfaces.items(), kind)) is not None]
    return FaceAdvisories(out, surfaces, said)


def small_face_warning(f: dict[str, Any]) -> str:
    return (f"warning: {f['tablet']} {f['surface']} is only {f['width']} x {f['height']} px in its photo. Faces under "
            f"{SMALL_FACE_PX} px read much worse; a photo with at least 300 px per face reads better")


def log_advisories(log: Callable[[str], None], adv: FaceAdvisories) -> None:
    for f in adv.small:
        log(f"  {small_face_warning(f)}")
    for line in adv.said:
        log(line)


def inherited_drop() -> set[str]:
    """What a read takes out of the caller's environment before it sets its own (rule 4): every flag of the registry
    (cuneiform.settings.feature_flags.FLAGS: a setting, an experiment or a guard exception), every retired behaviour flag, the
    legacy override variable, the reader's input paths (NEVER_INHERITED) and the options removed from face_infer
    (cuneiform.settings.removed_options.FACE_INFER: a stale one would stop the read). The read then sets exactly the
    release's settings and its own inputs, so nothing in the owner's or a collaborator's shell changes or un-guards a
    read."""
    from cuneiform.settings import feature_flags as FF, removed_options as RM
    retired = {k for b in FF.BEHAVIOURS.values() for k in b.retired_flags()}
    return set(FF.FLAGS) | retired | {FF.LEGACY_ENV} | set(NEVER_INHERITED) | set(RM.FACE_INFER)


def scripts_dir() -> Path:
    """The checkout's scripts/ (the detector's and the envelope's steps; the others run as the package's modules): the
    portable reader runs from a clone (`uv run cuneiform`, an editable install)."""
    from cuneiform.paths import data_root as dataroot
    s = dataroot.REPO / "scripts"
    if not (s / "ext" / "ebl_detr_hf.py").is_file():
        raise ReadError(f"{s} holds no ext/ebl_detr_hf.py: run `uv run cuneiform` inside a clone of the repository "
                        "(the package must be the clone's editable install)")
    return s


def engine_of(man: dict[str, Any], arg: str | None, pack: Callable[[], dict[str, Any] | None] = lambda: None) -> str:
    """The read's engine: ARG (--engine) when given, else the release's (a manifest from before I-546 names none: it
    was built for PyTorch). onnx needs the release's ONNX files and onnxruntime; torch needs torch and, on a release
    with a PyTorch pack, the pack installed (PACK: asked only then, release.installed_pack's; None when it is not),
    so a damaged or deleted pack never stops an onnx read."""
    eng = str(arg or man.get("engine", RL.TORCH_ENGINE))
    if eng not in (RL.TORCH_ENGINE, RL.ONNX_ENGINE):
        raise ReadError(f"--engine {eng!r}: {RL.ONNX_ENGINE} or {RL.TORCH_ENGINE}")
    if eng == RL.ONNX_ENGINE and not all(k in man["paths"] for k in ONNX_PATHS):
        raise ReadError(f"the installed {man['period']} release {man['version']} has no ONNX files (engine "
                        f"{man.get('engine', RL.TORCH_ENGINE)}): install a release built with them, or read with "
                        f"--engine {RL.TORCH_ENGINE}")
    lib, fix = {RL.ONNX_ENGINE: ("onnxruntime", "sync with `--group portable`"),
                RL.TORCH_ENGINE: ("torch", ("install the full packages (`uv sync --locked`), or read without "
                                            f"--engine ({RL.ONNX_ENGINE}, on the processor)"))}[eng]
    if importlib.util.find_spec(lib) is None:          # a slim install has one engine's library, not both
        raise ReadError(f"the {eng} engine needs {lib}, which this install lacks: {fix}")
    if eng == RL.TORCH_ENGINE and RL.TORCH_PACK in (man.get("packs") or {}) and pack() is None:
        raise ReadError(f"--engine {RL.TORCH_ENGINE} reads the PyTorch weights, which are in the optional PyTorch pack "
                        f"of release {man['version']} ({RL.zip_name(man['version'], RL.TORCH_PACK)}), not installed "
                        f"here: download it, unzip it and run `cuneiform setup --from <that folder>`; or read without "
                        f"--engine (on the processor, {RL.ONNX_ENGINE})")
    return eng


def device_of(arg: str, engine: str = "torch") -> str:
    """The read's device for --device ARG: the onnx ENGINE runs on the cpu (auto is cpu; torch is not asked);
    the torch engine on cuda when asked and there (auto: when torch sees a GPU)."""
    if arg not in ("cpu", "cuda", "auto"):
        raise ReadError(f"--device {arg!r}: cpu, cuda or auto")
    if engine == RL.ONNX_ENGINE:
        if arg == "cuda":
            raise ReadError(f"--device cuda: the {RL.ONNX_ENGINE} engine runs on the cpu (onnxruntime); read with "
                            f"--engine {RL.TORCH_ENGINE} for the GPU")
        return "cpu"
    import torch
    if arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if arg == "cuda" and not torch.cuda.is_available():
        raise ReadError("--device cuda, but torch sees no CUDA device (use --device cpu or auto)")
    return arg


def python_of(engine: str) -> list[str]:
    """How a step runs: `python SCRIPT` or `python -m MODULE`, or for the onnx engine `python -m
    cuneiform.portable.torchless SCRIPT` (or `-m MODULE`; PyTorch unimportable in the step)."""
    return [sys.executable] + (["-m", "cuneiform.portable.torchless"] if engine == RL.ONNX_ENGINE else [])


def _run(cmd: list[str], home: Home, env: dict[str, str], what: str, log: Callable[[str], object]) -> str:
    log(f"  {what} ...")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=home.root, env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", check=False)
    if p.returncode != 0:
        tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-25:])
        raise ReadError(f"{what} failed (exit {p.returncode}):\n{tail}")
    log(f"  {what}: done in {time.time() - t0:.0f} s")
    return p.stdout + p.stderr


def check_release(man: dict[str, Any]) -> dict[str, Any]:
    """The installed release's read settings, checked against this checkout: a release built before the portable
    read ran the adopted behaviours (it named a legacy override), or for other behaviour versions than this code
    runs, stops (rebuild and install it again)."""
    from cuneiform.settings import feature_flags as FF
    rd = man["read"]
    if rd.get("crop_route") != "live" or "pipeline_legacy" in rd or "redetect_device" not in rd:
        raise ReadError(f"the installed {man['period']} release {man['version']} predates the portable read of record "
                        "(I-335: the view filter, edges and envelope read through the reader's own steps): build a "
                        "release from this checkout and run `cuneiform setup` again")
    for b in ("view_filter", "edges", "envelope", "sparse_redetect"):   # a release before I-338's retirement of
        if rd.get(b) != FF.BEHAVIOURS[b].version:                       # SPARSE_REDETECT recorded it as true
            raise ReadError(f"the installed {man['period']} release {man['version']} was built for {b} "
                            f"{rd.get(b)}, this checkout runs {FF.BEHAVIOURS[b].version}: build and install a "
                            "release from this checkout")
    columns = rd["env"].get("COLUMNS")
    if (man.get("words") or {}).get("sign_only") is True:
        requested = man["recipe"]["COLUMNS"].get("value")
        if columns != requested or (columns is not None and (man["period"], columns) != ("ed3", "width")):
            raise ReadError(f"{man['period']}: inconsistent sign-only COLUMNS setting")
    elif columns is not None:
        raise ReadError(f"{man['period']}: unexpected portable COLUMNS setting")
    return rd


def older_release_note(rd: dict[str, Any]) -> str:
    """What the 2x step says of a release built when it carried the recipe's re-detection device (before F-0229):
    that device is not used; the read's own is, as for the 1x pass."""
    if rd["redetect_device"] == RL.REDETECT_ON_READ_DEVICE:
        return ""
    return f"; the release names {rd['redetect_device']}, from before F-0229, and is not followed"


def object_types_file(home: Home, name: str, photos: list[PH.Photo]) -> Path:
    """runs/_<name>/object_types.json: the CDLI object type of each P-number read (objecttypes.provided_types)."""
    f = home.runs / f"_{name}" / "object_types.json"
    return OP.ObjectTypes.write(f, {"source": TYPES_SOURCE, "types": {p.id: p.object_type for p in photos
                                                                       if p.kind == "cdli"}})


def words_model(home: Home, man: dict[str, Any], engine: str = "torch") -> Path:
    """The installed word model of a release: for the onnx ENGINE a tagger's ONNX file (a backoff model, .pkl, is no
    network: it reads as it is); a release built before words were part of the read stops."""
    rel = man["paths"].get("words")
    if engine == RL.ONNX_ENGINE and rel and rel.endswith(".pt"):
        if "onnx_words" not in man["paths"]:
            raise ReadError(f"the installed {man['period']} release {man['version']} has no ONNX file of its word "
                            f"tagger: install a release built with them, or read with --engine {RL.TORCH_ENGINE}")
        rel = man["paths"]["onnx_words"]
    if not rel:
        raise ReadError(f"the installed {man['period']} release {man['version']} has no word model (it was built "
                        "before a read gave words): install a newer release, or read with --no-words "
                        "(signs only)")
    return home.data.joinpath(*rel.split("/"))


def installed(home: Home, man: dict[str, Any], key: str) -> Path:
    """The installed file of the release's path KEY (its manifest's "paths")."""
    return home.data.joinpath(*man["paths"][key].split("/"))


def detector_args(home: Home, man: dict[str, Any], engine: str, dev: str) -> list[str]:
    """The detector's engine arguments: the release's ONNX file (the onnx ENGINE, on the cpu), or its checkpoint on
    DEV."""
    if engine == RL.ONNX_ENGINE:
        return ["--onnx", str(installed(home, man, "onnx_detector"))]
    return ["--device", dev, "--checkpoint", str(installed(home, man, "detector"))]


def engine_entry(man: dict[str, Any], engine: str) -> dict[str, Any]:
    """portable.json's "engine": the read's ENGINE, the release's ONNX files it read with, the release's engine."""
    files = {k: v for k, v in man["paths"].items() if k.startswith("onnx_")} if engine == RL.ONNX_ENGINE else {}
    return {"engine": engine, **files, "release_engine": man.get("engine", RL.TORCH_ENGINE)}


def _reader_parse_args(man: dict[str, Any]) -> list[str]:
    """Older releases predate the binding. The word step checks the pin against the actual run."""
    if "reader_parse" not in man:
        return []
    binding = man["reader_parse"]
    pin = binding.get("weights_vocab_sha1") if isinstance(binding, dict) else None
    if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{40}", pin) or binding.get("version") not in ("v5", "v7"):
        raise ReadError("invalid reader_parse in the installed release manifest")
    return ["--reader-parse", binding["version"], pin]


def add_words_to(home: Home, run_dir: Path, man: dict[str, Any], env: dict[str, str],
                 log: Callable[[str], object] = print,
                 engine: str = "torch") -> dict[str, Any]:
    """Step 6: RUN_DIR's words from the release's word model on ENGINE (cuneiform.word_layer --sidecar-only
    --mark-trained); returns portable.json's record of them."""
    model = words_model(home, man, engine)
    _run([*python_of(engine), "-m", "cuneiform.word_layer", run_dir.name, "--model", model.as_posix(),
          "--runs", str(run_dir.parent), "--sidecar-only", "--mark-trained", *_reader_parse_args(man)], home, env,
         "words", log)
    w = ORD.RunWords.read(run_dir / "words.json").as_dict()
    return {"model": man["words"]["model"], "model_sha1": w["model_sha1"], "tablets": w["record"]["tablets"],
            "trained": sorted(w.get("trained") or {})}


def doubt_of(man: dict[str, Any]) -> dict[str, Any]:
    """The installed release's doubt entry (cuneiform.portable.release.doubt_for); a release built before the read
    wrote editions stops."""
    if "doubt" not in man:
        raise ReadError(f"the installed {man['period']} release {man['version']} has no doubt rule (it was built before "
                        "a read wrote ATF editions): install a newer release, or read with --no-words (signs only)")
    from cuneiform.settings import feature_flags as FF
    doubt = man["doubt"]
    if doubt.get("rule") is not None and man["read"].get("decode_witness") != FF.BEHAVIOURS["decode_witness"].version:
        return {"rule": None, "why_none": "The installed doubt rule lacks a matching confidence decoder version. "
                                          "Install a release calibrated for this decoder to mark doubtful signs."}
    return doubt


def words_ready(home: Home, man: dict[str, Any], engine: str = "torch") -> None:
    """What steps 6 and 6b need from the installed release (its word model, its doubt entry); stops when it is old."""
    words_model(home, man, engine)
    _reader_parse_args(man)
    doubt_of(man)


def _word_skip(home: Home, man: dict[str, Any], engine: str, words: bool, log: Callable[[str], object]) -> str | None:
    """Only the explicit release marker or --no-words may skip words and the edition."""
    if (man.get("words") or {}).get("sign_only") is True:
        if ("words" in man["paths"] or "onnx_words" in man["paths"] or (man.get("doubt") or {}).get("rule") is not None
                or "model" in man["words"] or any(f["role"] == "words" for f in man["files"])):
            raise ReadError(f"{man['period']}: sign-only manifest contradicts its word model or edition rule")
        log(RL.SIGN_ONLY)
        return RL.SIGN_ONLY
    if not words:
        return "--no-words: signs only"
    words_ready(home, man, engine)
    return None


def write_edition(home: Home, run_dir: Path, man: dict[str, Any], env: dict[str, str],
                  log: Callable[[str], object] = print,
                  engine: str = "torch") -> dict[str, Any]:
    """Step 6b: RUN_DIR's ATF editions (cuneiform.edition_write, with the release's doubt rule or its reason for none) into
    RUN_DIR/atf/; returns portable.json's record of them."""
    d = doubt_of(man)
    if d["rule"] is not None:
        from cuneiform import ondisk as OD, recipebehaviour as RB
        cfg = OD.RunConfig.read_if(run_dir / "config.json")
        actual = RB.calibration_input(cfg.as_dict()) if cfg is not None else None
        if actual is None or actual != d.get("inputs"):
            d = {"rule": None, "why_none": "The installed doubt rule has no verified match to this read's inputs."}
    cmd = [*python_of(engine), "-m", "cuneiform.edition_write", run_dir.name, "--runs", str(run_dir.parent),
           "--out", str(run_dir / "atf"), "--portable-release", man["version"], man["model"],
           *(["--public"] if "public" in man else [])]        # a public model version's release (I-753)
    if d["rule"] is not None:
        f = home.runs / f"_{run_dir.name}" / "doubt.json"
        OP.DoubtFile.write(f, {"doubt": d["rule"]})
        cmd += ["--doubt", str(f)]
    else:
        reason = d["why_none"]
        if not isinstance(reason, str) or not reason:
            raise ReadError("Missing reason for unavailable doubt rule")
        cmd += ["--no-doubt", reason]
    _run(cmd, home, env, "ATF editions", log)
    rec = ORD.EditionRecord.read(run_dir / "atf" / "atf.json").as_dict()
    return {"folder": "atf", "tablets": rec["tablets"], "signs": rec["signs"], "doubtful": rec["doubtful"],
            "doubt": rec["doubt"], "no_doubt": rec["no_doubt"]}


def code_commit(scripts: Path) -> Path:
    """Require either the verified source distribution or a named checkout before fetching any photos."""
    from cuneiform.paths import code_state as CS, data_root, portable_source
    if (scripts.parent / portable_source.MANIFEST).is_file():
        if (scripts.parent / ".git").exists():
            raise ReadError("portable source manifest inside a checkout: use a separate folder")
        try:
            portable_source.verify(scripts.parent)
        except (OSError, ValueError) as exc:
            raise ReadError(f"cannot verify portable source: {exc}") from exc
        return scripts
    if scripts.parent == data_root.REPO and not (scripts.parent / ".git").exists():
        raise ReadError("Missing portable-source.json. Extract the source release again or use a git clone.")
    try:
        CS.commit(scripts)
    except CS.CommitUnknown as e:
        raise ReadError(f"{e}: a read records the commit of its code, so it needs git and a `git clone` of the "
                        "repository (not GitHub's Download ZIP); see docs/GETTING_STARTED.md, steps 1 and 2") from None
    return scripts


def input_photos(home: Home, inputs: list[str], log: Callable[[str], None], *, local_only: bool = False) -> list[PH.Photo]:
    """Keep repeated requests once. Distinct IDs must survive a case-insensitive run directory."""
    if local_only:
        for arg in inputs:
            if not Path(arg).is_file():
                raise PH.FetchError(f"--local-only requires an existing photo file for every input: {arg!r}")
    seen: dict[str, PH.Photo] = {}
    for arg in inputs:
        # A file removed since the batch check must never fall through to a catalogue lookup.
        ph = PH.add_file(home, arg) if local_only else PH.fetch(home, arg)
        key = ph.id.casefold()
        if key in seen:
            prev = seen[key]
            if (prev.id, prev.kind, prev.sha256) != (ph.id, ph.kind, ph.sha256):
                raise ReadError(f"conflicting photo IDs {prev.id!r} and {ph.id!r}: use distinct names or separate runs")
            log(f"  photo {ph.id}: repeated input, reading once")
            continue
        seen[key] = ph
        log(f"  photo {ph.id}: {ph.cache}" + (f" from {ph.url}" if ph.url not in (None, "") else f" ({ph.original})")
            + (f", object type {ph.object_type!r}" if ph.kind == "cdli" else ""))
    return list(seen.values())


def local_envelope(home: Home, inputs: list[str], opts: ReadOptions) -> PH.Photo | None:
    if opts.envelope is None:
        return None
    if not opts.local_only or len(inputs) != 1:
        raise ReadError("--envelope requires --local-only and one tablet photo")
    if not Path(opts.envelope).is_file():
        raise ReadError(f"--envelope requires an existing photo file: {opts.envelope!r}")
    return PH.add_file(home, opts.envelope)


@dataclass(frozen=True)
class EnvelopeCommands:
    home: Home
    env: dict[str, str]
    log: Callable[[str], object]
    ep: list[str]
    detr: list[str]

    def prepare(self, name: str, photos: list[PH.Photo], extra: PH.Photo | None,
                *, local_only: bool) -> tuple[dict[str, str], dict[str, Any]]:
        from cuneiform import envelope as EV

        home, env, log, ep, detr = self.home, self.env, self.log, self.ep, self.detr
        cands = [] if local_only else EV.candidates([p.id for p in photos], home.data)   # 4. envelope
        env_in: dict[str, str] = {}
        if extra:
            log(f"  envelope: local photo {extra.id} for {photos[0].id}")
        elif cands:
            log(f"  envelope: {len(cands)} tablets may have a CDLI envelope photo ({', '.join(cands[:8])})")
        if extra or cands:
            ein, eout = EV.input_dirs(name)
            if not extra:
                _run(ep + ["head", "--run", f"_{name}"], home, env, "envelope photos: HEAD (CDLI)", log)
                _run(ep + ["fetch", "--run", f"_{name}"], home, env, "envelope photos: fetch (CDLI)", log)
            local = ["--local", str(extra.path)] if extra else []
            _run(ep + ["crops", f"_{name}", ein, *local], home, env, "envelope crops", log)
            if any((home.root / ein).glob("*.jpg")):
                _run(detr + [str(home.root / ein), "-o", str(home.root / eout)], home, env,
                     "sign detector on the envelope crops", log)
            else:
                (home.root / eout).mkdir(parents=True, exist_ok=True)   # every candidate's envelope listed absent
            env_in = {EV.DIR_ENV: ein, EV.DETR_ENV: eout}

        envelope: dict[str, Any] = {"candidates": cands, **env_in}
        if extra:
            envelope["local"] = {"tablet": photos[0].id, "id": extra.id, "sha256": extra.sha256, "original": extra.original}
        return env_in, envelope


def read(home: Home, inputs: list[str], period: str, name: str | None = None, opts: ReadOptions = DEFAULT_OPTIONS,
         log: Callable[[str], object] = print) -> Path:
    from cuneiform import envelope as EV, runlines as RLN
    said: list[str] = []
    shout = log

    def log(msg: str) -> None:                                      # what the read prints, kept for runs/<run>/read.log
        said.append(msg)
        shout(msg)
    man = RL.installed_manifest(home.data, period)
    rd = check_release(man)
    eng, threads = engine_of(man, opts.engine, lambda: RL.installed_pack(home.data, period)), opts.threads
    skip = _word_skip(home, man, eng, opts.words, log)
    s = code_commit(scripts_dir())
    dev = device_of(opts.device, eng)
    name = name or f"{period}-{time.strftime('%Y%m%d-%H%M%S')}"
    if not RUN_NAME_OK.match(name) or name.startswith("_"):
        raise ReadError(f"--name {name!r}: letters, digits and _ . , - only, not starting with _")
    run_dir = home.runs / name
    if run_dir.exists():
        raise ReadError(f"{run_dir} exists: choose another --name")
    crops = home.data / "ext" / "detr_in" / name
    if crops.exists():
        raise ReadError(f"{crops} exists: a run's crops are written once (choose another --name)")
    log(f"read {name}: {len(inputs)} inputs, period {period} ({man['name']}), release {man['version']}, "
        f"engine {eng}, device {dev}" + PV.banner(man))

    extra = local_envelope(home, inputs, opts)
    photos = input_photos(home, inputs, log, local_only=opts.local_only)           # 1. photos
    if extra and extra.sha256 == photos[0].sha256:
        raise ReadError("--envelope and the tablet photo have identical contents")
    stale = [d for d in (home.runs / f"_{name}", *(home.root / d for d in EV.input_dirs(name)),
                         Path(f"{crops}_edges"), home.data / "ext" / "detr_out" / name) if d.exists()]
    if stale:                                          # a failed read's leftovers are never read as this one's
        raise ReadError(f"{stale[0]} exists (left by an earlier read named {name}?): choose another --name, or delete "
                        f"the folders of that read ({', '.join(str(d) for d in stale)})")
    src = home.runs / f"_{name}" / "tablets"
    for ph in photos:
        (src / ph.id).mkdir(parents=True, exist_ok=True)
    types = object_types_file(home, name, photos).relative_to(home.root).as_posix()

    drop = inherited_drop() | set(rd["unset"])         # the recipe's unset settings are unset here too
    env = {k: v for k, v in os.environ.items() if k not in drop}
    # PORTABLE_READ=1, the one switch of the research guards (cuneiform.portable.guards, owner 2026-12-12): nothing a
    # portable read writes is scored, so its steps run none (lineage, LM, frozen set code); honoured in a home only
    env.update({**home.env(), "PYTHONIOENCODING": "utf-8", PG.ENV: "1"})
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # --threads: the CPU threads of every step (torch reads them)
        env[v] = str(threads)
    if dev == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    py = python_of(eng)                                # the onnx engine: every step without PyTorch (torchless)
    _run([*py, "-m", "cuneiform.crop_set_build", f"_{name}", name],   # 2. crops
         home, {**env, "PHOTOS": "data/img", "QUALITY": str(rd["crop_quality"]), "OBJECT_TYPES": types},
         "faces", log)
    n_crops = len(list(crops.glob("*.jpg")))
    if not n_crops:
        raise ReadError(f"no face was found on any photo (see {crops / 'faces.json'})")
    log(f"  faces: {n_crops} cut into {crops}")
    detr = [*py, str(s / "ext" / "ebl_detr_hf.py"), *detector_args(home, man, eng, dev), "--score-thr", "0.3",
            "--threads", str(threads)]                 # 3. detector: one command, both passes and the envelope
    detr_out = home.data / "ext" / "detr_out" / name
    _run(detr + [str(crops), "-o", str(detr_out)], home, env, f"sign detector ({eng})", log)
    sr = [*py, str(s / "ext" / "sparse_redetect.py")]   # 3b. the sparse faces re-detected at 2x
    _run(sr + ["prepare", str(crops), str(detr_out)], home, env, "sparse faces", log)
    sparse = Path(f"{crops}_sparse")
    if any(sparse.glob("*.jpg")):
        # Release the detector's large temporary buffers between operations on sparse crops.
        _run([*detr, *(["--no-arena"] if eng == RL.ONNX_ENGINE else []),
              "--test-scale", "2666", "1600", str(sparse), "-o", f"{detr_out}_sparse_ts1600"], home, env,
             f"sign detector at 2x on the sparse faces ({dev}, the read's device and engine"
             f"{older_release_note(rd)})", log)
    else:
        Path(f"{detr_out}_sparse_ts1600").mkdir(parents=True, exist_ok=True)
    _run(sr + ["merge", str(detr_out)], home, env, "merge of the re-detections", log)
    detr_dir = Path(f"{detr_out}_up2")

    ep = [*py, str(s.parent / "scripts" / "data" / "envelope_photos.py")]
    commands = EnvelopeCommands(home, env, log, ep, detr)
    env_in, envelope = commands.prepare(name, photos, extra, local_only=opts.local_only)

    model, lm = installed(home, man, "model"), installed(home, man, "lm")   # 5. reader
    fenv = {**env, **rd["env"], **env_in, "LM_PATH": str(lm), "NSCALE": "detr", "LIVE_CROP": rd["live_crop"],
            "READ_PERIOD": period, "OBJECT_TYPES": types, "DETR_DIR": detr_dir.relative_to(home.root).as_posix(),
            **({"READER_ONNX": str(installed(home, man, "onnx_reader")),     # the release ships no face.pt: the
                "READER_SHA1": man["onnx"]["reader"]["source_sha1"],
                "READER_WITH_VOCAB_SHA1": man["onnx"]["reader"].get("weights_vocab_sha1", "")}
               if eng == RL.ONNX_ENGINE else {})}
    _run([*py, "-m", "cuneiform.face_read", str(model), f"_{name}", name], home, fenv,
         "reader and sign LM", log)
    adv = face_advisories(run_dir, {ph.id for ph in photos}, detr_dir)
    wrec, erec = ((add_words_to(home, run_dir, man, env, log, eng),
                   write_edition(home, run_dir, man, {**env, "OBJECT_TYPES": types}, log, eng)) if skip is None
                  else ({"skipped": skip}, {"skipped": skip}))
    rec = {"portable": "cuneiform read (IDEAS I-335)", "run": name, "period": period,
           "release": {"version": man["version"], "model": man["model"], "lm": man["lm"],
                       "manifest": RL.installed_record(home.data, period)},
           "device": dev, "redetect_device": dev,
           "engine": engine_entry(man, eng),
           "inputs": [{"id": p.id, "kind": p.kind, "url": p.url, "sha256": p.sha256,
                       "object_type": p.object_type, "cache": p.cache,
                       **({"original": p.original} if p.kind == "file" else {})}
                      for p in photos],
           "crops_dir": crops.relative_to(home.root).as_posix(), "detr_dir": detr_dir.relative_to(home.root).as_posix(),
           "object_types": types, "envelope": envelope,
           "words": wrec, "edition": erec, "small_faces": adv.small, "advisories": adv.surfaces,
           "read_settings": rd, "deviations": man["deviations"], "written": time.strftime("%Y-%m-%d %H:%M"),
           **PV.stamp(man)}
    tsv = RLN.write_tsv(run_dir, ref=home.data / "ref")
    OP.PortableRead.write(run_dir / "portable.json", rec)   # completion marker after all data exports
    log_advisories(log, adv)
    log(f"wrote {run_dir} ({len(photos)} tablets): every line in {tsv.name}; open it with: uv run --no-sync cuneiform viewer")
    (run_dir / "read.log").write_text("".join(f"{m}\n" for m in said), encoding="utf-8")
    return run_dir

