"""Model releases for the portable reader (IDEAS I-335): the format, building one, and installing one (setup).

A release is one flat folder, so that any host can serve it as it is (a static web folder, a GitHub release's assets,
a Hugging Face repo, a shared drive, or a local folder through file://):

  release.json                  {"format", "version", "built", "commit", "periods": {P: "manifest-P.json"},
                                 "manifests": {"manifest-P.json": SHA-256}}
  manifest-<period>.json        one per period (below)
  <sha256[:16]>-<file name>     every file, named by its content: a file two periods share (the detector, the sign
                                list) is stored once

A period's manifest lists every file the read of that period needs, each with its role, its stored name, its SHA-256
and size, and where setup installs it (`install`, relative to the home's data root):

  reader       the model of record (benchmark/current_recipe.json MODEL): face.pt, vocab.json, arch.json
               and empty meta.json after excluding unsupported priors. Training metadata stays private.
               -> releases/<version>/common/readers/<group SHA-256>/
  sign_lm      the inference counts from LM_PATH. Training lines and research sidecars stay private.
               -> releases/<version>/<period>/signlm/
  words        the period's word model of record (benchmark/word_models.json, IDEAS I-293: sign names to readings,
               determinatives and words) as a slim copy (cuneiform.reading.slim_word_model, IDEAS I-383: only the
               backoff entries its predict() uses, so every word is the same and the five models of record take
               ~103 MB instead of ~442 MB) with its meta.json (the copy's SHA-1, and under "slimmed" the source's
               name and SHA-1 and how it was derived) -> releases/<version>/<period>/words/; and its training
               pairs' sidecar (the ids of the texts it trained on, no text) -> the data-root path its meta.json names,
               where add_words.py reads it (the pairs themselves are not shipped: add_words.py --sidecar-only)
  detector     eBL's Deformable DETR checkpoint (cuneiform.detr_hf; SHA-256 pinned there too)
               -> releases/<version>/common/detector/
  sign_list    OGSL's ogsl-sl.json -> ref/ogsl/ogsl/ogsl-sl.json, where cuneiform.atf reads it
  (no frozen evaluation lists: a portable read runs none of the research guards that read them, IDEAS I-586,
  cuneiform.portable.guards)
  onnx         with build(onnx=...), the ONNX exports of the three networks (IDEAS I-546; scripts/release/onnx_gate.py
               export writes them, and its gate (1) checks them): the detector -> releases/<version>/common/onnx/,
               the reader -> releases/<version>/common/onnx/<SHA-256>.onnx, a word tagger (a .pt word model) beside
               its slim copy and meta.json (releases/<version>/<period>/words/<stem>.onnx, which add_words.py holds to
               that meta.json's SHA-1; a backoff word model, .pkl, has no network and reads as it is on either
               engine). Each file must be an export of the very weights the release carries (its metadata's source
               SHA-1: the pinned checkpoint, the reader's face.pt, the slim word model), else the build stops; and
               each must be one that onnx_gate.py raw compared with PyTorch and passed: the export folder's gate.json
               names every file it checked by SHA-1 with its network's verdict, and a file it does not name, or a
               network that failed, stops the build. an aggregate gate.json ships (role onnx_gate)
               -> releases/<version>/common/onnx/gate.json

The engine: "engine" "onnx" in a manifest built with the ONNX files (paths onnx_detector, onnx_reader and, for a
tagger, onnx_words; "onnx" each file's export record), "torch" without them; a manifest from before I-546 names none and was read on
PyTorch. The portable read runs the release's engine (cuneiform.portable.read; --engine names the other one).

The PyTorch pack (owner 2026-12-12, IDEAS I-586): a release built with the ONNX files keeps the files only PyTorch reads
(torch_only: the reader's face.pt, the detector checkpoint, a word tagger's .pt) out of the release folder and its zip,
in a second folder, the optional pack <release>-torch (zip cuneiform-release-<version>-torch.zip) for GPU readers:

  pack.json                     {"format", "pack": "torch", "version", "built", "commit", "periods": {P: "pack-torch-P.json"},
                                 "manifests": {"pack-torch-P.json": SHA-256}}
  pack-torch-<period>.json      {"format", "pack", "version", "period", "files": [the period's torch-only files]}
  <sha256[:16]>-<file name>     its files, content-named as the release's

Each release manifest names its period's pack manifest by SHA-256 ("packs": {"torch": {"manifest", "sha256", "files",
"size"}}), so a pack installs only onto the release it was built with: `cuneiform setup --from <the pack's folder>`
(install_pack) checks the pack manifest against both pack.json and the installed release manifest, then every file's
size and SHA-256 as setup does, and records it in installed.json (the period's "packs"). --engine torch on a release
with a pack that is not installed stops, naming the pack (read.engine_of). A release built without the ONNX files
(engine torch) has no pack: every file is in the release.

and the doubt rule (IDEAS I-239): "doubt" {"rule", "why_none"}, the rule that puts '?' on a sign of the read's ATF
edition (cuneiform.edition.Doubt: FINDINGS §65's lowest 20% by confidence), fitted on the period's selected validation
read (defaulting to the recipe's read of record) and naming that reader's SHA-1; rule null, with the
reason in why_none, when the release's reader or confidence decoder differs from that read: a rule fitted
on another reader's confidences would mark other signs, so the edition marks none and its header says why. Then the
read settings: "read" holds the face_infer.py environment (the recipe's read settings that go to it: LM
weights, blank penalty, scale rule, the LM guard's lists), the view selection, the sparse re-detection and the
detector backend, the crop route and the versions of the adopted behaviours it runs (view filter, edges, envelope);
"recipe" every read setting of the recipe with the finding that adopted it; "deviations" what the portable read does
differently from a research read of record, and why. setup checks every file's size and SHA-256 as
it downloads it, and a file already installed with the right SHA-256 is kept. Nothing is uploaded anywhere: the owner
chooses the host and passes its URL to setup (--from), which remembers it in the home's config.json.

A public release of a version of Cuneiform Reader (IDEAS I-753; release_build --model-version) is built from that
version's bindings and then rewritten for publication by cuneiform.portable.public_release: public model names, public
stored names (install paths unchanged), no finding, card or research path in its manifests, "public" and
"reader_parse" records, and the research record beside the folder (<OUT>.provenance.json)."""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.portable.reader_paths import (
    check_install_targets, check_zip_paths, zip_part, matches_package, share_reader, ReaderStage, ReaderError,
)
from cuneiform import ondisk_base as OB, ondisk_portable as OP, periods as PER

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

FORMAT = OP.FORMAT
INDEX = "release.json"
TOKEN_ENV = "CUNEIFORM_RELEASE_TOKEN"       # sent as "Authorization: Bearer ..." to an http(s) host (a private repo)
URL_ENV = "CUNEIFORM_RELEASE_URL"
USER_AGENT = "cuneiform-portable/0.1"
CHUNK = 1 << 20

PACK_INDEX = "pack.json"
TORCH_PACK = "torch"                         # the optional PyTorch pack (the module doc)


# The behaviours (cuneiform.settings.feature_flags.BEHAVIOURS, I-338) run in a portable read as in every read: the view filter,
# the edge read and the envelope read, through the reader's own steps (cuneiform.portable.read). A release records their
# versions, and a read whose checkout runs other versions stops (read.check_release).
LIVE_CROP = "v1"           # the live cut through the q95 round trip: the same pixels as the crops the detector saw
# The sparse faces' 2x pass runs on the read's own device, as the 1x pass (F-0229 hazard A): a release never carries
# the recipe's REDETECT_DEVICE to a machine that may lack it. A release built before names a device: the read runs on
# its own device all the same and says so in its log (read.read).
REDETECT_ON_READ_DEVICE = "read"


SIGN_LIST = "ref/ogsl/ogsl/ogsl-sl.json"



class ReleaseError(Exception):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def stored_name(sha: str, name: str) -> str:
    return f"{sha[:16]}-{name}"


# ------------------------------------------------------------------------------------------------- building

def read_settings(entries: dict[str, dict[str, Any]], *, sign_only_period: str | None = None
                  ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """(the "read" block, the "recipe" record, the deviations) of one period from its resolved recipe read entries
    (cuneiform.recipe.resolved(rec, period, "read")). Every recipe setting the read does not apply as a research read
    of record would is a deviation, stated."""
    from cuneiform import objecttypes as OT, recipe as R
    env, record, dev, unset = {}, {}, [], []
    for k, e in entries.items():
        record[k] = {f: e[f] for f in ("value", "finding", "since", "per_job") if f in e}
        d = R.KEYS[k]
        # Install the LM separately. Leave columns unset except on an explicit sign-only request.
        if (not d.in_env or "per_job" in e or k == "LM_PATH"
                or (k == "COLUMNS" and (sign_only_period is None or e.get("value") is None))):
            continue
        if k == "COLUMNS" and (sign_only_period, e["value"]) != ("ed3", "width"):
            raise ReleaseError(f"{sign_only_period}: unsupported sign-only COLUMNS setting")
        if e.get("value") is None:
            unset.append(d.var)              # the recipe unsets it: the read never takes it from the caller's shell
        else:
            env[d.var] = str(e["value"])

    def val(k: str) -> object:
        return (entries.get(k) or {}).get("value")
    if val("NSCALE") != "detr":
        raise ReleaseError(f"recipe NSCALE {val('NSCALE')!r}: the portable read runs the detector scale (detr) only")
    from cuneiform.settings import feature_flags as FF
    vf = FF.BEHAVIOURS["view_filter"]
    read = {"decode_witness": FF.BEHAVIOURS["decode_witness"].version,
            "env": env, "unset": sorted(unset), "view_filter": vf.version,
            "edges": FF.BEHAVIOURS["edges"].version, "envelope": FF.BEHAVIOURS["envelope"].version,
            "sparse_redetect": FF.BEHAVIOURS["sparse_redetect"].version, "redetect_device": REDETECT_ON_READ_DEVICE,
            "detr_backend": "transformers",
            "crop_route": "live", "live_crop": LIVE_CROP, "crop_quality": 95}
    dev.append(f"detector backend transformers (cuneiform.detr_hf, I-334; CPU parity with WSL holds, F-0141), the "
               f"recipe's (the one detector since I-493); device cuda when torch sees a GPU, else cpu (recipe {val('DETR_DEVICE')}); the 2x re-detection of "
               f"sparse faces on the same device as the 1x pass, the read's own, not the recipe's "
               f"{val('REDETECT_DEVICE')} (a collaborator's machine may have no GPU; cuda/cpu parity at 2x is measured "
               "for mmdet-wsl, F-0229, not yet for transformers)")
    dev.append("crop route live v1 (the recipe leaves the route to each job, I-269): the faces and edge strips are cut "
               "from the photo through the q95 JPEG round trip, the pixels of the saved q95 crops the detector reads; "
               "a read of record cut live without the round trip (live v0) differs in about a quarter of its lines")
    dev.append("ED III candidate uses COLUMNS=width. Estimated columns can split lines or repeat signs on background."
               if "COLUMNS" in env else
               "COLUMNS unset: no column split; the multi-column sets' reads of record split Ur III columns by sign "
               "width (COLUMNS=width), so a multi-column face is read as one column")
    dev.append(f"the view filter ({vf.name} {vf.version}, {vf.finding}) takes each CDLI tablet's object type from the "
               f"CDLI API (/artifacts/<n>.json artifact_type, the field the {OT.CATALOGUE_SNAPSHOT} catalogue snapshot's "
               "object_type was taken from) through OBJECT_TYPES, not from the snapshot itself, which a collaborator "
               "does not have; a type CDLI changed since the snapshot is read as it is now")
    return read, record, dev


def torch_only(role: str, install: str) -> bool:
    """Whether the file of ROLE installed at INSTALL is read by PyTorch only (the reader's face.pt, the detector
    checkpoint, a word tagger's .pt) or is the notice of those (release_build.stage_notices): in a release with the
    ONNX files it ships in the PyTorch pack (the module doc). The one list of what goes where."""
    name = install.rsplit("/", 1)[-1]
    return ((role == "reader" and name == "face.pt") or role in ("detector", "notice_torch")
            or (role == "words" and name.endswith(".pt")))


def _add(files: dict[str, str], out: Path, src: Path, role: str, install: str) -> dict[str, Any]:
    """Copy SRC into the folder OUT under its content name (once) and return its manifest entry."""
    if not src.is_file():
        raise ReleaseError(f"{src} missing: {role} of the release")
    sha = sha256_file(src)
    name = stored_name(sha, src.name)
    if name not in files:
        dst = out / name
        if not dst.exists():
            tmp = dst.with_name(dst.name + ".part")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        files[name] = sha
    return {"role": role, "name": name, "sha256": sha, "size": src.stat().st_size, "install": install}


def word_files(period: str, data_root: Path, base: str, stage: Path, entry: dict[str, Any] | None = None
               ) -> tuple[dict[str, Any], list[tuple[Path, str]]]:
    """PERIOD's word model of record (cuneiform.runwords: benchmark/word_models.json), or ENTRY ({"model", "model_sha1",
    "file"}: a public model version's binding and the slim copy's file name, cuneiform.portable.public_release), as (its record for the manifest,
    [(source file, install path)]): a slim copy of the model (cuneiform.reading.slim_word_model) and its meta.json,
    written into STAGE, for BASE/words/, and its pairs' sidecar at the data-root path the meta.json names (the pairs
    are not shipped). A period with no word model of record, or a model whose bytes are not the recorded ones, stops
    (rule 4): only explicit sign-only builds skip this step."""
    from cuneiform import ondisk_files as ODF, reading as Rd, runwords as RW, wordpairs as W
    try:
        e = entry or RW.entry(period)
    except RW.NoWordModel as x:
        raise ReleaseError(str(x)) from None
    model = data_root.joinpath(*Path(e["model"]).parts[1:])               # word model paths are data/...
    meta = Rd.word_model_meta(model)
    if meta["model_sha1"] != e["model_sha1"]:
        raise ReleaseError(f"{model} is SHA-1 {meta['model_sha1'][:10]}, {RW.FILE} records {e['model_sha1'][:10]}")
    pairs = Path(meta["pairs"].replace("\\", "/"))
    if pairs.parts[0] != "data":
        raise ReleaseError(f"{model}: its pairs {meta['pairs']} are not under data/, so the sidecar has no install path")
    side_rel = W.sources_path(Path(*pairs.parts[1:])).as_posix()
    slim = stage / period / str(e.get("file") or model.name)    # a PyTorch file's folder inside is named after it
    slim.parent.mkdir(parents=True, exist_ok=True)
    how = Rd.slim_word_model(model, slim)
    sha = hashlib.sha1(slim.read_bytes()).hexdigest()
    meta_f = slim.with_name(slim.stem + ".meta.json")
    from cuneiform.portable.word_sidecars import stage_word_sidecar
    side = slim.parent / Path(side_rel).name
    digest = stage_word_sidecar(data_root / side_rel, side, meta=meta, pairs=data_root.joinpath(*pairs.parts[1:]))
    # Keep the trained-on warning and its source bindings, never the evaluation split or training arguments. The
    # sidecar goes by its install path under the data root (word_layer.installed_sidecar), not the research pairs path.
    fields = ("kind", "code", "period", "pairs_sha1", "source", "n_texts", "gold_parse", "gold_words")
    public = {**{k: meta[k] for k in fields if k in meta}, "sidecar": side_rel, "sources_ids_sha1": digest}
    ODF.WordModelMeta.write(meta_f, {**public, "model": slim.name, "model_sha1": sha, "slimmed": how})
    files = [(slim, f"{base}/words/{slim.name}"), (meta_f, f"{base}/words/{meta_f.name}"),
             (side, side_rel)]
    rec = {k: e[k] for k in ("model", "model_sha1", "kind", "finding", "since") if k in e}
    return {**rec, "slim_sha1": sha, "slimmed": how}, files


def doubt_for(rec: dict[str, Any], period: str, data_root: Path, runs: Path | None = None,
              *, calibration_run: str | None = None) -> dict[str, Any]:
    """PERIOD's "doubt" entry (the module doc) for the model REC reads it with (data/models/... under DATA_ROOT): the
    rule fitted on CALIBRATION_RUN or the period's validation read of record under RUNS when that read is by
    this model and confidence decoder, else no rule and why. A period whose
    record set has no read of record, or a read with no config.json, stops (rule 4)."""
    from cuneiform import edition as ED, ondisk as OD, recipebehaviour as RB, records as RC, runs as RU
    from cuneiform.recipefile import period_of, resolved
    p = period_of(rec, period)
    ent = resolved(rec, p, "read")
    model = data_root.joinpath(*Path(ent["MODEL"]["value"]).parts[1:])
    sha = hashlib.sha1((model / "face.pt").read_bytes()).hexdigest()
    rs = rec["periods"][p]["record_set"] if calibration_run is None else "selected calibration"
    run = calibration_run or RC.read_of_record(rs)["run"]
    cfg = OD.RunConfig.read(RU.run_dir(run, runs) / "config.json").as_dict()
    if cfg.get("model_sha1") == sha:
        read = read_settings(ent)[0]
        recorded, current = RB.decode_witness_of(cfg), read["decode_witness"]
        if recorded != current:
            return {"rule": None, "why_none": f"{run} used decode_witness {recorded}, this reader uses {current}. "
                                              "The doubt threshold depends on the confidence decoder."}
        identity = RB.calibration_input(cfg)
        lm = data_root.joinpath(*Path(ent["LM_PATH"]["value"]).parts[1:])
        if identity is None or not matches_package(identity, model, lm, read):
            return {"rule": None, "why_none": f"{run} has no matching vocabulary and language model settings "
                                              "for this reader."}
        return {"rule": ED.run_doubt(run, runs).as_dict(), "why_none": None, "inputs": identity}
    return {"rule": None, "why_none": f"this read's model {model.name} (SHA-1 {sha[:10]}) has no val read of record to "
                                      f"fit the rule on ({rs}'s, {run}, is by {Path(str(cfg.get('model'))).name})"}


ONNX_ENGINE, TORCH_ENGINE = "onnx", "torch"       # a manifest's "engine" (the module doc)


@dataclass(frozen=True)
class BuildOptions:
    """A release build's options: COMMIT, the commit it is built from (release.json "commit", I-446); ONNX,
    onnx_gate.py export's folder: the networks' ONNX files ship too, and the release's engine is onnx (the module
    doc)."""
    commit: str | None = None
    onnx: Path | None = None
    sign_only: tuple[str, ...] = ()
    notices: tuple[tuple[Path, str, str], ...] = ()    # (source, role, install) of the notices: every manifest's
    words: Mapping[str, dict[str, Any]] = field(default_factory=dict)   # period -> its word model (word_files' ENTRY)


SIGN_ONLY = "signs only (experimental): no word model or ATF edition. Sign confidence scores are uncalibrated."


def _sign_periods(rec: dict[str, Any], periods: dict[str, dict[str, Any]], opts: BuildOptions) -> set[str]:
    from cuneiform import runwords as RW
    from cuneiform.recipefile import period_of
    sign_only = {period_of(rec, p) for p in opts.sign_only}
    if unused := sign_only - {period_of(rec, p) for p in periods}:
        raise ReleaseError(f"sign-only periods absent from build: {sorted(unused)}")
    for p in sign_only:
        if problem := RW.sign_only_problem(p):
            raise ReleaseError(problem)
    for name, doubt in periods.items():
        if period_of(rec, name) in sign_only and doubt.get("rule") is not None:
            raise ReleaseError(f"{name}: sign-only cannot carry an edition doubt rule")
    return sign_only


NO_OPTIONS = BuildOptions()
def pack_folder(out: Path) -> Path:
    """The PyTorch pack's folder beside the release folder OUT: <OUT>-torch (the module doc)."""
    return Path(out).with_name(Path(out).name + "-" + TORCH_PACK)


def _new_folders(folders: list[Path]) -> None:
    for d in folders:                                  # all checked before any is made
        if d.exists() and any(d.iterdir()):
            raise ReleaseError(f"{d} is not empty: a release folder is written once")
    for d in folders:
        d.mkdir(parents=True, exist_ok=True)


@dataclass
class _Folders:
    """Where a build writes: the release folder OUT and, with the ONNX files, the PyTorch pack's PACK; the files
    stored in each so far (stored name -> SHA-256)."""
    out: Path
    pack: Path | None
    files: dict[str, str]
    pack_files: dict[str, str]

    def place(self, want: list[tuple[Path, str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Copy each (source, role, install) of WANT into the release or, torch-only with a pack, the pack: (the
        release's manifest entries, the pack's)."""
        entries, pentries = [], []
        for src, role, inst in want:
            if self.pack is not None and torch_only(role, inst):
                pentries.append(_add(self.pack_files, self.pack, src, role, inst))
            else:
                entries.append(_add(self.files, self.out, src, role, inst))
        return entries, pentries


def _write_pack_manifest(pack: Path, pindex: dict[str, Any], p: str, pentries: list[dict[str, Any]]) -> dict[str, Any]:
    """PERIOD P's pack manifest in PACK, listed in PINDEX: the release manifest's "packs" record of it."""
    pname = f"pack-{TORCH_PACK}-{p}.json"
    OP.PackManifest.write(pack / pname, {"format": FORMAT, "pack": TORCH_PACK, "version": pindex["version"],
                                         "period": p, "files": pentries})
    pindex["periods"][p] = pname
    pindex["manifests"][pname] = psha = sha256_file(pack / pname)
    return {TORCH_PACK: {"manifest": pname, "sha256": psha, "files": len(pentries),
                         "size": sum(e["size"] for e in pentries)}}


ONNX_DEVIATION = ("engine onnx: the detector, the reader and any word tagger run from their ONNX exports on onnxruntime "
                  "on the processor, with no PyTorch; each export was compared with PyTorch before release "
                  "(gate.json); the device named above applies to --engine torch only, which reads the PyTorch "
                  "weights of the optional PyTorch pack")


def _reader_files(reader: ReaderStage, base: str, data_root: Path, record: dict[str, Any], doubt: dict[str, Any]
                  ) -> tuple[list[tuple[Path, str, str]], dict[str, Any]]:
    try:
        return reader.files(base, data_root, SIGN_LIST, record, doubt)
    except ReaderError as exc:
        raise ReleaseError(str(exc)) from exc


def build(out: Path, version: str, periods: dict[str, dict[str, Any]], data_root: Path, rec: dict[str, Any],
          opts: BuildOptions = NO_OPTIONS) -> dict[str, Any]:
    """Write a release of PERIODS {period: its doubt entry (doubt_for)} into OUT (a new or empty folder) from the
    recipe REC's models of record, with the files under DATA_ROOT, built as OPTS says (BuildOptions); with the ONNX
    files, the torch-only files into the PyTorch pack, pack_folder(OUT) (the module doc). Returns release.json's
    content."""
    from cuneiform import detr_hf as H, recipe as R
    out, commit, onnx = Path(out), opts.commit, opts.onnx
    if not version or any(c in version for c in "/\\ "):
        raise ReleaseError(f"version {version!r}: give a name without spaces or slashes (e.g. 2026-11-30)")
    sign_only = _sign_periods(rec, periods, opts)
    fo = _Folders(out, pack_folder(out) if onnx is not None else None, {}, {})
    _new_folders([d for d in (fo.out, fo.pack) if d is not None])
    built = time.strftime("%Y-%m-%d %H:%M")
    index = {"format": FORMAT, "version": version, "built": built, "commit": commit,
             "recipe_updated": rec.get("updated"), "periods": {}, "manifests": {}}
    pindex = {"format": FORMAT, "pack": TORCH_PACK, "version": version, "built": built, "commit": commit,
              "periods": {}, "manifests": {}}
    det = data_root / H.CKPT_REL
    for name, requested in periods.items():
        p = R.period_of(rec, name)
        ent = R.resolved(rec, p, "read")
        read, record, dev = read_settings(ent, sign_only_period=p if p in sign_only else None)
        base = f"releases/{version}/{p}"
        model = data_root.joinpath(*Path(ent["MODEL"]["value"]).parts[1:])        # recipe paths are data/...
        lm = data_root.joinpath(*Path(ent["LM_PATH"]["value"]).parts[1:])
        onnx_paths: dict[str, str] = {}
        onnx_rec = None
        with tempfile.TemporaryDirectory() as stage:          # the slim word model is staged here: copy inside
            if p in sign_only:
                wm, wentries = {"sign_only": True, "why_none": SIGN_ONLY}, []
                doubt = {"rule": None, "why_none": SIGN_ONLY}
                dev.append(SIGN_ONLY)
            else:
                doubt = requested
                wm, wentries = word_files(p, data_root, base, Path(stage), opts.words.get(p))
            want, doubt = _reader_files(ReaderStage(model, lm, Path(stage), ent["LM_PATH"], read),
                                        base, data_root, record, doubt)
            want.extend(opts.notices)
            want += [(src, "words", inst) for src, inst in wentries]
            if onnx is not None:
                from cuneiform.portable import onnxfiles as OX
                try:
                    oe, onnx_paths, onnx_rec = OX.onnx_entries(Path(onnx), base, model, wentries[0][0] if wentries else None,
                                                               Path(stage))
                except OX.ReleaseError as e:
                    raise ReleaseError(str(e)) from None
                want += [(src, "onnx_gate" if src.name == OX.GATE else "onnx", inst) for src, inst in oe]
            entries, pentries = fo.place(want)
        model_path = share_reader(version, entries + pentries, onnx_paths)
        packs = {"packs": _write_pack_manifest(fo.pack, pindex, p, pentries)} if fo.pack is not None else {}
        man = {"format": FORMAT, "version": version, "period": p, "name": PER.get(p).name,
               "model": Path(ent["MODEL"]["value"]).name, "lm": lm.name, "words": wm,
               "paths": {"model": model_path, "lm": f"{base}/signlm/{lm.name}",
                         **({"words": f"{base}/words/{wentries[0][0].name}"} if wentries else {}),
                         "detector": f"releases/{version}/common/detector/{det.name}", **onnx_paths},
               "engine": ONNX_ENGINE if onnx is not None else TORCH_ENGINE,
               **({"onnx": onnx_rec} if onnx_rec is not None else {}), **packs,
               "doubt": doubt, "read": read, "recipe": record,
               "deviations": dev + ([ONNX_DEVIATION] if onnx is not None else []), "files": entries}
        mname = f"manifest-{p}.json"
        OP.ReleaseManifest.write(out / mname, man)
        index["periods"][p] = mname
        index["manifests"][mname] = sha256_file(out / mname)
    OP.ReleaseIndex.write(out / INDEX, index)
    if fo.pack is not None:
        OP.PackIndex.write(fo.pack / PACK_INDEX, pindex)
    return index


def zip_name(version: str, pack: str | None = None) -> str:
    """The release's zip name, or its PACK's (cuneiform-release-<version>-torch.zip)."""
    return f"cuneiform-release-{version}{'-' + pack if pack else ''}.zip"


def write_zip(out: Path, dst: Path) -> str:
    """The release folder OUT (or a pack's folder) as one zip DST (IDEAS I-383: the file the owner attaches to a
    private GitHub release), its files at the zip's top level, so that the folder a collaborator unzips it into is
    the folder that `cuneiform setup --from` takes. Returns the zip's SHA-256. Written whole or not at all."""
    import zipfile
    out, dst = Path(out), Path(dst)
    if not ((out / INDEX).is_file() or (out / PACK_INDEX).is_file()):
        raise ReleaseError(f"{out} holds no {INDEX} or {PACK_INDEX}: not a release or pack folder")
    try:
        check_zip_paths([out], [dst])
    except ReaderError as exc:
        raise ReleaseError(str(exc)) from exc
    tmp = zip_part(dst)
    with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(out.iterdir()):
            if not f.is_file():
                raise ReleaseError(f"{f}: a release folder holds files only")
            z.write(f, f.name)
    os.replace(tmp, dst)
    return sha256_file(dst)


# ------------------------------------------------------------------------------------------------- fetching

def join_url(base: str, name: str) -> str:
    """BASE (an http(s):// or file:// URL, or a local folder) joined with a file NAME, as a URL."""
    if "://" not in base:
        base = Path(base).resolve().as_uri()
    return base.rstrip("/") + "/" + urllib.parse.quote(name)


def _open(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if url.startswith(("http://", "https://")) and os.environ.get(TOKEN_ENV):
        req.add_header("Authorization", f"Bearer {os.environ[TOKEN_ENV]}")
    try:
        return urllib.request.urlopen(req, timeout=120)
    except OSError as e:          # URLError, HTTPError and a missing file:// all stop here, with the URL
        raise ReleaseError(f"cannot fetch {url}: {e}") from e


def fetch_bytes(url: str) -> bytes:
    with _open(url) as r:
        return r.read()


def download(url: str, dst: Path, sha256: str, size: int) -> bool:
    """DST from URL, checked against SHA256 and SIZE; True when downloaded, False when DST already held it. A partial
    or wrong file is never left at DST."""
    if dst.is_file() and dst.stat().st_size == size and sha256_file(dst) == sha256:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    h, n = hashlib.sha256(), 0
    with _open(url) as r, open(tmp, "wb") as f:
        for b in iter(lambda: r.read(CHUNK), b""):
            h.update(b)
            n += len(b)
            f.write(b)
    if n != size or h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise ReleaseError(f"{url}: got {n} bytes with SHA-256 {h.hexdigest()}, the manifest says {size} bytes, "
                           f"{sha256}")
    os.replace(tmp, dst)
    return True


# ------------------------------------------------------------------------------------------------- installing

def kind_of(url: str) -> str:
    """What URL holds: "release" (release.json) or TORCH_PACK (pack.json, the PyTorch pack). A local folder holding
    neither stops, and names the folder inside it that holds one; a URL is asked for release.json, then pack.json."""
    local = None if "://" in url else Path(url)
    if local is not None and local.is_dir():
        found = [k for k, f in (("release", INDEX), (TORCH_PACK, PACK_INDEX)) if (local / f).is_file()]
        if len(found) == 1:
            return found[0]
        if found:
            raise ReleaseError(f"{local} holds both a release ({INDEX}) and a PyTorch pack ({PACK_INDEX}): unzip each "
                               "zip into a folder of its own, install the release, then the pack")
        inner = [d for d in local.iterdir() if (d / INDEX).is_file() or (d / PACK_INDEX).is_file()]
        hint = f": it is in {inner[0]}, give that folder" if len(inner) == 1 else ""
        raise ReleaseError(f"{local} holds no {INDEX} (a release) or {PACK_INDEX} (a PyTorch pack){hint}")
    try:
        with _open(join_url(url, INDEX)):
            return "release"
    except ReleaseError as e:
        try:
            with _open(join_url(url, PACK_INDEX)):
                return TORCH_PACK
        except ReleaseError:
            raise ReleaseError(f"{e}; nor is there a {PACK_INDEX} (a PyTorch pack)") from None


def read_index(url: str) -> dict[str, Any]:
    if "://" not in url and kind_of(url) != "release":   # a local folder: says where its index is, when inside it
        raise ReleaseError(f"{url} holds a PyTorch pack ({PACK_INDEX}), not a release: install the release first")
    try:
        index = OP.ReleaseIndex.loads(fetch_bytes(join_url(url, INDEX)), join_url(url, INDEX))
    except OB.RecordError as e:          # not JSON, another format, or not a release index's shape
        raise ReleaseError(str(e)) from None
    return index.as_dict()


def _manifest_bytes(url: str, name: str, sha256: str, index_name: str) -> bytes:
    raw = fetch_bytes(join_url(url, name))
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ReleaseError(f"{join_url(url, name)}: SHA-256 differs from {index_name}'s")
    return raw


def _fetch_files(url: str, data: Path, files: list[dict[str, Any]]) -> tuple[int, int]:
    """Every file of FILES (manifest entries) from URL into the data root DATA, checked: (downloaded, kept)."""
    got = sum(download(join_url(url, e["name"]), data.joinpath(*e["install"].split("/")), e["sha256"], e["size"])
              for e in files)
    return got, len(files) - got


def _check_plan(data: Path, installed: dict[str, Any], plan: list[tuple[str, str, bytes, dict[str, Any]]]) -> None:
    try:
        check_install_targets(data, installed, plan)
    except ReaderError as exc:
        raise ReleaseError(str(exc)) from exc


def install(url: str, data: Path, periods: list[str] | None = None,
            log: Callable[[str], object] = print) -> dict[str, Any]:
    """setup: install the release at URL (its periods, or PERIODS) under the data root DATA; returns installed.json.
    A period's PyTorch pack stays installed when the release installed is the pack's version (a setup run again)."""
    index = read_index(url)
    want = list(index["periods"]) if not periods else periods
    unknown = [p for p in want if p not in index["periods"]]
    if unknown:
        raise ReleaseError(f"the release {index['version']} has no period {', '.join(unknown)} "
                           f"(it has {', '.join(index['periods'])})")
    installed = installed_of(data)
    plan = []
    for p in want:
        mname = index["periods"][p]
        raw = _manifest_bytes(url, mname, index["manifests"][mname], INDEX)
        man = OP.ReleaseManifest.loads(raw, join_url(url, mname)).as_dict()
        plan.append((p, mname, raw, man))
    _check_plan(data, installed, plan)
    for p, mname, raw, man in plan:
        got, kept = _fetch_files(url, data, man["files"])
        mdst = data / "releases" / man["version"] / f"{mname}"
        mdst.parent.mkdir(parents=True, exist_ok=True)
        mdst.write_bytes(raw)
        old = installed["periods"].get(p) or {}
        keep = {k: v for k, v in (old.get("packs") or {}).items()      # a pack built with this very manifest
                if v.get("for_manifest_sha256") == index["manifests"][mname]}
        installed["periods"][p] = {"version": man["version"], "manifest": mdst.relative_to(data).as_posix(),
                                   "manifest_sha256": index["manifests"][mname], "from": url,
                                   "installed": time.strftime("%Y-%m-%d %H:%M"), **({"packs": keep} if keep else {})}
        log(f"  {p} ({man['name']}): release {man['version']}, engine {man.get('engine', TORCH_ENGINE)}: {got} files "
            f"downloaded, {kept} already there, every SHA-256 checked"
            + ("; its PyTorch pack stays installed" if keep else "")
            + (f"; the PyTorch pack installed before belongs to release {old.get('version')}: install this release's "
               "pack (`cuneiform setup --from <its folder>`) to read with --engine torch"
               if old.get("packs") and not keep else ""))
    (data / "releases").mkdir(parents=True, exist_ok=True)
    OP.Installed.write(data / "releases" / "installed.json", installed)
    return installed


def install_pack(url: str, data: Path, periods: list[str] | None = None,
                 log: Callable[[str], object] = print) -> dict[str, Any]:
    """setup of a PyTorch pack: install the pack at URL onto the release installed under the data root DATA, for
    PERIODS (default: every period of the pack that is installed). The release must be installed first, and be the
    pack's own: each pack manifest is checked against pack.json and against the SHA-256 the installed release
    manifest names for it; then every file as setup checks them. Returns installed.json."""
    try:
        pidx = OP.PackIndex.loads(fetch_bytes(join_url(url, PACK_INDEX)), join_url(url, PACK_INDEX)).as_dict()
    except OB.RecordError as e:
        raise ReleaseError(str(e)) from None
    installed = installed_of(data)
    have = {p: r.get("base") or r for p, r in installed["periods"].items()}   # a provisional install's base
    if periods:
        unknown = [p for p in periods if p not in pidx["periods"]]
        if unknown:
            raise ReleaseError(f"the PyTorch pack of release {pidx['version']} has no period {', '.join(unknown)} "
                               f"(it has {', '.join(pidx['periods'])})")
        want = list(periods)
    else:
        want = [p for p in pidx["periods"] if p in have]
    missing = [p for p in want if p not in have or have[p]["version"] != pidx["version"]]
    if missing or not want:
        now = ", ".join(f"{p} {have[p]['version']}" for p in missing if p in have) or "none"
        raise ReleaseError(f"this is the PyTorch pack of release {pidx['version']}; install that release first "
                           f"(`cuneiform setup --from <the release's folder>`); installed here, of the periods "
                           f"{', '.join(missing or pidx['periods'])}: {now}")
    plan = []
    for p in want:
        pname = pidx["periods"][p]
        raw = _manifest_bytes(url, pname, pidx["manifests"][pname], PACK_INDEX)
        man = manifest_of(data, p, have[p])
        named = (man.get("packs") or {}).get(TORCH_PACK) or {}
        if named.get("sha256") != pidx["manifests"][pname]:
            raise ReleaseError(f"{join_url(url, pname)} is not the PyTorch pack the installed {p} release "
                               f"{man['version']} was built with (its manifest names "
                               f"{(named.get('sha256') or 'none')[:12]}): use the pack built with that release")
        pman = OP.PackManifest.loads(raw, join_url(url, pname)).as_dict()
        plan.append((p, pname, raw, {**pman, "name": man["name"]}))
    _check_plan(data, installed, plan)
    for p, pname, raw, pman in plan:
        got, kept = _fetch_files(url, data, pman["files"])
        mdst = data / "releases" / pidx["version"] / pname
        mdst.write_bytes(raw)
        entry = {"manifest": mdst.relative_to(data).as_posix(), "manifest_sha256": pidx["manifests"][pname],
                 "for_manifest_sha256": have[p]["manifest_sha256"], "from": url,
                 "installed": time.strftime("%Y-%m-%d %H:%M")}
        rec = installed["periods"][p]
        installed["periods"][p] = {**rec, "packs": {**(rec.get("packs") or {}), TORCH_PACK: entry}}
        log(f"  {p} ({pman['name']}): PyTorch pack of release {pidx['version']}: {got} files downloaded, {kept} "
            "already there, every SHA-256 checked")
    OP.Installed.write(data / "releases" / "installed.json", installed)
    return installed


def installed_of(data: Path) -> dict[str, Any]:
    """The home's installed.json under data root DATA (checked), or no period when nothing is installed."""
    inst = OP.Installed.read_if(data / "releases" / "installed.json")
    return inst.as_dict() if inst is not None else {"periods": {}}


def installed_manifest(data: Path, period: str) -> dict[str, Any]:
    """Check file sizes and the sign vocabulary digest. Setup and `cuneiform setup --verify` hash large files too."""
    inst = installed_of(data)
    if period not in inst["periods"]:
        have = ", ".join(inst["periods"]) or "none"
        raise ReleaseError(f"period {period!r} is not installed (installed: {have}); run `cuneiform setup` first")
    return manifest_of(data, period, inst["periods"][period])


def _checked_files(data: Path, period: str, files: list[dict[str, Any]], what: str) -> None:
    bad = [e["install"] for e in files
           if not (data.joinpath(*e["install"].split("/")).is_file()
                   and data.joinpath(*e["install"].split("/")).stat().st_size == e["size"])]
    if bad:
        raise ReleaseError(f"{len(bad)} files of the {period} {what} are missing or changed ({bad[:3]}); run "
                           "`cuneiform setup` again")


def _checked_bytes(data: Path, rel: str, sha256: str) -> bytes:
    mf = data.joinpath(*rel.split("/"))
    raw = mf.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ReleaseError(f"{mf} changed since setup; run `cuneiform setup` again")
    return raw


def manifest_of(data: Path, period: str, rec: dict[str, Any]) -> dict[str, Any]:
    """The manifest an installed.json entry REC of PERIOD names, checked as installed_manifest says."""
    raw = _checked_bytes(data, rec["manifest"], rec["manifest_sha256"])
    man = OP.ReleaseManifest.loads(raw, rec["manifest"]).as_dict()
    _checked_files(data, period, man["files"], "release")
    for entry in man["files"]:
        if entry["install"].endswith("/vocab.json"):  # even a same-size reorder changes reader class identities
            _checked_bytes(data, entry["install"], entry["sha256"])
    return man


def installed_pack(data: Path, period: str, pack: str = TORCH_PACK) -> dict[str, Any] | None:
    """The installed PACK manifest of PERIOD (its files checked for size, as installed_manifest), or None when the
    pack is not installed."""
    rec = installed_of(data)["periods"].get(period) or {}
    e = (rec.get("packs") or {}).get(pack)
    if e is None:
        return None
    pman = OP.PackManifest.loads(_checked_bytes(data, e["manifest"], e["manifest_sha256"]), e["manifest"]).as_dict()
    _checked_files(data, period, pman["files"], f"{pack} pack")
    return pman


def installed_record(data: Path, period: str) -> dict[str, Any]:
    """installed.json's entry of PERIOD (version, manifest path and SHA-256, the URL it came from, when)."""
    return OP.Installed.read(data / "releases" / "installed.json").as_dict()["periods"][period]


def verify(data: Path) -> list[str]:
    """Every installed file's SHA-256 against its manifest, the packs' too: the problems (empty when all hold)."""
    inst_file = data / "releases" / "installed.json"
    if not inst_file.exists():
        return ["nothing installed"]
    out: list[str] = []
    for p in OP.Installed.read(inst_file).periods:
        try:
            files = installed_manifest(data, p)["files"]
            pman = installed_pack(data, p)
            files = files + (pman["files"] if pman is not None else [])
        except ReleaseError as e:
            out.append(str(e))
            continue
        out += [f"{p}: {e['install']} SHA-256 differs" for e in files
                if sha256_file(data.joinpath(*e["install"].split("/"))) != e["sha256"]]
    return out
