"""`cuneiform setup --provisional MODEL_DIR|face_epN.pt --period P --label L` (IDEAS I-518; an explicit rule-4
exception): a finished epoch of a model still training, installed in place of a release's reader for information only.
What such a read is, and the tools that refuse it, is cuneiform.provisional."""
from __future__ import annotations

import hashlib
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform import epochfiles as EF, ondisk_portable as OP

from . import release as RL

if TYPE_CHECKING:
    from collections.abc import Callable

LABEL_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"


def epoch_file_of(src: Path) -> tuple[Path, int]:
    """(the finished-epoch file, its epoch) that SRC names: a face_ep<N>.pt file, or a model folder, whose latest
    face_ep<N>.pt is taken (the caller says which). train_face.py writes these whole (save_atomic) once an epoch
    ends; face.pt (the file training may be writing, or a finished model's) is refused: a finished model is
    installed through a release, a model in training only through its finished epochs."""
    src = Path(src)
    if src.is_dir():
        eps = EF.kept_epoch_files(src)
        if not eps:
            raise RL.ReleaseError(f"{src} holds no face_ep<N>.pt (a finished epoch's weights): nothing provisional to "
                               "install")
        return eps[max(eps)], max(eps)
    num = src.name.removeprefix("face_ep").removesuffix(".pt")
    if not (src.name.startswith("face_ep") and src.suffix == ".pt" and num.isdigit()):
        raise RL.ReleaseError(f"{src}: give a finished epoch's file face_ep<N>.pt or its model folder (never face.pt, "
                           "which training may be writing)")
    if not src.is_file():
        raise RL.ReleaseError(f"{src} not found")
    return src, int(num)


def install_provisional(data: Path, period: str, src: Path, label: str, log: Callable[[str], object] = print) -> dict[str, Any]:
    """`cuneiform setup --provisional SRC --period P --label L` (IDEAS I-518; an explicit rule-4 exception): read
    PERIOD with a provisional checkpoint, a finished epoch of a model still training, in place of the installed
    release's reader. The installed release of PERIOD (or the base of an earlier provisional install) stays the base:
    its LM, word model, detector and settings; the read runs on the torch engine, so it needs the release's PyTorch
    pack when the release has one. The epoch's weights (as face.pt) and the model folder's
    vocab.json (arch.json and meta.json when present) are copied under releases/<version>/<period>-provisional-<label>/
    model/, and a manifest of version <version>+provisional-<label> records them under "provisional" (the label, the
    model, the epoch, the source, the weights' SHA-256) and no doubt rule (the release's was fitted on its own reader's
    reads; the editions get no '?', the header says why). installed.json's entry says provisional too; every read with it
    stamps its portable.json, the viewer marks its runs, and the compare and decide tools refuse them
    (cuneiform.provisional). A plain `cuneiform setup` of PERIOD puts the release back.
    Returns installed.json."""
    if not label or any(c not in LABEL_CHARS for c in label):
        raise RL.ReleaseError(f"--label {label!r}: letters, digits and . _ - only (it names the install)")
    face, epoch = epoch_file_of(src)
    mdir = face.parent
    if not (mdir / "vocab.json").is_file():
        raise RL.ReleaseError(f"{mdir / 'vocab.json'} missing: the reader needs the model's vocabulary")
    inst_file = data / "releases" / "installed.json"
    installed = RL.installed_of(data)
    if period not in installed["periods"]:
        raise RL.ReleaseError(f"period {period!r} is not installed: `cuneiform setup --period {period}` installs the "
                           "release a provisional checkpoint reads with")
    base_rec = installed["periods"][period].get("base") or installed["periods"][period]
    base = RL.manifest_of(data, period, base_rec)
    folder = f"releases/{base['version']}/{period}-provisional-{label}/model"
    entries = []
    for name, f in (("face.pt", face), *((n, mdir / n) for n in ("vocab.json", "arch.json", "meta.json"))):
        if not f.is_file():
            continue                                   # arch.json, meta.json: absent in older or unfinished models
        dst = data.joinpath(*folder.split("/"), name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(f, tmp)
        tmp.replace(dst)
        entries.append({"role": "reader", "name": name, "sha256": RL.sha256_file(dst), "size": dst.stat().st_size,
                        "install": f"{folder}/{name}"})
    prov = {"label": label, "model": mdir.name, "epoch": epoch, "source": str(face),
            "face_sha256": entries[0]["sha256"], "base_version": base["version"],
            "installed": time.strftime("%Y-%m-%d %H:%M"),
            "rule": ("explicit rule-4 exception (IDEAS I-518): a finished epoch of a model still training, read for "
                     "information only; the compare and decide tools refuse its runs")}
    # the epoch's weights are PyTorch's: the read runs on the torch engine (with a release's PyTorch pack, I-586), never
    # the release's ONNX export of its own reader
    paths = {k: v for k, v in base["paths"].items() if not k.startswith("onnx_")}
    man = {**{k: v for k, v in base.items() if k != "onnx"}, "version": f"{base['version']}+provisional-{label}",
           "engine": RL.TORCH_ENGINE,
           "model": f"{mdir.name} epoch {epoch} (PROVISIONAL {label})", "paths": {**paths, "model": folder},
           "provisional": prov, "files": entries + [e for e in base["files"] if e["role"] != "reader"],
           "doubt": {"rule": None, "why_none": f"the reader is {mdir.name} epoch {epoch} (provisional), and the "
                                               f"release's doubt rule was fitted on reads by {base['model']}"},
           "deviations": [*(d for d in base["deviations"] if not d.startswith("engine onnx")), (f"PROVISIONAL: the reader is {mdir.name} epoch {epoch} ({face}), "
                                                         f"not the release's {base['model']}: information only")]}
    raw = OP.ReleaseManifest.dumps(man).encode("utf-8")       # its bytes, as hashed (UTF-8, no CR)
    mdst = data / "releases" / base["version"] / f"manifest-{period}-provisional-{label}.json"
    mdst.write_bytes(raw)
    installed["periods"][period] = {"version": man["version"], "manifest": mdst.relative_to(data).as_posix(),
                                    "manifest_sha256": hashlib.sha256(raw).hexdigest(), "from": str(face),
                                    "installed": prov["installed"], "provisional": prov, "base": base_rec,
                                    **({"packs": packs} if (packs := installed["periods"][period].get("packs")) else {})}
    OP.Installed.write(inst_file, installed)
    log(f"  {period}: PROVISIONAL {label}: {mdir.name} epoch {epoch} ({face}) in place of {base['model']}, on release "
        f"{base['version']}; `cuneiform setup --period {period}` puts the release back")
    return installed
