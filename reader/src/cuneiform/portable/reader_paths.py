"""Reader identity and shared installation paths for reader payloads in a portable release."""
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cuneiform import ondisk_base as OB, ondisk_portable as OP


MODEL_FILES = ("face.pt", "vocab.json", "meta.json", "arch.json")   # arch.json is absent from older models


class ReaderError(Exception):
    pass


def zip_part(dst: Path) -> Path:
    return dst.with_name(dst.name + ".part")


def check_zip_paths(folders: list[Path], zips: list[Path]) -> None:
    """Neither archive nor its temporary file may enter a folder we zip or overwrite another output."""
    roots = [folder.resolve() for folder in folders]
    seen: set[Path] = set()
    for dst in zips:
        for path in (dst, zip_part(dst)):
            target = path.resolve()
            if any(target.is_relative_to(root) for root in roots):
                raise ReaderError(f"{path}: write zips outside the release and pack folders")
            if target in seen:
                raise ReaderError(f"{path}: choose distinct release and pack zip paths")
            if path.exists() or path.is_symlink():
                raise ReaderError(f"{path} exists: a release zip is written once")
            seen.add(target)


def _installed_files(path: Path, digest: str, *, pack: bool) -> list[OP.ManifestFile]:
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ReaderError(f"{path} changed since setup")
        record = OP.PackManifest if pack else OP.ReleaseManifest
        return record.loads(raw, str(path)).files
    except (OSError, OB.RecordError, ReaderError) as exc:
        raise ReaderError(f"Cannot check {path}. Reinstall its original release or use a separate --home folder.") from exc


def _active_manifests(installed: dict[str, Any], pack_versions: set[str]) -> Iterator[tuple[dict[str, Any], bool]]:
    for period in installed["periods"].values():
        base = period.get("base") or period
        yield base, False
        if base["version"] in pack_versions:
            for pack in (period.get("packs") or {}).values():
                yield pack, True


def check_install_targets(data: Path, installed: dict[str, Any],
                          plan: list[tuple[str, str, bytes, dict[str, Any]]]) -> None:
    """Check shared destinations before writing any files. Until installed.json commits, even a
    period being replaced still needs its old files if a later download fails."""
    targets: dict[Path, str] = {}

    def reserve(path: Path, digest: str) -> None:
        if targets.setdefault(path, digest) != digest:
            raise ReaderError(f"Conflicting files at {path}. Use a separate --home folder for this release "
                              "when running setup, read and viewer.")

    for _, name, raw, man in plan:
        reserve(Path("releases") / man["version"] / name, hashlib.sha256(raw).hexdigest())
        for entry in man["files"]:
            reserve(Path(entry["install"]), entry["sha256"])

    # Pack files are versioned. A lightweight base omits them and can still be repaired
    # even if the optional pack manifest is missing.
    pack_versions = {man["version"] for _, _, _, man in plan if not man.get("packs")}
    for rec, pack in _active_manifests(installed, pack_versions):
        path = Path(rec["manifest"])
        if path in targets:
            # Reinstalling the identical manifest can repair a lost or corrupt local copy.
            reserve(path, rec["manifest_sha256"])
            continue
        for item in _installed_files(data / path, rec["manifest_sha256"], pack=pack):
            if Path(item.install) in targets:
                reserve(Path(item.install), item.sha256)


def matches_package(identity: dict[str, Any], model: Path, lm: Path, read: dict[str, Any]) -> bool:
    """Compare with the original calibration inputs and the settings actually passed to the reader."""
    from cuneiform import unread
    return identity == {
        "model_sha1": hashlib.sha1((model / "face.pt").read_bytes()).hexdigest(),
        "weights_vocab_sha1": unread.reader_sha1(model),
        "decoding": "beam + sign LM", "decode_witness": read["decode_witness"],
        "lm_sha1": hashlib.sha1(lm.read_bytes()).hexdigest(),
        **{k: float(read["env"]["LM_" + k.upper()]) for k in ("alpha", "beta", "blank")},
    }


def share_reader(version: str, files: list[dict[str, Any]], onnx_paths: dict[str, str]) -> str:
    """Set shared installation paths from the staged digests before writing either manifest.
    Include the optional pack's weights in the directory identity even on a light install.
    The ONNX graph is a single file, so different exports cannot overwrite one another."""
    common = f"releases/{version}/common"
    reader = {e["install"].rsplit("/", 1)[-1]: e for e in files if e["role"] == "reader"}
    group = hashlib.sha256()
    for name, entry in sorted(reader.items()):
        group.update(f"{name}:{entry['sha256']}\n".encode())
    model = f"{common}/readers/{group.hexdigest()}"
    for name, entry in reader.items():
        entry["install"] = f"{model}/{name}"
    if "onnx_reader" in onnx_paths:
        graph = next(e for e in files if e["install"] == onnx_paths["onnx_reader"])
        graph["install"] = onnx_paths["onnx_reader"] = f"{common}/onnx/{graph['sha256']}.onnx"
    return model


def _inference_lm(source: Path, stage: Path) -> Path:
    """Only the fields SignLM.lp reads. The n-grams themselves may contain short training sequences."""
    from cuneiform.reader import decode
    trained = decode.load_lm(source)
    if type(trained) is not decode.SignLM or getattr(trained, "cross_line", False):
        raise ReaderError(f"{source}: unsupported portable sign language model")
    slim = decode.SignLM(trained.n)
    slim.ng, slim.V, slim.total = trained.ng, trained.V, trained.total
    dest = stage / source.name
    slim.save(dest)
    return dest


def stage_lm(lm: Path, stage: Path, entry: dict[str, Any], record: dict[str, Any],
             doubt: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Bind a previously checked calibration to the staged inference bytes."""
    source_sha = hashlib.sha1(lm.read_bytes()).hexdigest()
    if "sha1" in entry and source_sha != entry["sha1"]:
        raise ReaderError(f"{lm}: SHA-1 differs from the recipe's ({entry['sha1']})")
    slim_lm = _inference_lm(lm, stage)
    if hashlib.sha1(lm.read_bytes()).hexdigest() != source_sha:
        raise ReaderError(f"{lm}: language model changed while staging")
    record["LM_PATH"]["source_sha1"] = source_sha
    if doubt.get("rule") is not None:
        sha = hashlib.sha1(slim_lm.read_bytes()).hexdigest()
        doubt = {**doubt, "inputs": {**doubt["inputs"], "lm_sha1": sha}}
    return slim_lm, doubt


@dataclass(frozen=True)
class ReaderStage:
    """Private source files, staging directory and validated decoder settings."""
    model: Path
    lm: Path
    stage: Path
    entry: dict[str, Any]
    read: dict[str, Any]

    def files(self, base: str, data_root: Path, sign_list: str, record: dict[str, Any],
              doubt: dict[str, Any]) -> tuple[list[tuple[Path, str, str]], dict[str, Any]]:
        from cuneiform import detr_hf as H, ondisk
        if doubt.get("rule") is not None and not matches_package(doubt.get("inputs", {}), self.model, self.lm, self.read):
            raise ReaderError(f"{self.model.name}: the doubt rule does not match the packaged reader and language model")
        # Both engines consult only the label prior. Never hide an unsupported reader.
        if ondisk.ModelMeta.read(self.model / "meta.json").as_dict().get("ctc_prior") is not None:
            raise ReaderError(f"{self.model}: unsupported ctc_prior")
        (self.stage / "meta.json").write_bytes(b"{}\n")
        slim, bound = stage_lm(self.lm, self.stage, self.entry, record, doubt)
        files = [((self.stage if f == "meta.json" else self.model) / f, "reader", f"{base}/model/{f}")
                 for f in MODEL_FILES if f != "arch.json" or (self.model / f).exists()]
        det = data_root / H.CKPT_REL
        files.extend([(slim, "sign_lm", f"{base}/signlm/{slim.name}"),
                      (det, "detector", f"{base.rsplit('/', 1)[0]}/common/detector/{det.name}"),
                      (data_root / sign_list, "sign_list", sign_list)])
        return files, bound
