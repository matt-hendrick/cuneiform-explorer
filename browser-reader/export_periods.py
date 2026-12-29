"""Prepare the browser's sign reader from the Cuneiform Reader 1.0 ONNX archive.

Usage: python export_periods.py cuneiform-release-1.0.zip output-directory
Python 3.11 or later. Files in the destination must be absent or identical.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

# Pins release.json, which pins the per-period manifests and their asset hashes.
# Updating the Reader requires reviewing the browser's preprocessing and decoder.
RELEASE_SHA256 = "62046dec01c91159e1ebf6e54f3755178b69df0f8c6f30e94df7b6c97a8e7dce"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest(archive: zipfile.ZipFile, key: str, sha256: str) -> dict:
    if archive.getinfo(key).file_size > 1_000_000:
        raise ValueError(f"Oversized manifest {key}")
    contents = archive.read(key)
    if hashlib.sha256(contents).hexdigest() != sha256:
        raise ValueError(f"Unexpected {key}. Use the Reader 1.0 ONNX model archive.")
    return json.loads(contents)


def prepare(archive: zipfile.ZipFile, folder: Path) -> None:
    release = read_manifest(archive, "release.json", RELEASE_SHA256)
    periods = {}
    shared = {}
    sources = {}
    for code, key in release["periods"].items():
        manifest = read_manifest(archive, key, release["manifests"][key])
        paths = manifest["paths"]
        files = {entry["install"]: entry for entry in manifest["files"]}
        for name, location in {
            "det.onnx": paths["onnx_detector"],
            "face.onnx": paths["onnx_reader"],
            "vocab.json": paths["model"] + "/vocab.json",
            "NOTICE.md": "releases/1.0/NOTICE.md",
            "NOTICES.json": "releases/1.0/NOTICES.json",
        }.items():
            entry = files[location]
            if sources.setdefault(name, entry) != entry:
                raise ValueError(f"{code} does not use the same {name} as the other periods")
            if entry["role"] != "notice":
                shared[name] = {"sha256": entry["sha256"], "bytes": entry["size"]}
        lm = files[paths["lm"]]
        file = f"{code}.pkl"
        sources[file] = lm
        env = manifest["read"]["env"]
        periods[code] = {
            "name": manifest["name"],
            "file": file,
            "sha256": lm["sha256"],
            "bytes": lm["size"],
            "settings": {
                "alpha": float(env["LM_ALPHA"]),
                "beta": float(env["LM_BETA"]),
                "blankPenalty": float(env["LM_BLANK"]),
            },
            "experimental": code == "ed3",
        }

    for name, entry in sources.items():
        if archive.getinfo(entry["name"]).file_size != entry["size"]:
            raise ValueError(f"Unexpected size for {name}")
        with archive.open(entry["name"]) as stream, (folder / name).open("xb") as dest:
            shutil.copyfileobj(stream, dest)
        if digest(folder / name) != entry["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")

    config = {"version": release["version"], "periods": periods, "shared": shared}
    (folder / "periods.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


def export_models(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        folder = Path(temp)
        with zipfile.ZipFile(source) as archive:
            prepare(archive, folder)
        for path in folder.iterdir():
            target = destination / path.name
            if target.exists() and digest(target) != digest(path):
                raise ValueError(f"Another version of {target} already exists. Choose a fresh folder.")
        for path in folder.iterdir():
            target = destination / path.name
            if not target.exists():
                path.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_models(args.archive, args.output)
