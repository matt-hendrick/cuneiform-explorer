"""I-472 long-band provenance for the paired pilot's projected training indices.

uv run python scripts/studies/i472_bands.py DATA          checks the six indices and reports missing records
uv run python scripts/studies/i472_bands.py DATA --apply  adds only missing drops.json after all six pass

The paired export projects out the band field. The same two index hashes were verified for seeds 79-81.
Of 95,392 original rows 3,268 retain a band from i541_stage.relabel (all 23 source sets used v1).
Of 19,955 added rows 596 are bands from i541_crops.render via build_face_dataset.samples (v1).
Both sets were matched by crop SHA-256 to the manifests pinned by i472_profile.material.
"""
import argparse
import hashlib
from pathlib import Path

from cuneiform.ondisk_files import FaceSetDrops

INDEX_SHA256 = {
    "original": "01653513d07bf3a88f3333507cb1a8d53ccd6612319bd26571d4f0fa8e57814f",
    "added": "44c7881744e7e15caa89dbbedafb80b8725820a74994b20d1287739ab1f78661",
}


def record(directory: Path, *, apply: bool) -> bool:
    """True if this index needs a record. Never replace an existing record."""
    with (directory / "index.jsonl").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != INDEX_SHA256[directory.name]:
        raise ValueError(f"{directory}: unexpected I-472 training index SHA-256")
    expected = {"pipeline": {"behaviour": {"long_bands": "v1"}},
                "derived_from": {"partition": directory.name, "index_sha256": digest}}
    path = directory / FaceSetDrops.NAME
    old = FaceSetDrops.read_if(path)
    if old is not None:
        if old.as_dict() != expected:
            raise ValueError(f"{path}: conflicting I-472 band provenance")
        return False
    if apply:
        FaceSetDrops.write(path, expected)
    return True


def backfill(data: Path, *, apply: bool) -> int:
    """Check the complete historical set before writing. No model, image or evaluation files are needed."""
    missing = []
    for seed in (79, 80, 81):
        for part in INDEX_SHA256:
            directory = data / f"derived/i472_pair_s{seed}/indices" / part
            if record(directory, apply=False):
                missing.append(directory)
    if apply:
        for directory in missing:
            record(directory, apply=True)
    return len(missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--apply", action="store_true", help="write missing provenance after verification")
    args = parser.parse_args()
    count = backfill(args.data, apply=args.apply)
    print(f"{count} I-472 band records {'written' if args.apply else 'missing (check only)'}")
