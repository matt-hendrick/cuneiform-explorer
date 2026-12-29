"""Match a local photo folder to tablets.csv by SHA-256. No network access."""
import argparse
import csv
import hashlib
import io
import re
import sys
from collections import Counter
from pathlib import Path


def rebuild(path):
    import cv2
    import numpy as np
    from PIL import Image

    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        longest = max(image.size)
    mode = cv2.IMREAD_COLOR
    for divisor in (8, 4, 2):
        if longest // divisor >= 2400:
            mode = getattr(cv2, f"IMREAD_REDUCED_COLOR_{divisor}")
            break
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), mode)
    if image is None:
        raise ValueError("unreadable photograph")
    scale = 2400 / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("cannot encode JPEG")
    return data.tobytes()


def rebuild_ur3(path):
    """CDLI Ur III working copies used Pillow draft decoding and Lanczos resizing."""
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        scale = 2400 / max(image.size)
        if scale < 1:
            image.draft("RGB", tuple(max(1, int(d * scale) + 1) for d in image.size))
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        scale = 2400 / max(rgb.size)
        if scale < 1:
            size = tuple(max(1, round(d * scale)) for d in rgb.size)
            rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        result = io.BytesIO()
        rgb.save(result, "JPEG", quality=92)
        return result.getvalue()


def images(folder):
    for entry in sorted(folder.iterdir()):
        if entry.is_symlink() or entry.is_junction():
            continue
        if entry.is_dir():
            yield from images(entry)
        elif entry.is_file() and entry.suffix.lower() in {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".webp"}:
            yield entry


def match(roster, photos, report, copies):
    with roster.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {r["input_sha256"]: r["tablet_id"] for r in rows}
    names = {pid.casefold(): pid for pid in expected.values()}
    if not rows or len(rows) != len(expected) or len(names) != len(rows):
        raise ValueError("empty roster or repeated ID or checksum")
    if not all(re.fullmatch("[a-f0-9]{64}", key) for key in expected):
        raise ValueError("invalid input_sha256")
    files = list(images(photos))
    if report.exists():
        raise FileExistsError(report)
    if copies:
        import cv2
        from PIL import Image

        cv2.setNumThreads(1)
        copies.mkdir()
    found, different, pending = {}, set(), []
    for path in files:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        named = names.get(path.stem.casefold())
        if named and named != expected.get(digest):
            different.add(named)
        if digest in expected:
            found.setdefault(expected[digest], ("exact", path))
        elif copies:
            pending.append(path)
    missing_ur3 = {r["tablet_id"] for r in rows if r["code"] == "ur3"} - found.keys()
    for path in pending:
        if len(found) == len(rows):
            break
        try:
            data = rebuild(path)
            if missing_ur3 and hashlib.sha256(data).hexdigest() not in expected:
                data = rebuild_ur3(path)
        except (OSError, ValueError, cv2.error, Image.DecompressionBombError) as exc:
            print(f"Cannot convert {path}: {exc}", file=sys.stderr)
            continue
        digest = hashlib.sha256(data).hexdigest()
        pid = expected.get(digest)
        if pid and pid not in found:
            target = copies / (digest + ".jpg")
            with target.open("xb") as f:
                f.write(data)
            found[pid] = ("rebuilt", target)
            missing_ur3.discard(pid)
    counts = Counter()
    with report.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tablet_id", "code", "scored", "e24_extra_envelope", "status", "verified_path"])
        for row in rows:
            pid = row["tablet_id"]
            status, path = found.get(pid, ("different" if pid in different else "missing", None))
            counts[status] += 1
            writer.writerow([pid, row["code"], row["scored"], row["e24_extra_envelope"], status,
                             str(path.absolute()) if path else ""])
    print(f"{len(files)} files checked. {len(found)}/{len(rows)} primary photos verified. {dict(counts)}")
    return int(len(found) != len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="folder to search recursively")
    parser.add_argument("report", type=Path, help="new CSV for local use")
    parser.add_argument("--rebuild", type=Path, help="new folder for verified JPEG conversions")
    args = parser.parse_args()
    try:
        return match(Path(__file__).with_name("tablets.csv"), args.photos, args.report, args.rebuild)
    except (ImportError, ValueError, OSError, KeyError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
