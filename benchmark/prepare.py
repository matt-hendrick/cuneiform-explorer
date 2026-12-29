"""Prepare benchmark photographs and scholarly reference editions in a private folder."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "score.pyz")]
import check_photos  # noqa: E402
import extract_atf  # noqa: E402
import prepare_references as refs  # noqa: E402
from metrics.atf import ebl_to_cdli  # noqa: E402
from providers import Client  # noqa: E402
from read_verified import rows  # noqa: E402

STARTER = {"P020486", "P116040", "P382409"}
FIELDS = ["tablet_id", "code", "scored", "e24_extra_envelope", "status", "verified_path"]


def obtain(path, client, url, limit):
    if path.is_file():
        return path
    if not client:
        raise ValueError(f"missing {path.parent.name}/{path.name}")
    payload = client.get(url, limit)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("xb") as f:
        f.write(payload)
    return path


def picture(pid, lead):
    if lead["photo_provider"] == "CDLI":
        return lead["cdli_photo_lead"] or f"https://cdli.earth/dl/photo/{pid}.jpg"
    if lead["photo_provider"] != "eBL":
        raise ValueError("unknown photo source")
    return lead["photo_page"].replace("/fragmentarium/", "/api/fragments/") + "/photo"


def verified_photo(path, digest, code, out):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() == digest:
            return "exact", path
    if not code:
        raise ValueError("envelope hash mismatch")
    try:
        import cv2
        from PIL import Image
    except ImportError as exc:
        raise ValueError("different photo bytes, install OpenCV, NumPy and Pillow to try rebuilding") from exc
    cv2.setNumThreads(1)
    for convert in ([check_photos.rebuild, check_photos.rebuild_ur3] if code == "ur3" else [check_photos.rebuild]):
        try:
            raw = convert(path)
        except (OSError, ValueError, cv2.error, Image.DecompressionBombError):
            continue
        if hashlib.sha256(raw).hexdigest() == digest:
            target = out / "rebuilt" / (digest + ".jpg")
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(raw)
            return "rebuilt", target
    raise ValueError("photo hash mismatch")


def archived_cdli(pid, obj, url):
    if isinstance(obj, list) and len(obj) == 1:
        obj = obj[0]
    revision = url.rsplit("/", 1)[-1].removesuffix(".json")
    if (isinstance(obj, dict) and str(obj.get("artifact_id")) == str(int(pid[1:]))
            and str(obj.get("id")) == revision and isinstance(obj.get("atf"), str)):
        return obj["atf"]
    raise ValueError("wrong CDLI inscription, use the listed revision or the 2022 dump")


def edition(pid, lead, url, cache, client, archive, digest):
    local = cache / "editions" / (pid + ".atf")
    if local.is_file():
        raw, source = local.read_text(encoding="utf-8"), "local ATF"
    elif pid in archive:
        raw, source = archive[pid].decode("utf-8"), "archive"
    elif not url:
        raise ValueError("needs the CDLI 2022 dump or matching ATF")
    else:
        reply = obtain(cache / "responses" / (pid + ".json"), client, url, 16 * 1024 * 1024)
        data = json.loads(reply.read_bytes())
        source = "JSON"
        if lead["edition_source"] == "CDLI 2022":
            raw = archived_cdli(lead["edition_id"], data, url)
        else:
            raw = extract_atf.extract(pid, data, HERE / "reference_leads.csv").decode("utf-8")
    text = refs.checked(raw, lead["source_atf_sha256"], pid, "source")
    if lead["edition_source"] == "eBL":
        text = ebl_to_cdli(text, version="v1")
    text = refs.checked(text, digest, pid, "conversion")
    return {"pid": pid, "period": lead["code"], "atf": text}, source


def select(roster, starter, periods):
    codes = {r["code"] for r in roster.values()}
    if periods and set(periods) - codes:
        raise ValueError("Choose period codes from " + ", ".join(sorted(codes)))
    if starter and not STARTER <= roster.keys():
        raise ValueError("incomplete starter roster")
    if starter:
        return STARTER
    return {pid for pid, row in roster.items() if not periods or row["code"] in periods}


def prepare(args):
    roster = rows(HERE / "tablets.csv")
    selected = select(roster, args.starter, args.period)
    photos, extras = rows(HERE / "photo_leads.csv"), rows(HERE / "envelope_photos.csv")
    leads = {r["tablet_id"]: r for r in refs.records("reference_leads.csv", refs.SOURCES)}
    targets = {r["tablet_id"]: r["reference_sha256"] for r in refs.records("reference_hashes.csv", refs.REFERENCES)}
    replies = rows(HERE / "response_files.csv")
    replies.update(rows(HERE / "cdli_revisions.csv"))
    archive = {}
    if args.cdli_dump:
        from extract_dump import verified_records

        archive.update(verified_records(args.cdli_dump))
    if args.ebl_archive:
        from extract_ebl import verified

        archive.update(verified(args.ebl_archive))
    out, cache = args.out.resolve(), args.cache.resolve()
    if cache == out or cache.is_relative_to(out):
        raise ValueError("Use a separate cache and a new output directory")
    out.mkdir(mode=0o700, parents=True)
    client = Client() if args.fetch else None
    items = []
    with (out / "inventory.csv").open("x", encoding="utf-8", newline="") as f, (
        out / "report.csv"
    ).open("x", encoding="utf-8", newline="") as g:
        inventory = csv.writer(f)
        inventory.writerow(FIELDS)
        report = csv.writer(g)
        report.writerow(["tablet_id", "code", "ready", "photo", "envelope", "edition",
                         "photo_url", "envelope_url", "edition_url"])
        for pid, row in roster.items():
            if pid not in selected:
                inventory.writerow([pid, row["code"], row["scored"], row["e24_extra_envelope"], "missing", ""])
                continue
            code, lead = row["code"], leads[pid]
            image_url = picture(pid, photos[pid])
            extra_url = extras[pid]["photo_lead"] if row["e24_extra_envelope"] == "yes" else ""
            url = replies[pid]["url"] if pid in replies else ""
            ready, envelope = True, ""
            if client:
                print(f"{pid} ({code})", flush=True)
            try:
                raw = obtain(cache / "photos" / (pid + ".jpg"), client, image_url, 128 * 1024 * 1024)
                photo, path = verified_photo(raw, row["input_sha256"], code, out)
            except (OSError, ValueError) as exc:
                ready, photo = False, str(exc)
            if extra_url:
                try:
                    extra = obtain(cache / "photos" / (pid + "_e.jpg"), client, extra_url, 128 * 1024 * 1024)
                    envelope, _ = verified_photo(extra, extras[pid]["input_sha256"], None, out)
                except (OSError, ValueError) as exc:
                    ready, envelope = False, str(exc)
            try:
                item, source = edition(pid, lead, url, cache, client, archive, targets[pid])
            except (OSError, ValueError, KeyError) as exc:
                ready, source = False, str(exc)
            if ready:
                items.append(item)
            report.writerow([pid, code, "yes" if ready else "no", photo, envelope, source, image_url, extra_url, url])
            g.flush()
            inventory.writerow([pid, code, row["scored"], row["e24_extra_envelope"],
                                photo if ready else "missing", str(path) if ready else ""])
    if items:
        packet = {"task": "cuneiform-reader-v1", "items": items}
        (out / "references.json").write_text(json.dumps(packet, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)}/{len(selected)} ready. See {out / 'report.csv'}. Keep inputs and references private.")
    return int(len(items) != len(selected))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--starter", action="store_true", help="three fixed CDLI examples")
    group.add_argument("--period", action="append", help="code from tablets.csv, repeat for multiple periods")
    group.add_argument("--all", action="store_true", help="all ten periods")
    p.add_argument("--cache", type=Path, required=True, help="private source folder")
    p.add_argument("--out", type=Path, required=True, help="new private result folder")
    p.add_argument("--cdli-dump", type=Path, help="local 2022 cdliatf_unblocked.atf")
    p.add_argument("--ebl-archive", type=Path, help="local 2023 fragments.json")
    p.add_argument("--fetch", action="store_true", help="request missing public files from CDLI and eBL")
    try:
        return prepare(p.parse_args())
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
