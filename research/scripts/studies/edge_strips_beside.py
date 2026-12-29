"""Edge strips beside a saved crop set that build_crops.py did not cut (IDEAS I-361): the eBL view_select sets of NB.

build_crops.py writes the edge set of every face set it cuts (cuneiform.edges, I-340). NB's val crops are chosen by
view_select.py (the views with the most eBL-detector boxes), which writes no edge set, so a measurement of NB's edges
needs one cut beside those crops. This cuts it exactly as build_crops.py would have, where that is well defined:

  * the views are the view filter's layout views (cuneiform.viewfilter.faces, version v0 as every read runs it; no
    catalogue object type: eBL museum numbers have none), and imaging.edge_strips cuts the strips around the layout's
    obverse (left and right beside it, top above it or below the reverse, bottom below it; I-071's rotations);
  * the strips are kept only where the layout's obverse IS the crop set's obverse: the obverse crop that imaging.crop
    cuts from the layout's obverse box has the saved obverse crop's size, and the two differ by at most MAX_DIFF grey
    levels on average (the saved crop went through one JPEG round trip). Elsewhere (view_select chose another view as
    the obverse, or the photo is one undivided view) every edge is listed absent with the reason, so the reader neither
    reads a strip beside some other face nor scales it by the wrong face's detector boxes (face_infer checks the
    obverse size against the detector file as well).

The face-view guard (edges v2, IDEAS I-366; imaging.face_view) runs against the crop set's own obverse and reverse,
which view_select may have taken from other views than the layout's (BM.39024: its reverse is the view the layout
calls the top edge), so a strip that repeats a face read is absent with the guard's reason.

How the eBL edge views are found, then: on the British Museum composite photos eBL serves (left edge | obverse | right
edge, the bottom edge under the obverse; the same row for the reverse, the top edge under it) the layout rule names the
views around the larger stacked pair, as on a CDLI fatcross; edge_strips takes the side views beside the obverse.

  build FACES_DIR OUT    (PHOTOS=<dir of <pid>.jpg>, required; QUALITY=<jpeg quality>, required)
      writes OUT (a new folder; an existing one stops) with <pid>_edge_<surface>.jpg and edges.json
      (facecrops.EdgeSet; builder names today's EDGES=<version> and VIEW_FILTER=v0, faces_dir FACES_DIR), and prints why
      it has no strips, and the counts.
usage: edge_strips_beside.py build FACES_DIR OUT"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cuneiform import edges as ED, facecrops as FC, imaging as I, viewfilter as VF  # noqa: E402
from cuneiform.settings import edge_versions as EDV  # noqa: E402

VF_VERSION = "v0"      # the view filter every read runs (face_infer's VIEW_FILTER; the edge set's builder must name it)
MAX_DIFF = 6.0         # mean absolute grey difference between the saved obverse crop and the layout obverse's crop


def match_obverse(im: np.ndarray, faces: list[I.Face], saved: Path) -> tuple[bool, str]:
    """(the layout's obverse is the saved obverse crop, why not)."""
    obv = next((f for f in faces if f.name == "obverse"), None)
    if obv is None:
        return False, "the layout found no obverse view"
    a = I.crop(im, obv.box)
    b = I.load(saved)
    if a.shape != b.shape:
        names = [f.name for f in faces if I.crop(im, f.box).shape == b.shape]
        return False, (f"the crop set's obverse ({b.shape[1]}x{b.shape[0]}) is not the layout's obverse "
                       f"({a.shape[1]}x{a.shape[0]})" + (f" but its {names[0]} view" if names else ""))
    d = float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())
    if d > MAX_DIFF:
        return False, f"the layout's obverse has the saved obverse's size but differs by {d:.1f} grey levels"
    return True, ""


def build(faces_dir: str, out: str) -> None:
    if not os.environ.get("PHOTOS", "") or not os.environ.get("QUALITY", ""):
        sys.exit("PHOTOS (the folder of <pid>.jpg) and QUALITY (the JPEG quality) are required")
    photos, quality = Path(os.environ["PHOTOS"]), int(os.environ["QUALITY"])
    o = Path(out)
    if o.exists():
        sys.exit(f"{o} exists: an edge set is never rebuilt in place; choose a new name")
    man = FC.load_manifest(faces_dir)
    pids = sorted(man["tablets"])                 # every tablet of the crop set
    es = FC.EdgeSet(o, f"scripts/studies/edge_strips_beside.py {Path(faces_dir).as_posix()} (PHOTOS={photos.as_posix()}, "
                       f"{VF.ENV}={VF_VERSION}, {ED.builder_tag(EDV.VERSIONS[-1])})", faces_dir, quality=quality)
    why_none, ns, per = Counter(), 0, Counter()
    for p in pids:
        ph = photos / f"{p}.jpg"
        if not ph.exists():
            sys.exit(f"{ph} missing")
        im = I.load(ph)
        faces = VF.faces(im, None, version=VF_VERSION).faces
        present, _absent = FC.faces_of(man, faces_dir, p)
        sha = hashlib.sha1(ph.read_bytes()).hexdigest()
        if "obverse" not in present:
            ok, why = False, "the crop set has no obverse for this tablet"
        else:
            ok, why = match_obverse(im, faces, present["obverse"])
        if not ok:
            es.add(p, {}, dict.fromkeys(I.EDGE_SURFACES, f"not cut (I-361): {why}"), None, photo_sha1=sha)
            why_none[why.split(" (")[0]] += 1
            print(f"{p}: no strips: {why}", flush=True)
            continue
        obv = next(f for f in faces if f.name == "obverse")
        h, w = I.crop(im, obv.box).shape[:2]
        read = {k: I.load(v) for k, v in present.items() if k in ("obverse", "reverse")}
        strips, absent = I.edge_strips(im, faces, read)      # the face-view guard against the crops read (I-366)
        per.update(strips.keys())
        ns += es.add(p, strips, absent, (w, h), photo_sha1=sha)
    es.save()
    print(f"{o}: {len(pids)} tablets, {ns} strips ({', '.join(f'{s} {per[s]}' for s in I.EDGE_SURFACES)}); "
          f"{sum(why_none.values())} tablets without strips: {dict(why_none)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("faces_dir")
    b.add_argument("out")
    a = ap.parse_args(argv)
    build(a.faces_dir, a.out)


if __name__ == "__main__":
    main()
