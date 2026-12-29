"""I-686. Complete the live q95 NA, NB and OB validation detector inputs.

The model-independent preparation froze 136, 141 and 197 eligible validation
photos and cut layout faces through the portable q95 encoder. Ur III, MB
and envelopes are complete. Expect 555 missing 1x detections (~111 s plus
sparse passes and startup). Preserve verified CUDA outputs from identical
crops in the same role. Use fresh destinations to leave preparation intact.
The inherited model is profile metadata only. No reader or score.
"""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

from PIL import Image

from cuneiform import detr_hf, detr_inputs as di
from cuneiform import sparse_redetection as sr
from cuneiform.jobs import detector, gpufree, profilejob
from jobs.specs import i686_lb_detr as common
from jobs.specs.i686_lb_detr import digest, require

PREP = Path("logs/openai-cal686/detprep")
PIN = "072badcbd4c3134135046f0d1b7bf9ec0d2667871d89bb188261d4893efdb73b"
INPUTS = "cd5228febc8953c217a95281ee0382b298161c93dd65ea761c140de6d1a35450"
# Per-period SHA256 of crops.json, object count, new detections.
PERIODS = {
    "na": ("b8ed274324a90c09db322af0a3fd1bda608a73dbd962a434d005110a45eb8395", 136, 65),
    "nb": ("307b31dc3c2dc72e572b905ffca396357bad2e0bd16bf4f1592763a9526b7918", 141, 100),
    "ob": ("d72e39ae23b76b1e6f328efa051ed80bc9f51377501362802cabea33016e97b4", 197, 390),
}


def pinned(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, path)
    return json.loads(data)


def crops(folder, ids, hashes):
    require((folder / "ids.txt").read_text(encoding="utf8").splitlines() == sorted(ids), "roster")
    images = folder / "faces"
    manifest = json.loads((images / "faces.json").read_bytes())
    require(manifest["jpeg_quality"] == 95 and set(manifest["tablets"]) == set(ids), "face manifest")
    require({p.name for p in images.iterdir()} == set(hashes) | {"faces.json"}, "crop folder contents")
    faces = {}
    for name, sha in hashes.items():
        image = images / name
        stem = image.stem
        pid, side = stem.rsplit("_", 1)
        surface = {"o": "obverse", "r": "reverse"}[side]
        require(manifest["tablets"][pid][surface]["file"] == name and digest(image) == sha, name)
        with Image.open(image) as im:
            faces[stem] = dict(shape=[im.height, im.width], sha256=sha)
    return faces


def check_hashes(root, base, verified):
    for name, row in verified.items():
        file = Path(name).with_suffix(".json")
        require(digest(root / base / file) == row["base"], file)
        if "redo" in row:
            require(digest(root / sr.redo_dir(base) / file) == row["redo"], f"2x {file}")


def seeds(root, base, faces, verified):
    """Check every reused byte, including the existing 2x passes."""
    check_hashes(root, base, verified)
    subset = {Path(name).stem: faces[Path(name).stem] for name in verified}
    counts = common.boxes(root, base, subset, di.BASE_SCALE)
    sparse = {stem: subset[stem] for stem, n in counts.items() if n < di.MIN_BOXES}
    require(set(sparse) == {Path(k).stem for k, v in verified.items() if "redo" in v}, "sparse seeds")
    common.boxes(root, sr.redo_dir(base), sparse, di.REDETECT_SCALE)


def frozen(root):
    with detr_hf.ckpt_path(root).open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == detr_hf.CKPT_SHA256, "detector checkpoint")
    plan = pinned(root / PREP / "plan.json", PIN)
    inputs = pinned(root / PREP / "inputs.json", INPUTS)
    jobs = {}
    for period, (pin, size, missing) in PERIODS.items():
        folder = PREP / "q95" / period
        hashes = pinned(root / folder / "crops.json", pin)["faces"]
        ids = inputs[period]["source"]
        row = plan[period]["faces"]
        names = set(row["miss"])
        verified = row["verified"]
        require(len(ids) == size and len(names) == missing and set(hashes) - names == set(verified)
                and names <= set(hashes), period)
        faces = crops(root / folder, ids, hashes)
        source = folder / f"i686_{period}_faces"
        seeds(root, source, faces, verified)
        images = folder / "faces"
        base = folder / f"i686_cal_{period}_trf"
        common.fresh(root, (base, sr.sparse_dir(images, base), sr.redo_dir(base), sr.merged_dir(base)))
        jobs[period] = (images, base, source, faces, verified)
    return jobs


def stage(root, images, base, source, verified):
    """Copy only pinned seeds. Native full skips existing boxes, run keeps matching sparse inputs."""
    (root / base).mkdir()
    (root / base / "FULL_RUNNING.txt").write_text("I-686 seeded validation pass\n", encoding="utf8")
    sparse = sr.sparse_dir(images, base)
    for name, row in verified.items():
        file = Path(name).with_suffix(".json")
        shutil.copyfile(root / source / file, root / base / file)
        if "redo" in row:
            (root / sparse).mkdir(exist_ok=True)
            (root / sr.redo_dir(base)).mkdir(exist_ok=True)
            shutil.copyfile(root / images / name, root / sparse / name)
            shutil.copyfile(root / sr.redo_dir(source) / file, root / sr.redo_dir(base) / file)
    check_hashes(root, base, verified)


def screen(p, ctx, _src, _done):
    return run_seeded(p, ctx, frozen)


def run_seeded(p, ctx, prepare):
    """Run a pinned subset of fresh 1x detections and preserve verified sparse seeds."""
    try:
        require(di.DETECTOR == "transformers" and detector.redetect_device(ctx).startswith("cuda "), "recipe")
        jobs = prepare(ctx.root)
        if ctx.preflight_only:
            raise profilejob.Preflight
        gpufree.check(ctx)
        summaries = {}
        for period, (images, base, source, faces, verified) in jobs.items():
            sparse = sr.sparse_dir(images, base)
            up2 = sr.merged_dir(base)
            if ctx.live:
                stage(ctx.root, images, base, source, verified)
            args = [images.as_posix(), base.as_posix()]
            detector.full_detection(ctx, *args, f"{period} 1x")
            if ctx.live:
                common.boxes(ctx.root, base, faces, di.BASE_SCALE)
                common.fresh(ctx.root, (up2,))
            detector.redetect(ctx, ["--device", "cuda", *args], up2.as_posix(), f"{period} sparse 2x")
            if ctx.live:
                summaries[period] = common.verify_outputs(ctx.root, faces, base, sparse)
                check_hashes(ctx.root, base, verified)
        return p.decide(summaries)
    except (OSError, ValueError, KeyError, di.DetrInputError) as exc:
        ctx.stop(str(exc))
        return p.decide({})


def decide(summary):
    return dict(common.decide(summary), inputs=PIN)


PROFILE = replace(
    common.PROFILE,
    title="NA, NB and OB validation q95 detector",
    question="Can 555 fresh detections complete the eligible layout inputs?",
    rule="Verify every seeded crop and box, fresh destinations and exact sparse merges. No reader.",
    arms=tuple(profilejob.Arm(f"_i686_cal_{period}", ()) for period in PERIODS),
    screen=screen,
    decide=decide,
)
