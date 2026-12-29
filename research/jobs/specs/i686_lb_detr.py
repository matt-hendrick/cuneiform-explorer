"""I-686. Fresh 1x + sparse 2x on the 147 F-0593 LB validation layouts.

W is only the profile runner reference. No reader inference, source photos,
gold, training or score. The detector accepts the verified crop folder directly.
"""

import hashlib
import json
from pathlib import Path

from cuneiform import detr_inputs as di
from cuneiform import sparse_redetection as sr
from cuneiform.jobs import detector, gpufree, profilejob

PREP = Path("logs/openai-checkroutes686/lb147")
PIN = "688384cb6f13ed05e46ee8dd86cd0ba9ac081e11718cc8ae2f1cab68b901ac87"
FACES = PREP / "faces"
BASE = PREP / "i686_lb147_trf"
SPARSE = sr.sparse_dir(FACES, BASE)
REDO = sr.redo_dir(BASE)
UP2 = sr.merged_dir(BASE)


def require(ok, detail):
    if not ok:
        raise ValueError(f"I-686 detector mismatch: {detail}")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def frozen(root):
    return verify_faces(root, PREP, PIN, 147)


def verify_faces(root, prep, pin, size):
    raw = (root / prep / "verified.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "verification record")
    doc = json.loads(raw)
    folder = root / prep / "faces"
    ids = root / prep / "ids.txt"
    require(digest(ids) == doc["ids"] and digest(folder / "faces.json") == doc["manifest"], "roster or manifest")
    names = ids.read_text(encoding="utf8").split()
    require(len(names) == len(set(names)) == size, "roster size")
    faces = doc["faces"]
    require(set(faces) == {f"{p}_{s}.jpg" for p in names for s in "or"}, "paired crops")
    require({p.name for p in folder.iterdir()} == set(faces) | {"faces.json"}, "crop folder contents")
    for name, row in faces.items():
        require(digest(folder / name) == row["sha256"], name)
    return {Path(name).stem: row for name, row in faces.items()}


def fresh(root, targets):
    for target in targets:
        path = root / target
        require(not (path.exists() or path.is_symlink()), f"refuse existing output {target}")


def boxes(root, folder, faces, scale):
    files = di.box_files(root / folder)
    require({f.stem for f in files} == set(faces), folder)
    counts = {}
    for f in files:
        row = json.loads(f.read_bytes())
        require(
            row["checkpoint_sha1"] == di.CKPT_SHA1
            and row["backend"] == "transformers"
            and row["device"] == "cuda"
            and row["score_thr"] == sr.SCORE_THR
            and tuple(row["test_scale"]) == scale
            and not row.get("not_read")
            and [row["height"], row["width"]] == faces[f.stem]["shape"][:2]
            and Path(row["image"]).stem == f.stem
            and row["crop"] is None,
            f,
        )
        counts[f.stem] = len(row["boxes"])
    return counts


def complete(root, faces):
    return verify_outputs(root, faces, BASE, SPARSE)


def verify_outputs(root, faces, base_dir, sparse_dir):
    require(di.full_record(root / base_dir) == ("cuda", "transformers"), "base device")
    base = boxes(root, base_dir, faces, di.BASE_SCALE)
    sparse = {k: faces[k] for k, n in base.items() if n < di.MIN_BOXES}
    require({p.stem for p in (root / sparse_dir).glob("*.jpg")} == set(sparse), sparse_dir)
    for k, row in sparse.items():
        require(digest(root / sparse_dir / f"{k}.jpg") == row["sha256"], k)
    redo = boxes(root, sr.redo_dir(base_dir), sparse, di.REDETECT_SCALE)
    replaced = {k for k, n in redo.items() if n >= di.MIN_BOXES}
    merged = root / sr.merged_dir(base_dir)
    rec = json.loads((merged / di.RECORD).read_bytes())
    require(
        rec["base_dir"] == base_dir.as_posix()
        and rec["redetect_dir"] == sr.redo_dir(base_dir).as_posix()
        and rec["backend"] == "transformers"
        and rec["requested_device"] == "cuda"
        and rec["min_boxes"] == di.MIN_BOXES
        and tuple(rec["test_scale"]) == di.REDETECT_SCALE
        and rec["sparse"] == sorted(sparse)
        and rec["replaced"] == sorted(replaced),
        di.RECORD,
    )
    require({p.stem for p in di.box_files(merged)} == set(faces), sr.merged_dir(base_dir))
    hashes = {di.RECORD: digest(merged / di.RECORD)}
    for k in faces:
        name = f"{k}.json"
        hashes[name] = digest(merged / name)
        require(hashes[name] == digest(root / (sr.redo_dir(base_dir) if k in replaced else base_dir) / name), name)
    summary = di.summarize(merged)
    summary["dir"] = sr.merged_dir(base_dir).as_posix()
    summary["merged_sha256"] = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return summary


def screen(p, ctx, _src, _done):
    return detect(p, ctx, frozen, FACES, BASE)


def detect(p, ctx, frozen, faces, base):
    sparse = sr.sparse_dir(faces, base)
    redo = sr.redo_dir(base)
    up2 = sr.merged_dir(base)
    try:
        require(di.DETECTOR == "transformers" and detector.redetect_device(ctx).startswith("cuda "), "recipe")
        frozen(ctx.root)
        fresh(ctx.root, (base, sparse, redo, up2))
        if ctx.preflight_only:
            raise profilejob.Preflight
        gpufree.check(ctx)
        if ctx.live:
            (ctx.root / base).mkdir()  # exclusive claim before the resumable detector helper
        detector.full_detection(ctx, faces.as_posix(), base.as_posix(), f"{p.title} 1x")
        if ctx.live:
            fresh(ctx.root, (sparse, redo, up2))
            require(di.full_record(ctx.root / base) == ("cuda", "transformers"), "base device")
            boxes(ctx.root, base, frozen(ctx.root), di.BASE_SCALE)
        detector.redetect(ctx, [faces.as_posix(), base.as_posix()], up2.as_posix(), f"{p.title} sparse 2x")
        return p.decide(verify_outputs(ctx.root, frozen(ctx.root), base, sparse) if ctx.live else {})
    except (OSError, ValueError, KeyError, di.DetrInputError) as exc:
        ctx.stop(str(exc))
        return p.decide({})


def decide(summary):
    verdict = "DETECTED" if summary else "REHEARSED"
    return dict(verdict=verdict, line=f"VERDICT I-686: {verdict}", inputs=PIN, merged=summary)


PROFILE = profilejob.Profile(
    card="I-686",
    title="LB live-layout validation detector",
    question="Do all 294 verified validation crops have fresh detector outputs?",
    rule="Require exact inputs, unused destinations and complete sparse re-detection. No scoring.",
    source_job=None,
    source_model="mp-face-30",
    arms=tuple(profilejob.Arm(f"_i686_lb_{step}", ()) for step in ("base", "sparse")),
    steps=1,
    warmup=0,
    loss_window=1,
    decide=decide,
    screen=screen,
)
