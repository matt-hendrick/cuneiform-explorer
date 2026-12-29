"""I-686. Complete the deployment layout detector inputs for 75 Ach validation photos.

The 48 layout photos supply 96 matching base records plus six sparse passes.
The 27 eBL photos have pilot records named for selected views. Detect their
54 faces afresh under the actual surface names, including both changes on
P363787. Preserve the pilot. No model selection, reader inference or scoring.
"""

from dataclasses import replace
from pathlib import Path

from cuneiform import detr_hf, sparse_redetection as sr
from cuneiform.jobs import profilejob
from jobs.specs import i686_cal_detr as seeded, i686_lb_detr as common
from jobs.specs.i686_lb_detr import require

PREP = Path("logs/openai-ach686/ach75")
PIN = "dcc8656983af122738767c5a847996c00eada7adbf0e04de6654a33013809b62"
CROPS = "2ef996125aeacb38d57dc04e39cdff9ff49a574fe7cb6570f3317847a3db79f8"
FACES = PREP / "faces"
SOURCE = PREP / "i686_ach_faces"
BASE = PREP / "i686_ach75_trf"


def coverage(plan, faces):
    verified = plan["verified"]
    names = {f"{stem}.jpg" for stem in faces}
    missing = names - verified.keys()
    require(
        plan["input_sha256"] == CROPS and len(verified) == 96 and set(verified) <= names
        and sum("redo" in row for row in verified.values()) == 6
        and len(missing) == 54 and sorted(missing) == plan["miss"]
        and {"P363787_o.jpg", "P363787_r.jpg"} <= missing,
        "Ach seed coverage",
    )
    return verified


def frozen(root):
    require(detr_hf.sha256(detr_hf.ckpt_path(root)) == detr_hf.CKPT_SHA256, "detector checkpoint")
    plan = seeded.pinned(root / PREP / "plan.json", PIN)
    faces = common.verify_faces(root, PREP, CROPS, 75)
    verified = coverage(plan, faces)
    seeded.seeds(root, SOURCE, faces, verified)
    common.fresh(root, (BASE, sr.sparse_dir(FACES, BASE), sr.redo_dir(BASE), sr.merged_dir(BASE)))
    return {"ach": (FACES, BASE, SOURCE, faces, verified)}


def screen(p, ctx, _src, _done):
    return seeded.run_seeded(p, ctx, frozen)


def decide(summary):
    return dict(common.decide(summary), inputs=PIN, crops=CROPS)


PROFILE = replace(
    seeded.PROFILE,
    title="Achaemenid validation q95 detector",
    question="Can 54 fresh detections complete the 150 deployment-layout faces?",
    arms=tuple(profilejob.Arm(f"_i686_ach75_{step}", ()) for step in ("base", "sparse")),
    screen=screen,
    decide=decide,
)
