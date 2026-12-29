"""I-686. Old Assyrian validation, release JPEG quality, fresh detector only."""
from dataclasses import replace
from pathlib import Path

from jobs.specs import i686_lb_detr as common

PREP = Path("logs/openai-oa686/oa150")
PIN = "6752c4c598e187c1708141f13d50772412a040f72ab466c5e7e6927efd35e44e"
FACES = PREP / "faces"
BASE = PREP / "i686_oa150_trf"


def frozen(root):
    return common.verify_faces(root, PREP, PIN, 150)


def screen(p, ctx, _src, _done):
    return common.detect(p, ctx, frozen, FACES, BASE)


def decide(summary):
    return dict(common.decide(summary), inputs=PIN)


PROFILE = replace(
    common.PROFILE,
    title="Old Assyrian q95 validation detector",
    question="Do all 300 verified q95 faces have fresh 1x and sparse 2x outputs?",
    arms=tuple(common.profilejob.Arm(f"_i686_oa_{step}", ()) for step in ("base", "sparse")),
    screen=screen,
    decide=decide,
)
