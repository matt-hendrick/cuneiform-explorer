"""The eBL sign detector (Deformable DETR, 173 classes) in this project's Python through Hugging Face transformers, no
mmdetection (IDEAS I-334; the port and its weight mapping: src/cuneiform/detr_hf.py). The one detector since I-493.

The same detector flags and the same output as the WSL route it replaced (df9c0b00b4:scripts/ext/ebl_detr_infer.py;
not ported: --vis-dir, --config; an unreadable image stops here, where WSL warned and skipped it):
one <stem>.json per image in OUT_DIR, written by cuneiform.detr_box_file's format_boxes() and record() (moved
from that script, so old and new folders hold one format). Each file records "backend": "transformers" (the WSL
route wrote "mmdet-wsl"; a file without the field predates I-334 and came from WSL), plus device and precision as since I-187, and the checkpoint's path and
SHA-1 (I-389; the file loaded, already held to its SHA-256), and the engine that ran (IDEAS I-546): "engine" "torch",
or with --onnx FILE the ONNX export of the same weights run by onnxruntime on the CPU ({"engine": "onnx", the file,
its SHA-1, and the checkpoint name and SHA-1 it was exported from, which "checkpoint" / "checkpoint_sha1" also hold}).
--onnx takes neither --checkpoint nor --device cuda (the file holds the weights and the class names); a missing file
stops. --no-arena turns onnxruntime's CPU memory arena off (lower peak memory). An image whose resized side is under
65 px (detr_hf.MIN_SIDE: a sliver, below the exported graph's range) is not read by either engine: its file has no
boxes and says why ("not_read").

usage: uv run python scripts/ext/ebl_detr_hf.py IMG_OR_DIR [...] -o OUT_DIR [--score-thr 0.3] [--device cpu|cuda]
       [--threads 8] [--crop X Y W H] [--skip-existing] [--test-scale 1333 800] [--keep-dup-labels]
       [--max-per-img 300] [--strict-fp32] [--min-free-gb 4] [--onnx FILE [--no-arena]]

Weights: data/ext/ebl_detr_weights/detr173_slim.pth under the data root (CUNEIFORM_DATA), SHA-256 pinned
(detr_hf.CKPT_SHA256); another file stops. Class names come from the checkpoint; ABZ codes from
scripts/ext/ebl_detr_validation/sign_to_abz.json (missing stops).
cuda not usable (no CUDA device, less than --min-free-gb free VRAM) stops; there is no fallback to cpu."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cuneiform import detr_box_file as BF  # noqa: E402  (format_boxes, record, collect, device_arg: the box file)
from cuneiform import detr_hf as H, engines as EN  # noqa: E402
from cuneiform.detr_inputs import write_detector_record  # noqa: E402

ABZ = HERE / "ebl_detr_validation" / "sign_to_abz.json"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="image files and/or directories")
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--device", default="cpu", type=BF.device_arg)
    p.add_argument("--strict-fp32", action="store_true", help="with --device cuda: no TF32 in cuDNN convolutions")
    p.add_argument("--threads", type=int, default=8, help="torch CPU threads")
    p.add_argument("--min-free-gb", type=float, default=4.0,
                   help="with --device cuda: stop unless this much VRAM is free (0 = skip the check)")
    p.add_argument("--max-per-img", type=int, default=H.MAX_PER_IMG)
    p.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    p.add_argument("--test-scale", type=int, nargs=2, default=H.TEST_SCALE, metavar=("LONG", "SHORT"))
    p.add_argument("--keep-dup-labels", action="store_true")
    p.add_argument("--checkpoint", help="default: the data root's ext/ebl_detr_weights/detr173_slim.pth")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--onnx", help="the engine: this ONNX export of the detector, run by onnxruntime on the cpu "
                                  "(default: the checkpoint through PyTorch)")
    p.add_argument("--no-arena", action="store_true", help="with --onnx: onnxruntime's CPU memory arena off")
    return p.parse_args(argv)


def free_vram_gb(device: str) -> float:
    import torch
    free, _ = torch.cuda.mem_get_info(torch.device(device))
    return free / 2**30


def check_device(a: argparse.Namespace) -> None:
    """The engine's and the device's options (I-546: --onnx runs on the cpu from its file alone), before any load."""
    if a.onnx is not None:
        if a.checkpoint is not None or a.device != "cpu" or a.strict_fp32:
            sys.exit("[error] --onnx runs on the cpu from the ONNX file alone: no --checkpoint, --device cuda or "
                     "--strict-fp32")
        return
    if a.no_arena:
        sys.exit("[error] --no-arena is for --onnx")
    import torch
    torch.set_num_threads(a.threads)
    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            sys.exit("[error] CUDA not available to this torch (no fallback to cpu)")
        if a.min_free_gb > 0 and free_vram_gb(a.device) < a.min_free_gb:
            sys.exit(f"[error] less than {a.min_free_gb} GB VRAM free on {a.device}; use --device cpu")


def load_detector(a: argparse.Namespace) -> tuple[H.Detector, dict[str, Any]]:
    """The detector on its engine, and what each box file records of how it was made (BF.made_by)."""
    try:
        if a.onnx is not None:
            det = H.Detector.from_onnx(a.onnx, EN.CPU(a.threads, not a.no_arena), a.test_scale, a.max_per_img)
            return det, BF.made_by(det.precision, H.BACKEND, (det.info["source"], det.info["source_sha1"]), det.info)
        det = H.Detector(a.device, a.strict_fp32, a.test_scale, a.max_per_img, a.checkpoint)
    except (H.DetrHFError, ValueError, EN.EngineError) as e:
        sys.exit(f"[error] {e}")
    return det, BF.made_by(det.precision, H.BACKEND, BF.checkpoint_record(det.info["checkpoint"]), "torch")


def detect(det: H.Detector, img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None]:
    """det.detect(img) and None, or for a sliver (H.SliverError, both engines) no boxes and the reason (I-546)."""
    try:
        return (*det.detect(img), None)
    except H.SliverError as e:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int), str(e)


def main(argv=None) -> int:
    a = parse_args(argv)
    files = BF.collect(a.inputs)
    if not files:
        sys.exit("no input images")
    if not ABZ.is_file():
        sys.exit(f"{ABZ} missing: the sign -> ABZ map")
    abz = json.loads(ABZ.read_text(encoding="utf-8"))
    check_device(a)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    det, how = load_detector(a)
    print(f"[info] {H.BACKEND} backend ({det.engine}), model loaded in {time.time() - t0:.1f}s on {a.device} "
          f"({det.precision}); {len(files)} images", file=sys.stderr)
    for i, f in enumerate(files):
        jp = out / (f.stem + ".json")
        if a.skip_existing and jp.exists():
            continue
        full = H.load_rgb(f)
        ox = oy = 0
        img = full
        if a.crop:
            x, y, w, h = a.crop
            img, ox, oy = full[y:y + h, x:x + w], x, y
        t1 = time.time()
        bb, sc, lb, not_read = detect(det, img)
        dt = time.time() - t1
        boxes = BF.format_boxes(bb, sc, lb, det.classes, a.score_thr, (ox, oy), a.keep_dup_labels)
        rec = BF.record(f, full.shape, a, boxes, abz, dt, how)
        if not_read is not None:
            rec["not_read"] = not_read
            print(f"[warn] {f.name}: {not_read}", file=sys.stderr)
        write_detector_record(jp, json.dumps(rec, ensure_ascii=False))
        print(f"[{i + 1}/{len(files)}] {f.name}: {len(boxes)} boxes >= {a.score_thr} ({dt:.1f}s)", file=sys.stderr)
    print(f"[info] done: {len(files)} images in {time.time() - t0:.1f}s on {a.device} ({det.precision})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
