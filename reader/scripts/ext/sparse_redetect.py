"""Re-detect sparse faces at twice the resolution (IDEAS I-095 (d), I-118; FINDINGS §86 item 24): a step of every
read job with NSCALE=detr. The command of cuneiform.sparse_redetection (IDEAS I-527), whose docstring says what each
step reads and writes.

usage: sparse_redetect.py run [--device cpu|cuda] IN_DIR OUT_DIR | prepare IN_DIR OUT_DIR | merge OUT_DIR |
       full IN_DIR OUT_DIR | seed IN_DIR OUT_DIR --from SRC_IN SRC_OUT | redetect [--device cpu|cuda] IN_DIR OUT_DIR"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cuneiform.sparse_redetection import main  # noqa: E402

if __name__ == "__main__":
    main()
