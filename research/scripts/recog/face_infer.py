"""Inference with the segmentation-free face recogniser (FINDINGS §35) -> runs/<DST>/preds.parquet (the predictions).
The command of cuneiform.face_read (IDEAS I-527), whose docstring says what each setting does (the scale, decoding,
columns, edges, view filter, envelope, engine, guards, RESUME, INPUTS_ONLY, LOGP_CACHE); cuneiform.face_read_inputs
holds the settings and input gates. config.json records this script's path and the commit of this checkout; jobs and
the portable read run it by this path.
usage: face_infer.py FACE_MODEL_DIR SRC_RUN DST_RUN [--photos ABSOLUTE_DIR]   [env NSCALE, LINE_MODEL]"""
import sys
from pathlib import Path

sys.path.insert(0, "src")
from cuneiform.face_read import main  # noqa: E402

if __name__ == "__main__":
    main(Path(__file__).parent)
