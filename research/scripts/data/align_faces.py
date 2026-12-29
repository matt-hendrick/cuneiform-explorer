"""The forced alignment of face sets' targets to a face model (IDEAS I-554, LINE_CUT; cuneiform.reader.linecut): every
row of each DATA_DIR's index.jsonl is read by MODEL_DIR as stored (no augmentation; the whole stored sample, as
train_face's loader reads a row without FACE_BANDS), and its target (the row's signs, <nl> included, in MODEL_DIR's
vocabulary: a sign it lacks is its <unk>) is aligned to the model's posteriors by the CTC Viterbi path
(linecut.viterbi). OUT_JSON holds, per row (linecut.row_key: set directory name / file), the grid cell [row, col] of
every target token, or null when the target cannot be aligned in the face's frames, with the sample's size, the target's
SHA-1 and the mean log-probability of the tokens at their frames; it is stamped with MODEL_DIR's face.pt SHA-256, which
train_face.py LINE_CUT checks against its face init. Rows are read one at a time on CUDA when a device is visible (bf16
autocast, as train_face's val pass), else on the CPU. A missing directory, model or image stops; OUT_JSON is written
whole at the end (a temporary file, then renamed).

usage: align_faces.py MODEL_DIR DATA_DIR[,DATA_DIR ...] OUT_JSON"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cuneiform.reader import face_arrays as FA, face_ctc as F, linecut as LC  # noqa: E402
from cuneiform.reader.vocab import Vocab  # noqa: E402


def rows_of(dirs: list[Path]) -> list[tuple[str, dict[str, Any]]]:
    """(set directory name, row) for every index.jsonl row of DIRS, with the row's image path."""
    out = []
    for d in dirs:
        if not (d / "index.jsonl").is_file():
            raise SystemExit(f"{d}: no index.jsonl")
        for ln in (d / "index.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["path"] = str(d / "faces" / r["file"])
                out.append((d.name, r))
    return out


def align_row(net: F.FaceCTC, vocab: Vocab, img: np.ndarray, signs: list[str], device: str) -> dict[str, Any]:
    """One row's linecut.entry: NET's log-posteriors of IMG, the Viterbi path of SIGNS through them."""
    x, sizes = F.batch([img])
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        y, lens = net(x.to(device), sizes)
    logp = torch.log_softmax(y[0, :lens[0]].float(), -1).cpu().numpy()
    target = vocab.encode(signs)
    frames = LC.viterbi(logp, target)
    w_cells = max(1, sizes[0][1] // 4)
    if frames is None:
        return LC.entry(signs, img.shape[0], img.shape[1], None, None)
    emit = float(np.mean([logp[t, k] for t, k in zip(frames, target, strict=True)])) if frames else 0.0
    return LC.entry(signs, img.shape[0], img.shape[1], LC.cells_of(frames, w_cells), emit)


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    mdir, dirs, out = Path(sys.argv[1]), [Path(d) for d in sys.argv[2].split(",")], Path(sys.argv[3])
    if not (mdir / "face.pt").is_file() or not (mdir / "vocab.json").is_file():
        sys.exit(f"{mdir}: no face.pt or vocab.json")
    device = "cuda" if torch.cuda.device_count() else "cpu"
    vocab = Vocab.load(mdir / "vocab.json")
    net = F.load_model(mdir, len(vocab), device)
    rows = rows_of(dirs)
    print(f"aligning {len(rows)} rows of {len(dirs)} sets to {mdir} on {device}", flush=True)
    table, t0, n_un, n_unk = {}, time.time(), 0, 0
    band: dict[str, Any] = {"lines": 0, "unclipped_overlap": 0, "skipped": 0, "clipped_overlap": 0,
                            "band_rows": collections.Counter(), "gaps": collections.Counter()}
    for i, (dn, r) in enumerate(rows):
        img = cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            sys.exit(f"{r['path']}: not a readable face image")
        key = LC.row_key(dn, r)
        if key in table:
            sys.exit(f"{key}: twice in the sets")
        n_unk += sum(s not in vocab.stoi for s in r["signs"])
        table[key] = e = align_row(net, vocab, img, r["signs"], device)
        n_un += e["cells"] is None
        if e["cells"] is not None:
            st = LC.band_stats(r["signs"], e["cells"])
            band = {k: v + (collections.Counter(st[k]) if isinstance(v, collections.Counter) else st[k])
                    for k, v in band.items()}
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(rows)} rows, {n_un} unaligned, {time.time() - t0:.0f} s", flush=True)
    doc = {"format": LC.FORMAT, "model": mdir.as_posix(), "model_sha256": LC.file_sha256(mdir / "face.pt"),
           "vocab_sha256": LC.file_sha256(mdir / "vocab.json"), "dirs": [d.as_posix() for d in dirs],
           "grid": "FaceCTC cells (H/16 x W/4), row-major frames: cell = [t // W', t % W']",
           "cell_px": [LC.CELL_H, LC.CELL_W], "nl": FA.NL, "device": device,
           "rows_unaligned": n_un, "targets_unknown_to_model": n_unk,
           "bands": {k: (dict(sorted(v.items())) if isinstance(v, collections.Counter) else v) for k, v in band.items()},
           "rows": table}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    tmp.replace(out)
    print(f"wrote {out}: {len(table)} rows, {n_un} unaligned, {n_unk} target signs not in the model's vocabulary "
          f"(aligned as <unk>); lines of 2+ signs {band['lines']}: an unclipped +-{LC.BAND_ROWS}-row band would hold "
          f"another line's sign on {band['unclipped_overlap']}, not cut for their clipped band {band['skipped']}, "
          f"clipped bands holding another line's sign {band['clipped_overlap']}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
