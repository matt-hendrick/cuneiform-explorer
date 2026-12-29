# Score one draft against your transcription

For the single-photo `first-read` in the reader guide, copy the input ID from `portable.json`.
Beside the `reader` folder, save your UTF-8 reference as `ID.atf`, replacing
`ID` with that exact ID. Include surface labels such as `@obverse` and numbered
lines such as `1. MU USZ SA`. Omit the catalogue header.

Save this as `score_read.py` beside `reader`. If you used `--home`, pass the
same path to `resolve()`. From `reader`, run
`uv run --no-sync python ../score_read.py "../ID.atf"` with your filename.

```python
import os
import sys
from pathlib import Path
from cuneiform.portable.home import resolve

home = resolve()
os.environ["CUNEIFORM_DATA"] = str(home.data)
from cuneiform import atf, predstore, score, ser

path = Path(sys.argv[1])
rows = predstore.preds(home.runs / "first-read")
if set(rows) != {path.stem}:
    raise ValueError("Expected one tablet matching the reference filename")
row = rows[path.stem]
if row.get("pid") != path.stem or not isinstance(row.get("lines"), list):
    raise ValueError("Invalid prediction ID or missing lines")
pred = score.load_prediction(row, "v7")
ref = atf.parse(path.read_text(encoding="utf-8"), pid=path.stem, **atf.GOLD_PARSES["v7"])
gold = ser.gold_symbols(ref)
length = ser.reference_length(gold)
if not length:
    raise ValueError("The reference needs at least one visible, identified sign")
metrics = score.aggregate([score.score(ref, pred, level="sign")])
edits = int(ser.distances(gold, [ser.pred_symbols(pred)])[0])
print("Sign F1", metrics["f1"], "SER", ser.pooled([(edits, length)]))
```

Sign F1 rewards matches within aligned lines. Sign error rate (SER) counts
edits across line breaks per required reference sign.
Both can give perfect scores to a line on the wrong face. Check the photo.
`cuneiform compare` measures agreement between drafts without a reference.
