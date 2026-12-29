# Cuneiform Reader research source preview

This source snapshot documents the methods behind Reader 1.0. The released
reader uses E24, the epoch 24 checkpoint from the joint ten-period training
run. The Explorer presents nine periods. Early Dynastic III is experimental.

For reading photographs, use the [reader guide](scripts/release/READER.md)
with the separate Reader 1.0 source and model downloads. For scoring another
system, use the separate benchmark kit (2,629 tablets across ten periods). Neither task requires
retraining.

## Inspect the methods

This snapshot covers joint sign training. It omits the word training recipes
for Old Assyrian, Old Akkadian, Late Babylonian and Achaemenid.

- Training and export start in `scripts/studies/i717_train.py` and
  `scripts/studies/i717_export.py`. Their helpers include the sampling
  plan in `src/cuneiform/reader/joint_draw.py`.
- See `src/cuneiform/score.py` for matching against a reference.
- The scripts in `jobs/specs/` document experiment settings. Running
  those jobs requires the original research environment.

## Try the code

Use Python 3.13 and uv from an editable checkout. The viewer and the
benchmark lookup files need the source tree.

```sh
uv sync --frozen --no-default-groups --group portable --group dev --group test-cpu
uv run --no-sync cuneiform --help
uv run --no-sync python scripts/studies/i717_train.py --help
uv run --no-sync python -m pytest tests/recog -k "not forward_lengths and not backbone_matches"
```

The example runs synthetic tests without constructing a model. Exact
training requires the original crop manifests, split records, sign
vocabulary, data and local storage configuration. This snapshot supplies
methods and selected source code, not those inputs or a training service.

## Provenance and reuse

The source selection starts from commit
`a5835935c6334025b6dfcb37972ead6355fb9c2c`. It includes later source
maintenance since training. The shared Python sources and reader guides match
Reader 1.0 (SHA-256 c82984fe693c493d61667da2f9896ea10e307df408560f0534899a94c5c068b5).
The command list, test options and benchmark
index are scoped to this checkout. See SHA256SUMS for its contents.

The MIT licence covers project code. The project guide is CC BY 4.0.
Imported fields retain their source terms. [The companion reader notice](READER-NOTICE.md)
describes the Reader 1.0 download. Its `THIRD_PARTY.md` and
`portable-source.json` belong to that download.

This snapshot includes the same four reference tables. Look under
`benchmark/records/` for `cdli_envelope_assets_2026.json`,
`set_catalogue_v0.json` and `sign_names_v2.json`. The detector table is
`scripts/ext/ebl_detr_validation/sign_to_abz.json`. This preview contains
no model weights, tablet photographs or reference editions.
