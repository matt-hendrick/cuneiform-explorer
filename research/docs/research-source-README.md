# Cuneiform Reader 1.0 research source

This directory combines the Reader with its training and evaluation code.
Reader 1.0 uses epoch 24 of the joint ten-period sign model.

## Run the CPU tests

From this directory, use uv 0.9.13 or later with Python 3.12.

```sh
uv sync --locked --python 3.12 --no-default-groups --group portable --group dev --group test-cpu
uv run --no-sync python scripts/studies/i717_train.py --help
uv run --no-sync pytest tests/recog -p no:cacheprovider -k "not forward_lengths and not backbone_matches"
```

The first sync downloads dependencies, including CPU PyTorch. The tests use
synthetic data and skip two checks that need pretrained weights.

## Follow the training run

- `src/cuneiform/reader/joint_draw.py` controls sampling across periods.
- `scripts/studies/i717_train.py` trains the sign model and
  `scripts/studies/i717_export.py` exports its checkpoint.
- `src/cuneiform/score.py` compares readings with reference texts.

Repeating the training run requires the original photographs, split records,
crop manifests and sign vocabulary. This source tree omits those inputs.

For inference, use the [Reader downloads](https://cuneiformexplorer.org/reader/).
For scoring another system, use the [benchmark](https://cuneiformexplorer.org/benchmark/).
