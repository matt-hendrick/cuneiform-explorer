# Cuneiform Reader research source

This folder holds the research side of Cuneiform Reader 1.0: the training, export and job modules, scripts, job
settings, viewer tools and tests that the Reader itself does not need. It builds on the shared package in
[`../reader`](../reader), which holds the Reader's source and every module both sides use. The benchmark kit, with
its scorer, is in [`../benchmark`](../benchmark). No module is stored twice.

See [Reproducing Cuneiform Reader 1.0](../docs/reader-methods.md) for training settings, data, controls and export instructions. Use the setup commands below. The [original snapshot notes](docs/research-source-README.md) assume an already assembled source tree.

## Assemble and test

`tools/combine_sources.py` writes the installable research source from this folder and `../reader`, and checks every
file against `SHA256SUMS`. The result is the research source snapshot of Reader 1.0 byte for byte, except that two
training scripts (`scripts/studies/i713_train.py` and `i717_train.py`) write under a relative `outputs/` folder. Run these commands from this folder with uv 0.9.13 or later. The first sync downloads public packages from PyPI
and the CPU build of PyTorch from download.pytorch.org. `build/` is generated and ignored by Git.

```sh
uv run --no-project --python 3.12 python tools/combine_sources.py --out build/combined --replace
uv --directory build/combined lock --check
uv --directory build/combined sync --locked --python 3.12 --no-default-groups --group portable --group dev --group test-cpu
uv --directory build/combined run --no-sync pytest tests/recog -p no:cacheprovider -k "not forward_lengths and not backbone_matches"
```

The tests use synthetic inputs and need no models, photos or other data. The two deselected tests build pretrained
backbones, which needs downloaded weights.

`cuneiform viewer` runs the lite viewer (Explorer and Review), as in `../reader`. The full viewer's dashboard pages
for project planning are not part of this release.

Some files have CRLF line endings. `.gitattributes` keeps Git from converting them, so the checksums hold.
