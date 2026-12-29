# Study Cuneiform Reader 1.0

The [methods guide](../docs/reader-methods.md) describes how we prepared photographs, trained the reader and evaluated it. You can inspect the architecture and run the recognition tests without training data. Repeating the original training run would require photographs, data splits and crop records outside this repository.

To read your own photographs, use the [Reader downloads](https://cuneiformexplorer.org/reader/). To compare systems, use the [benchmark](../benchmark/README.md).

## Assemble and test

From `research/`, use uv 0.9.13 or later. The first command combines the training code here with the shared modules in [reader/](../reader/) and checks the files against `SHA256SUMS`. It replaces the generated `build/combined/` directory. Make source changes in the original directories.

```sh
uv run --no-project --python 3.12 python tools/combine_sources.py --out build/combined --replace
uv --directory build/combined lock --check
uv --directory build/combined sync --locked --python 3.12 --no-default-groups --group portable --group dev --group test-cpu
uv --directory build/combined run --no-sync pytest tests/recog -p no:cacheprovider
```

The first sync downloads dependencies, including the CPU build of PyTorch. The tests use synthetic inputs and randomly initialised models, so they need no model weights, photographs or network access.

Paths in the [methods guide](../docs/reader-methods.md) refer to the assembled directory. The assembled README gives standalone setup instructions.
