# Python packages

`uv sync` installs these packages, pinned in uv.lock, from PyPI on your computer. They are not included in this archive. The licence column is what each package's own metadata declares, read from the installed package when this archive was built; each package's own files give its terms.

| Package | Version | Licence declared in its metadata | Platforms (uv.lock marker) |
|---|---|---|---|
| annotated-doc | 0.0.7 | MIT | all |
| annotated-types | 0.8.0 | MIT | all |
| anyio | 4.16.0 | MIT | sys_platform != 'emscripten' |
| certifi | 2026.11.20 | MPL-2.0 | all |
| charset-normalizer | 3.5.2 | MIT | all |
| click | 8.5.1 | BSD-3-Clause | all |
| colorama | 0.4.6 | BSD License | all |
| duckdb | 2.0.1 | MIT License | all |
| filelock | 4.3.0 | MIT | all |
| flatbuffers | 25.12.19 | Apache 2.0 | all |
| fsspec | 2026.9.0 | BSD-3-Clause | all |
| h11 | 0.16.0 | MIT | sys_platform != 'emscripten' |
| hf-xet | 1.8.0 | Apache-2.0 | platform_machine == 'AMD64' or platform_machine == 'ARM64' or platform_machine == 'aarch64' or platform_machine == 'amd64' or platform_machine == 'arm64' or platform_machine == 'x86_64' |
| httpcore2 | 2.16.2 | BSD-3-Clause | sys_platform != 'emscripten' |
| httpx2 | 2.16.2 | BSD-3-Clause | all |
| httpx2-jsfetch | 1.0 | not read: not installed where this archive was built | sys_platform == 'emscripten' |
| huggingface-hub | 2.5.0 | Apache-2.0 | all |
| idna | 3.20 | BSD-3-Clause | all |
| lxml | 6.1.3 | BSD-3-Clause | all |
| markdown-it-py | 4.3.0 | MIT License | all |
| mdurl | 0.1.2 | MIT License | all |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | all |
| onnxruntime | 1.32.0 | MIT License | all |
| opencv-python-headless | 5.1.0.95 | Apache 2.0 | all |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | all |
| pillow | 13.0.0 | MIT-CMU | all |
| portalocker | 4.4.2 | BSD-3-Clause | all |
| protobuf | 7.37.0 | BSD-3-Clause | all |
| psutil | 7.2.2 | BSD-3-Clause | all |
| pydantic | 2.14.4 | MIT | all |
| pydantic-core | 2.50.5 | MIT | all |
| pydantic-settings | 2.16.3 | MIT | all |
| pygments | 2.21.0 | BSD-2-Clause | all |
| python-dotenv | 1.2.4 | BSD-3-Clause | all |
| pyyaml | 6.0.4 | MIT | all |
| rapidfuzz | 3.14.6 | MIT | all |
| regex | 2026.11.19 | Apache-2.0 AND CNRI-Python | all |
| requests | 2.34.2 | Apache-2.0 | all |
| rich | 15.0.0 | MIT | all |
| sacrebleu | 2.6.0 | Apache-2.0 | all |
| safetensors | 0.8.0 | Apache Software License | all |
| shellingham | 1.5.4 | ISC License | all |
| tabulate | 0.10.0 | MIT | all |
| tokenizers | 0.23.3 | Apache Software License | all |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | all |
| transformers | 5.24.1 | Apache 2.0 License | all |
| truststore | 0.10.5 | MIT | sys_platform != 'emscripten' |
| typer | 0.29.3 | MIT | all |
| typing-extensions | 4.16.0 | PSF-2.0 | all |
| typing-inspection | 0.4.5 | MIT | all |
| urllib3 | 2.8.0 | MIT | all |

## PyTorch

The PyTorch pack's files are read with PyTorch (`--engine torch`). The `uv sync` above does not install it, and no archive of this release includes it. uv.lock pins these PyTorch builds in the dependency groups named; each brings packages of its own, also pinned in uv.lock. The licence column is read as above.

| Package | Version | Licence declared in its metadata | Platforms (uv.lock marker) | uv.lock groups |
|---|---|---|---|---|
| torch | 2.11.0 | BSD-3-Clause (read from the installed 2.11.0+cu128) | sys_platform == 'darwin' | reader, research |
| torch | 2.11.0+cpu | BSD-3-Clause (read from the installed 2.11.0+cu128) | sys_platform != 'darwin' | reader |
| torch | 2.11.0+cu128 | BSD-3-Clause | sys_platform != 'darwin' | research |
