# Read a cuneiform tablet from a photograph

You need a tablet photograph (JPEG, PNG, TIFF, WebP or BMP), the tablet's [period](#choose-the-period) and two matching downloads.
The reader runs on a CPU. After setup you can work offline.

## Set up once

We tested setup and a CPU read on **Windows x64**.
For Windows ARM64, Apple Silicon Macs (macOS 15+) and Linux (x86-64 or
ARM64, glibc 2.28+), we checked only that prebuilt Python 3.12 packages
are available. The required ONNX Runtime has no compatible build in
this release for Intel Macs or musl Linux.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
   The first setup needs internet access for Python and dependencies.
2. Download **Reader source** (`reader.zip`) and **ONNX models**
   (`cuneiform-release-1.0.zip`) from the [Reader 1.0 page](https://cuneiformexplorer.org/reader/).
   The CPU setup needs only these two files. The repository archive contains
   the source and verification manifest but omits the model weights.
3. Compare each ZIP’s SHA-256 with the digest supplied by the publisher.
   Substitute the filename in `Get-FileHash -Algorithm SHA256 "reader.zip"`
   (PowerShell), `shasum -a 256 "reader.zip"` (macOS) or
   `sha256sum "reader.zip"` (Linux). Stop if either digest differs.
4. Extract into two separate folders outside any Git checkout. In this example
   `reader` contains `portable-source.json`, `pyproject.toml` and `uv.lock`.
   Beside it, `models` contains `release.json`. Open a terminal in `reader`.

```sh
uv sync --locked --python 3.12 --no-default-groups --group portable
uv run --no-sync cuneiform setup --from "../models"
uv run --no-sync cuneiform setup --verify
uv run --no-sync cuneiform info
```

Check that your period appears in `info` with the expected release and ONNX
engine. To install just one period, add `--period ob` to the `setup --from`
command. Keep `--no-sync` in later commands to preserve the lightweight install.
Each read checks the source files against the manifest. If verification fails,
extract a clean copy of the verified ZIP into a fresh folder.

## Make and inspect a draft

Place `tablet.jpg` beside the `reader` and `models` folders. If you have separate
front and back photos, the reader treats each as an independent input.
From `reader`, replace `ob` with your [period code](#choose-the-period) and run

```sh
uv run --no-sync cuneiform read "../tablet.jpg" --local-only --period ob --name first-read --engine onnx --device cpu --threads 1
uv run --no-sync cuneiform viewer
```

If you have a photo of the tablet’s clay envelope, add `--envelope "../envelope.jpg"`
to the read command. Use one tablet and its envelope per run.

Open the local address printed by the viewer and select `first-read`. Check
the face assignments, lines, names and quantities against the clay. A damaged
face may produce very little text, and even a confident reading can be wrong.
Stop the viewer with Ctrl+C. To read again, choose a new name or omit
`--name` for a timestamped run.

## Choose the period

Set `--period` from the catalogue or your own attribution. The reader does
not date the tablet. If sources disagree, check whether one describes the
script and the other dates the object. For example, a tablet from the
Neo-Assyrian period can use Neo-Babylonian script.

| Code | Period | Draft output |
|---|---|---|
| `ed3` | Early Dynastic III | Experimental, signs only |
| `oakk` | Old Akkadian | Signs, words and ATF |
| `ur3` | Ur III | Signs, words and ATF |
| `oa` | Old Assyrian | Signs, words and ATF |
| `ob` | Old Babylonian | Signs, words and ATF |
| `mb` | Middle Babylonian | Signs, words and ATF |
| `na` | Neo-Assyrian | Signs, words and ATF |
| `nb` | Neo-Babylonian | Signs, words and ATF |
| `ach` | Achaemenid | Signs, words and ATF |
| `lb` | Late Babylonian | Signs, words and ATF |

**Early Dynastic III is experimental.** Use the `signs` column in `read.tsv`. The reader recovered about 15% of visible signs on 150 tablets.
A missing name or quantity in the draft tells you little about its presence on the clay.

## Find and protect your work

Run `uv run --no-sync cuneiform info` to find the reader home, normally
`.cuneiform` under your user folder. Look in the `runs/first-read/` folder.

| File | What to check |
|---|---|
| `read.tsv` | Open as UTF-8 tab-separated text. Identify a line by surface, column and line number. Check the original signs before using a word reading. |
| `atf/<id>.atf` | Where available, inspect the transliteration, unread views and rows marked `$`. See `atf/signs.tsv` for individual signs. |
| `portable.json` | Record `release.model`, `release.version` and `period`. Use the input ID to find warnings under `advisories`. |

Keep the whole run folder and the original photograph. Cite the model, release
version, original catalogue number and photo credit. For a local file, the reader
generates an ID. Match it to the original by the SHA-256 in `inputs`.
CPU and GPU readings can disagree on quantities and omit different lines.

The reader stores photo copies, crops, paths and results locally. Check the folder
before sharing unpublished work. Keep the viewer on its default local address.
Catalogue lookups can contact CDLI or eBL. Use `--local-only` for private photographs.

### Interpreting marks and warnings

In ATF, `?` marks a sign with low confidence or a sign retained when the
reader could not verify the proposed word reading. Even a high-confidence
sign may carry this mark. A confidence of 0.9 does not guarantee 90% accuracy.

In `portable.json`, `edition.doubt` gives the confidence rule. If it is null,
`edition.no_doubt` explains why. `edition.doubtful` counts signs marked for either reason.

Check each `flagged` face against the photo. A `repeat` warning means the draft has
at least two identical tokens and no others. Repetition can be genuine.
For `missing_text`, the detector found at least ten boxes but the reader returned
no signs beyond possible `x` marks. Boxes alone do not establish that writing survives.
A `clear` status only means that warning did not trigger. For `unchecked`, see `evidence.unchecked`.

## How much text did the reader recover?

These figures apply to **Cuneiform Reader-1.0**. Check `release.model` in
`portable.json` before comparing your run. The
[Explorer](https://github.com/matt-hendrick/cuneiform-explorer)
covers all periods below except Early Dynastic III.

This separate sign evaluation compared all lines with reference
editions for 1,417 tablets. The public benchmark covers 2,629 tablets. One Ur III photo lacked a reference.
One Late Babylonian tablet was excluded before reading. Five Old Babylonian
records had no visible reference signs. Excluding them raises Old Babylonian
sign F1 from 0.563 to 0.566. The count of exact lines stays the same.

Sign F1 balances precision and recall. The 95% intervals come from resampling
tablets. An exact line matches the full sequence of signs on one eligible
reference line (at least four signs, all visible and identified). The last
column counts the share of **all** reference lines without a paired draft line.

| Period | Tablets | Sign F1 (95% interval) | Exact / eligible lines | Unpaired |
|---|---:|---:|---:|---:|
| `ed3` (experimental) | 150 | 0.243 (0.205 to 0.287) | 71/1913 | 75.2% |
| `oakk` | 150 | 0.668 (0.627 to 0.705) | 222/836 | 28.6% |
| `ur3` | 149 | 0.851 (0.832 to 0.869) | 614/1066 | 14.0% |
| `oa` | 150 | 0.772 (0.749 to 0.792) | 979/2424 | 12.2% |
| `ob` | 157 | 0.563 (0.481 to 0.631) | 211/2068 | 45.3% |
| `mb` | 37 | 0.616 (0.527 to 0.686) | 61/608 | 20.8% |
| `na` | 150 | 0.702 (0.642 to 0.757) | 83/348 | 32.5% |
| `nb` | 250 | 0.680 (0.610 to 0.737) | 278/1188 | 31.7% |
| `ach` | 75 | 0.831 (0.808 to 0.851) | 370/1061 | 20.5% |
| `lb` | 149 | 0.688 (0.628 to 0.745) | 216/868 | 31.3% |

On 98 of 150 Early Dynastic III tablets and 48 of 157 Old Babylonian tablets,
more than half the reference lines went unpaired. **96 of those 98 Early
Dynastic III drafts still contained text.** Check the entire photo for missing
lines and verify the side, since the scorer can pair lines across faces.

These results cover the tested photos. Your engine or photographs may give
different readings. The test measures neither word accuracy nor precision
after a confidence cutoff. Even an exact sign sequence can leave a quantity
or its unit uncertain.

On a tablet with several columns, check where each line ends in the photo.
The reader can join signs from neighboring columns into one line. Check
the reading order on each face before quoting a passage or adding amounts.

The Achaemenid sample included one tablet catalogued as Elamite and none
identified as Old Persian. In a separate sample of 197 Old Babylonian tablets
only one was labelled mathematical. Accuracy on those groups remains uncertain.

Have an edition for the same tablet? [Score your draft against it](SCORING.md).

## Troubleshooting

On photographs with few detected signs the reader can try again at twice
the resolution. Allow several minutes. One CPU read needed about 6.3 GiB of
memory. Close other large applications if necessary.

To repair missing model files, repeat `setup --from "../models"` with the
matching release, then run `setup --verify` separately. Setup remembers the
folder even if you change directories. If a new release needs different
shared files, keep the old installation and add `--home "../reader-v1"`
to each command for the new release, including setup, verification and
the viewer. Choose an empty folder and use the same path each time.

## Credits and reuse

Read `NOTICE.md` in the source ZIP and the model notices in
`<home>/data/releases/<version>/` before sharing files. They list source
credits, reuse terms and unresolved questions. `THIRD_PARTY.md` lists the
Python dependencies and their declared licences.
