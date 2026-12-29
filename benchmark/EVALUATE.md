# Score a reader

Run the commands in this folder with Python 3.12. Choose your objects before examining predictions. Keep failed reads in the sample.

## Starter run

Run the [starter command](README.md#try-three-tablets) first. Keep the cache, prepared files and readings private.
With the ONNX reader installed as described [below](#run-cuneiform-reader-10), run this from the adjacent `reader` folder.

```sh
uv run --offline --no-sync python -P ../benchmark/read_verified.py ../trial/inventory.csv ../trial/predictions.json --prefix starter
```

Return to the `benchmark` folder and run

```sh
python -I -S score.pyz ../trial/references.json ../trial/predictions.json --sign-list f42beeef4037ba3b-ogsl-sl.json --subset > ../trial/scores.json
```

Check for all three IDs, `scored` 3, and 99 visible signs and 11 eligible lines under `scores.all.submission`.
The recorded Reader 1.0 comparison appears under `scores.all.e24`. Your CPU readings may differ.

## Prepare a period

Choose codes from [tablets.csv](tablets.csv). Repeat `--period` or use `--all` for all ten. This offline example
checks Middle Babylonian inputs you already have. Add `--fetch` to request missing files.

```sh
python -I -B prepare.py --period mb --cache ../sources --out ../mb
```

Use these paths under your cache, naming each file by benchmark tablet ID.

- `photos/P116040.jpg` for a photograph, plus `photos/P104470_e.jpg` for an additional envelope where listed.
- `editions/P116040.atf` for a scholarly reference edition or `responses/P116040.json` for a provider response.
  To supply the [archives below](#match-the-inputs), add `--cdli-dump PATH` or `--ebl-archive PATH`.
  Of the 557 older CDLI references, [546 have matching revisions](cdli_revisions.csv).
  The remaining 11 need the 2022 dump or matching ATF.
- Install OpenCV, NumPy and Pillow for resized photos. Only reconstructions with the original benchmark hash count.

Check `report.csv` for every requested ID, source URL and missing or changed input. Exit code 1 means incomplete.
Only verified photo and edition pairs enter `references.json` and the readable rows of `inventory.csv`.
If no pairs match, no reference file is written. Fix or replace rejected cache files before retrying with a new
output folder. For the read and score commands above, replace `trial` with your folder name, choose a fresh prefix
and pass `--envelopes ../sources/photos` to `read_verified.py`. Report any gaps.

Use only sources you are permitted to access. Check provider rules before using `--fetch`.
The script makes anonymous requests as `CuneiformBenchmark/1.0`, one at a time, waiting at least 60 seconds
between CDLI requests and 10 between eBL requests. Large selections can take days. Run one copy at a time.
It reuses cached inputs, backs off on transient failures and pauses a host after two unsuccessful retries or a long
`Retry-After`. No credentials are needed. You can also [prepare files manually](#match-the-inputs).

## Match the inputs

Find primary photos through [photo_leads.csv](photo_leads.csv). Some links are inferred. To match your files and recreate the resized JPEGs used for some eBL and Ur III objects, run

```sh
python -I check_photos.py photos inventory.csv --rebuild rebuilt
```

Use a new inventory filename and output folder. Rebuilding needs OpenCV, NumPy and Pillow (tested with 5.1.0, 2.5.5 and 13.0.0). Omit `--rebuild rebuilt` for direct matches only. A partial inventory returns exit code 1. Keep the whole CSV and use rows marked `exact` or `rebuilt`. Both match the benchmark photo hash.

Reader 1.0 also used [additional envelope photos](envelope_photos.csv) on 34 objects. For a single-photo comparison, choose verified photos marked `e24_extra_envelope=no` in [tablets.csv](tablets.csv). Otherwise report which views each reader saw.

Use [reference_leads.csv](reference_leads.csv) to find the comparison texts. An edition ID can differ from the benchmark object ID. Use copies you have permission to access and keep the texts and prepared references private.

Use only the sources needed for your selection.

1. **CDLI 2022**. For the 557 older records, start with the [August 2022 dump](https://media.githubusercontent.com/media/cdli-gh/data/d66b12b065af39a57d640576b4c7e098db5dac7f/cdliatf_unblocked.atf). Run `python -I -S extract_dump.py cdliatf_unblocked.atf editions` before adding other records.
2. **eBL archive**. Download `fragments.json` from [eBL’s September 2023 snapshot](https://zenodo.org/records/10018951). Run `python -I -S extract_ebl.py fragments.json editions --remaining remaining.csv`. This verifies 574 editions and lists the 1,498 remaining requests.
3. **Individual editions**. Find your objects in `remaining.csv`, or [response_files.csv](response_files.csv) if you skipped the eBL archive. Save each JSON response from `url` as `responses/<filename>`. Run `python -I -S extract_batch.py responses editions`.
4. **Verify**. Run `python -I -S prepare_references.py editions references.json`. Add `--partial` for a subset. Live eBL records may have changed since November 23, 2026. If a hash fails, use a matching archived copy or report that object as unavailable.

If you already have matching ATF records, save them directly as UTF-8 files in `editions/<tablet_id>.atf` and start at step 4.

## Run Cuneiform Reader 1.0

Set up the ONNX reader first. Put the `reader` and `benchmark` folders side by side. If you ran the reader's setup with `--home`, set `CUNEIFORM_HOME` to that folder first. `read_verified.py` reads its home only from `CUNEIFORM_HOME`, or `~/.cuneiform` when it is unset. From `reader`, run

```sh
uv run --offline --no-sync python -P ../benchmark/read_verified.py ../benchmark/inventory.csv ../benchmark/predictions.json --envelopes ../envelopes
```

Put the [34 envelope photos](envelope_photos.csv) in `envelopes` with their original names, such as `P109891_e.jpg`. Omit `--envelopes ../envelopes` to skip those objects. The script checks the hashes of both photos in each pair.

To try one period, add `--period mb` for Middle Babylonian. Keep the full inventory even if you have only some photos. The script reads verified photos and reuses completed batches. Choose a new `--prefix` if you change the selection. CPU results can differ slightly from the recorded GPU readings.

On Old Assyrian photo P293729, the recorded run used catalogue information to select the smaller tablet. The offline reader selects the other object.

## Score predictions

Use IDs from [tablets.csv](tablets.csv). Here is the format for a one-line prediction and a failed read, using illustrative IDs.

```json
[
  {"pid":"example1","lines":[{"surface":"obverse","atf":"A BA MU TI"}]},
  {"pid":"example2","lines":[]}
]
```

Keep lines in reading order. Use ATF sign names, with `x` for an unreadable sign. Omit restorations, comments and line numbers. Supported surfaces are obverse, reverse, top, bottom, left, right, face, seal, envelope obverse and envelope reverse.

```sh
python -I -S score.pyz references.json predictions.json --sign-list f42beeef4037ba3b-ogsl-sl.json --details --diagnostics my_results > scores.json
```

For a subset, add `--subset` before `> scores.json`. The scorer compares only the IDs in your predictions, even if you prepared more references. Keep a row with `"lines": []` for each failed read. Check `ids` and `scored` in `scores.json` against your selection.

The command saves your scores and Reader 1.0’s scores for the same objects. New tables in `my_results` show individual objects and lines. Report the reader version, object IDs, input differences, failed reads and any training overlap.

## Compare scores

Run `python -I -S compare_scores.py scores.json comparison.csv` to compare your reader with Cuneiform Reader 1.0 on the same tablets. The CSV gives pooled scores for the nine Explorer periods, all ten periods and each period. Check `tablets` against `available` for partial runs. Add `--primary-only` to omit the 34 objects with extra envelope photos.

To see which lines your reader adds or misses, choose any system ID from [systems.tsv](systems.tsv). For example, compare with the five-period reader using the diagnostic files from the scoring step.

```sh
python -I -S compare_lines.py my_results mp-face-30 lines_vs_five_period.csv
```

For a subset, add `--subset scores.json`. Add `--primary-only` to omit the 34 objects with extra envelope views. The CSV reports sign error rate and sign F1 as fractions. The final three columns count exact lines recovered by both readers, yours alone and the selected system alone. Use `objects` and `available` to check coverage.
