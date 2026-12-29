# Cuneiform photo benchmark

Compare sign readings from photographs of 2,629 cuneiform objects across ten periods.

**[Explore results offline](results.html)** or [compare your reader with any system](EVALUATE.md).

The viewer opens on the nine periods in Cuneiform Explorer. Choose **All ten periods** to include Early Dynastic III, or choose one period to see how readers compare on the same objects.

We excluded [five photographs missing required views](photo_exclusions.tsv) from every reader’s scores after inspecting the sources. Failed reads and crop errors still count.

- [The object list](tablets.csv) identifies the benchmark inputs and their photo hashes.
- [Photo sources](photo_leads.csv) and [edition sources](reference_leads.csv) point to the originals. Obtain the photographs and texts separately.
- [Systems](systems.tsv) lists training focus, settings and visual checkpoint hashes.
- [Scores](summary.json), [object counts](counts.tsv) and [line results](line_results.tsv) share stable system IDs. Look up each ID in [Systems](systems.tsv). Join by system and tablet ID, then by reference row for lines.

Use `model_name` for display and the original ID for joins. The line results use IDs alone to keep the file small. In the frozen scorer files, `e24` denotes Reader 1.0 and `w` denotes the five-period reader.

For a [single-photo comparison](primary_only.json), we exclude the same 34 objects with additional envelope photos from every system.

Sign error rate counts edits across the whole object per visible reference sign, ignoring line breaks. Sign F1 aligns lines first. Restored signs can count toward precision. Recall measures visible signs only.

An eligible reference line has at least four signs, all visible and legible. It may contain gaps or damaged but readable signs. An exact line matches the sequence of sign IDs after ignoring predicted `x` marks. Surface labels and word readings need not match. A numeral line contains an explicit number such as `3(DISZ)`.

Use `line_results.tsv` for analysis. Leave `lines.tsv` unchanged as the scorer uses it to align reference rows.

[Scores by reference length](by_length.tsv) separate short and long texts by period and cohort. SER weights each reference sign equally, so long texts can shift the pooled score.

Earlier readers use their own vocabularies with Reader 1.0’s target-period decoder. Their scores measure transfer under shared settings. [Training links](training_links.tsv) breaks down possible overlap by period. Links include matching IDs, aliases and related records. They do not establish that an image was sampled.

The two TRACCERR v4 rows use the same Q6_K weights and primary photos. T2 uses the published whole-tablet prompt 0. The custom prompt requests ATF. [Generation settings](traccerr_settings.json) identify each prompt. [Output diagnostics](traccerr_outputs.tsv) record token counts, repeated lines and formatting repairs by object. All outputs count, including the 333 T2 and 295 custom responses that reached 2,048 tokens. Repeated text can push SER above 100%.

[NabuOCR output diagnostics](nabu_outputs.tsv) give the longest runs of identical lines on one surface and repeated signs in a line. `cap` marks the 3,072-token limit. `dataset_listed` records public dataset membership. `near_listed` flags a linked record in that dataset. Individual training assignments are unknown. The `unlisted_primary` comparison excludes both flags and objects with additional envelope views.

The main scores include every output. [Matched subsets](nabu_matched.tsv) compare three systems on the same objects, grouped by NabuOCR’s token limit and input coverage.

[Paired comparisons](paired.tsv) subtract Reader 1.0 from each other system. Gains count lines only the other system reads exactly. Losses count lines only Reader 1.0 reads exactly. Rates are fractions. Lower SER is better.

The 95% intervals resample tablets within each period, using the same 20,000 draws across systems. They measure sampling variation only. To reproduce them, run `python paired.py benchmark-v1-public.zip paired.tsv` with NumPy installed.

## Try three tablets

From this folder with Python 3.12, request three CDLI photographs and their scholarly reference editions.
The cache and output belong outside this folder. Only `--fetch` makes network requests.

```sh
python -I -B prepare.py --starter --fetch --cache ../sources --out ../trial
```

Allow about six minutes. Expect **3/3 ready**. The examples are P020486 (Early Dynastic III),
P116040 (Ur III) and P382409 (Old Akkadian), chosen for source availability.
They check the workflow. Use a full period to compare readers.

[Read and score the three tablets](EVALUATE.md#starter-run) or [prepare a period](EVALUATE.md#prepare-a-period).

## Check training overlap

Start with every `tablet_id` in [tablets.csv](tablets.csv). Read IDs as strings with a CSV parser. Some museum numbers contain commas. Check training photographs, text and development data against both ID columns in [possible_matches.csv](possible_matches.csv).

| Category | How to use the link |
| --- | --- |
| `same_object` | Hold out the linked record too. A catalogue cross-reference or object review connects the two IDs. |
| `near_verbatim` | Check for a copied edition or nearly identical text. Record any training overlap. Distinct objects can carry the same text. |
| `museum_link` | Check collection, accession series and joins. Number matches can cross collections. |
| `parallel` | A composition or passage is shared. Independent manuscripts may legitimately appear in training. |

Each pair shows its strongest indication in table order. `in_benchmark` marks a second benchmark ID. Check both directions. `earlier_exclusion` reports whether the linked ID was withheld in the original four-period study, which also withheld some parallels.

Links are incomplete. The 200 newly edited Middle Babylonian objects passed separate identity and text checks. Catalogue URLs are leads. Report unresolved matches or unavailable training data as unknown.

## Citation and reuse

**Suggested citation**

Hendrick, Matt. 2026. *Cuneiform Explorer: Automated Cuneiform Transcription, Search and Evaluation*. Version 1.0. https://cuneiformexplorer.org/

For the ten-period photo benchmark, include the archive
SHA-256 and identify the systems and subset you compared.

- The project's original scores and factual manifests use [CC0 1.0](licences/CC0-1.0.txt).
- The project scripts and scorer use the [MIT licence](licences/MIT.txt).
- This guide and the examples use [CC BY 4.0](licences/CC-BY-4.0.txt).
  Credit [Matt Hendrick](https://github.com/matt-hendrick)
  and indicate changes.

CDLI, eBL and collection materials retain their source terms. Use [credits.csv](credits.csv) to cite scholarly reference editions and primary photographs separately by `tablet_id`. eBL lists contributors by role. CDLI’s catalogue author and ATF source are separate fields. Collection photography teams are credited at collection level only. Blank fields mean no attribution was established. Follow the provider links for full citations and terms. The included Oracc Global Sign List uses CC0.

### Wrong-tablet control

[Sign F1 by period](wrong_tablet_summary.tsv) measures how much still matches after swapping readings between different tablets from the same period, paired by visible sign count. All systems use the [same swaps](wrong_tablet.tsv). To reproduce the control, score each prediction_id reading under its tablet_id.
