# Research notebook

Selected experiments on reading cuneiform photographs. L numbers refer to the earliest studies, dated by their first surviving records. F numbers refer to subsequent findings. The results describe the readers and samples used at the time.

The [archive](archive.json) preserves evidence excerpts, decisions, study IDs and corrections. [Topics](topics.json) groups each record by the question studied. [Activity](activity.json) distinguishes co-author credits, named development branches and recorded study assignments. Named assignments begin on December 13.

[Early run history](history.tsv) records sign scores from November 21 to December 15. Compare runs on the same photographs with the same reference access. Rows marked `gold` used reference information. Dates marked `by` are the latest possible dates. The archive excludes wrong-tablet controls, undated or unassigned runs and evaluations covering less than 90% of a validation or test set.

Match `finding_ids` to [experiment records](index.json). A dash means there is no verified experiment link. Blank fields indicate unavailable settings. SHA-1 hashes identify the reader, language model and crop manifest. For combined runs (`spliced`), settings may describe only part of the output.

In beam search, `lm_alpha` weights the language model, `lm_beta` rewards length and `lm_blank` penalizes blanks. A value of 1 in `lm_cross_line` carries context across lines.

## Comparing readers on the same photographs

The first three scores cover the nine Explorer periods. The final score isolates Ur III. Earlier readers include specialists applied outside their training period. OB, MB and NB refer to Old, Middle and Neo-Babylonian. The two short runs continued earlier training. Reader 1.0 was trained separately.

Lower sign error is better. Sign F1 balances precision and recall. The exact line rate counts complete matches among eligible lines. Possible training overlap includes indirect matches.

| Trained | Reader | Sign error | Sign F1 | Exact lines | Overlap / 2,480 | Ur III error | Overlap / 458 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2026-11-24 | Old Babylonian | 70.60% | 37.95% | 5.40% | 331 | 54.85% | 204 |
| 2026-11-26 | Neo-Babylonian | 67.43% | 42.90% | 3.62% | 585 | 78.26% | 204 |
| 2026-11-27 | Ur III | 79.96% | 27.61% | 6.71% | 292 | 37.45% | 292 |
| 2026-11-28 | Middle Babylonian | 72.88% | 35.02% | 2.75% | 331 | 69.10% | 204 |
| 2026-11-29 | Neo-Assyrian | 65.84% | 45.13% | 3.94% | 862 | 83.04% | 204 |
| 2026-11-30 | OB fine-tune | 54.50% | 55.83% | 12.12% | 711 | 41.12% | 292 |
| 2026-11-30 | MB fine-tune | 54.79% | 55.47% | 11.46% | 711 | 41.84% | 292 |
| 2026-11-30 | NB fine-tune | 54.87% | 55.92% | 11.42% | 711 | 43.25% | 292 |
| 2026-12-07 | Five periods (W) | 42.71% | 67.28% | 22.04% | 940 | 31.83% | 284 |
| 2026-12-15 | Ten periods · 2 epochs | 43.13% | 66.84% | 23.64% | 0 | 31.63% | 0 |
| 2026-12-18 | Ten periods · 4 epochs | 41.56% | 68.29% | 25.57% | 0 | 30.67% | 0 |
| 2026-12-21 | Reader 1.0 | 39.61% | 70.35% | 29.86% | 0 | 28.93% | 0 |

Check the [readers](../benchmark/systems.tsv), [per-tablet scores](../benchmark/counts.tsv), [training links](../benchmark/training_links.tsv), [wrong-tablet controls](../benchmark/wrong_tablet_summary.tsv) and [totals](../benchmark/summary.json). [F-1330](#f-1330) covers all ten periods, including Early Dynastic III.

## Findings

### F-1390

**Yale catalogue leads revealed existing readings** · 2026-12-28 · Mixed

A missing transcription in the main catalogue might conceal an edition in another source.

Of 2,110 Yale objects outside the release, 883 had a known reading. ORACC accounted for 880, print editions for two and BDTNS for one. Another 34 remained possible matches and 1,193 had catalogue information alone.

A catalogue-only record is a candidate for further checking. It cannot establish that nobody has published a reading.

[F-1338](#f-1338) · [F-1347](#f-1347) · [Database of Neo-Sumerian Texts](https://bdtns.cesga.es/) · [Oracc JSON Downloads Page](https://oracc.museum.upenn.edu/json/)

### F-1389

**Better word search reduced the benefit of a commodity filter** · 2026-12-28 · Negative

Extracting items separately might find commodity lines missed by the release word models.

Adding the filter raised line coverage by 2.5 points for Ur III and 3.8 for Old Babylonian on the evaluation half, while precision fell by 21.8 and 10.9 points respectively. Only 29 Ur III lines were found exclusively by the filter across the full sample, down from 230 with the older word model.

Evaluate a new search feature against the current alternative. Much of the earlier advantage disappeared when the word readings improved.

[F-0195](#f-0195) · [F-0460](#f-0460) · [F-1353](#f-1353)

### F-1388

**Large local gains made a small difference overall** · 2026-12-28 · Mixed

Correcting a handful of difficult edges might materially improve the entire collection.

Including all 403 unchanged tablets alongside the seven changed ones moved average per-tablet sign F1 from 72.828% to 72.883%.

Report both the affected tablets and the complete sample. They answer different questions about the value of the change.

[F-1387](#f-1387)

### F-1387

**Seven left edges benefited from rotation** · 2026-12-28 · Mixed

A selective orientation change might recover edge inscriptions missed by the usual view.

Among 410 check tablets the rule changed seven left edges. It gained 105 matched signs with an interval from 28 to 204, added 31 unmatched signs and gained four exact lines with an interval from zero to ten.

The effect was concentrated on a few edges. There is clearer evidence for recovering signs than for completing lines.

[F-0639](#f-0639) · [F-1388](#f-1388)

### F-1386

**A scale adjustment stopped loops by nearly silencing the reader** · 2026-12-28 · Mixed

An estimate from the opposite face might correct implausibly high line counts on the reverse.

On 19 selected Old Babylonian crops, limiting the estimated rows removed all eight severe repetitions. The eight reverses went from 843 signs to nine, all nine on one tablet. Two previously blank crops gained 16 signs.

A rule can remove a visible defect by suppressing real writing along with it. Without reference text, the net effect on accuracy remains unknown.

[F-0228](#f-0228) · [F-1384](#f-1384)

### F-1384

**Separating photo panels stopped some repetitions and introduced others** · 2026-12-28 · Mixed

Narrow spaces between images could make the reader treat several views as one and repeat long sequences.

After splitting 41 suspect photographs, six Old Babylonian tablets lost runs of at least 20 identical signs. On P251784 a run fell from 289 to three. Two other tablets acquired new runs of 67 and 27.

These changes were measured without a reference reading. Counting repetitions alone cannot tell which segmentation recovered more text.

[F-1326](#f-1326) · [F-1386](#f-1386)

### F-1383

**A longer generation allowance amplified repetition** · 2026-12-28 · Negative

The output limit might have cut off useful text from TRACCERR.

Extending all 333 capped results into the remaining 8,192-token context increased edit counts on 274 and left 59 tied. No case improved. Exact lines stayed unchanged while full sign error rose to 238.24%.

Longer outputs did not recover truncated readings in this configuration. Preserve the original comparison and treat this as a sensitivity check.

[F-1367](#f-1367) · [F-0893](#f-0893) · [Qwen3-VL-8B-Instruct-Cuneiform-v4](https://huggingface.co/TRACCERR/Qwen3-VL-8B-Instruct-Cuneiform-v4)

### F-1382

**Exporting editable readings preserved the numeral sequences** · 2026-12-28 · Positive

Writing readings from four additional periods to ATF and reading them back might lose signs or change numbers.

Across 3,281 tablets, 45,571 lines and 386,991 signs survived the round trip without readback errors. The export retained 30,614 numeric word readings and declined two Late Babylonian cases.

The exported text preserved what the reader supplied. Accuracy against the clay remains a separate question.

[F-0850](#f-0850) · [F-1140](#f-1140)

### F-1381

**Few unmarked Old Akkadian faces triggered a column split** · 2026-12-28 · Mixed

A selector developed on known column layouts might damage readings on tablets without numbered columns in their editions.

Only four of 145 fresh sides triggered a split across 82 development objects. Both approaches recovered 113 of 425 exact lines and 2,163 of 3,172 ordered signs. Unmatched signs increased by six.

The rule seldom intervened on these examples. Absence of column labels does not prove a single-column layout, and four switches give little evidence about safety elsewhere.

[F-1369](#f-1369) · [F-1082](#f-1082)

### F-1372

**How much changes with the wrong photograph?** · 2026-12-28 · Positive

A reader driven by the image should lose substantial accuracy when paired with another tablet of similar length from the same period.

On the same 2,480 tablets, sign F1 fell from 70.35% to 11.14% for Reader 1.0 and from 35.45% to 9.41% for the eBL detector with our line grouping. TRACCERR with its published prompt fell from 8.80% to 5.83% and NabuOCR from 7.88% to 7.14%.

Reader 1.0 showed the largest dependence on the correct tablet in this fixed exchange. The remaining credit illustrates how often unrelated readings can share familiar signs.

[F-1331](#f-1331) · [F-1367](#f-1367) · [F-0194](#f-0194) · [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608) · [NabuOCR: Neural Cuneiform Transliteration](https://huggingface.co/boatbomber/NabuOCR) · [Qwen3-VL-8B-Instruct-Cuneiform-v4](https://huggingface.co/TRACCERR/Qwen3-VL-8B-Instruct-Cuneiform-v4)

### F-1370

**The original adapter could still repeat a line** · 2026-12-28 · Inconclusive

Running the original TRACCERR adapter might eliminate repetitions seen with a quantized release.

With the same published prompt on three development photographs, the adapter stopped after 171 tokens on P235096 where the quantized reader reached 2,048. On P105513 both reached the limit and the adapter repeated one line 24 times.

The adapter changed some generations and still exhibited repetition. Three cases cannot establish which version is more accurate overall.

[F-1367](#f-1367) · [F-1383](#f-1383) · [Qwen3-VL-8B-Instruct-Cuneiform-v4](https://huggingface.co/TRACCERR/Qwen3-VL-8B-Instruct-Cuneiform-v4)

### F-1369

**Splitting recovered Old Akkadian lines but added noise** · 2026-12-28 · Mixed

A fixed layout rule could recover text from marked development examples outside Early Dynastic III.

On 36 marked sides, exact lines of at least four signs rose from 29 to 61 of 357. The change added 637 ordered matches and 187 unmatched signs. On 11 unmarked sides selected for a switch it lost six matches.

The photo-based choice of which tablets to split remains important even when the gain on known column layouts is large.

[F-0404](#f-0404) · [F-1237](#f-1237) · [F-1318](#f-1318)

### F-1367

**The prompt changed a vision-language reader’s results** · 2026-12-28 · Mixed

Using the instructions from TRACCERR’s whole-tablet examples might improve its readings.

Across 2,629 primary photographs the quantized v4 reader’s sign error fell from 151.62% to 142.79%. Exact lines rose from 275 to 354 of 20,152. Both runs allowed 2,048 generated tokens.

Insertions can push sign error above 100%. The prompt mattered even with the same weights, so the comparison describes these particular runs.

[Methods and measurements](experiments/F-1367.md) · [F-1383](#f-1383) · [F-0893](#f-0893) · [Qwen3-VL-8B-Instruct-Cuneiform-v4](https://huggingface.co/TRACCERR/Qwen3-VL-8B-Instruct-Cuneiform-v4)

### F-1365

**How did Reader 1.0 fare on the Yale test?** · 2026-12-27 · Mixed

An external test requiring surface-aware readings could measure what survives beyond the project’s own scoring convention.

With the first plate and supplied period, Reader 1.0 matched 11,390 of 21,379 positions across all 178 CraigVG test tablets, or 53.28%. Six unsupported objects scored empty. On 17 supported tablets outside our benchmark with no detected training link, accuracy was 42.41% against 7.60% for the template.

All 17 were Old Babylonian. This small subset is useful for a transfer check. Its score should be interpreted under the Yale rules, separately from sign error in our benchmark.

[F-1364](#f-1364) · [F-1310](#f-1310) · [Cuneiform Photo Transliteration Benchmark](https://github.com/CraigVG/cuneiform-photo-transliteration-bench/tree/8a0e0a0a9c3ee80751fb414079c39d2df2aaae19)

### F-1364

**Genre alone explained little of the Yale development result** · 2026-12-27 · Positive

Common wording in similar documents might explain much of the reader’s apparent success on an external task.

Using the first plate and a supplied period on 45 Yale development objects, Reader 1.0 matched 63.23% of aligned positions under the CraigVG scorer. A genre template scored 8.19% and unrelated readings from the same genre averaged 6.49%.

The reader used information specific to the tablet. Only six development objects lacked detected training links, which limits conclusions about unfamiliar material.

[F-1363](#f-1363) · [F-1365](#f-1365) · [F-1372](#f-1372) · [Cuneiform Photo Transliteration Benchmark](https://github.com/CraigVG/cuneiform-photo-transliteration-bench/tree/8a0e0a0a9c3ee80751fb414079c39d2df2aaae19)

### F-1363

**A five-pixel difference reversed two Yale plates** · 2026-12-27 · Negative

Sorting panels by their top edge could reverse the conventional order of a horizontal photograph.

On 44 supported Yale development tablets, four of 88 crops overlapped the opposite reference region by more than 91%. On P306655 and P305744 the right panel started just five pixels higher than the left.

When two panels occupy the same horizontal band, a tiny difference in height can dominate the assignment. Check the collection’s layout convention first.

[F-0041](#f-0041) · [F-1364](#f-1364) · [Cuneiform Photo Transliteration Benchmark](https://github.com/CraigVG/cuneiform-photo-transliteration-bench/tree/8a0e0a0a9c3ee80751fb414079c39d2df2aaae19)

### F-1360

**Confidence remained useful without word readings** · 2026-12-27 · Positive

A scale learned from sign matches could give better probability estimates than the reader’s raw certainty alone.

In five rounds holding out different tablets, calibrated probabilities reduced average squared prediction error in all four periods tested. In Achaemenid the error fell from 0.110 to 0.091 and in Old Akkadian from 0.175 to 0.165.

The estimate concerns whether the sign reading is correct. It says nothing about the accuracy of a marker’s position on the image.

[F-0610](#f-0610) · [F-1354](#f-1354)

### F-1357

**How close were photo highlights on Neo-Assyrian tablets?** · 2026-12-27 · Mixed

Sign boxes from independent annotations could check whether an approximate area contained the intended writing.

On 57 tablets, highlighted regions contained 840 of 867 comparable sign centers. Adjacent regions also contained 746. Individual sign points landed in 586 intended boxes, in 174 other boxes alone and outside any box 107 times.

The comparison favored uniquely matched signs. A highlighted region helps locate a passage, while neighboring signs can still make precise identification difficult.

[F-0038](#f-0038) · [F-1354](#f-1354) · [Cuneiform Digital Library Initiative](https://cdli.earth) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-1355

**Near matches helped less in the full collection** · 2026-12-27 · Mixed

The earlier gain from allowing a one-sign difference might survive a much larger search space.

For the same 172 queries with Reader 1.0, correctly located passages in the first five rose from 34 to 39 within Neo-Babylonian. Across all periods they rose from 29 to 31. The wider search also returned 55 additional suggestions without judgments.

A feature that helps a focused search can add considerable review work across a collection. Unjudged suggestions could still contain useful parallels.

[F-0422](#f-0422) · [F-0461](#f-0461) · [F-0969](#f-0969)

### F-1354

**Locating a line is easier than pointing to an individual sign** · 2026-12-27 · Mixed

Even approximate positions might guide a reader to the right line on the clay.

Across 50 matched rows on 14 annotated eBL objects, 39 predictions located the correct row within half a detector height, versus six for the best comparison. Individual sign points landed in 159 of 252 independent boxes.

Widening the highlighted area also includes neighboring lines. A useful navigation cue still needs visual checking for the particular sign.

[F-0294](#f-0294) · [F-1357](#f-1357) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-1353

**Ur III month names were easier to recover than year formulas** · 2026-12-27 · Mixed

The newer reader might support date searches despite uncertainty in the full wording of a year.

On 245 development tablets, 150 of 189 proposed month names matched exactly. Of 160 extracted year formulas, 87 matched the wording exactly. The reader suggested a catalogue year for 139 and got 123 right. Exchanging references left six month names and one full year formula correct.

A regnal year can guide discovery when parts of the formula are missing. Check the wording separately before quoting it.

[Methods and measurements](experiments/F-1353.md) · [F-0195](#f-0195) · [F-1389](#f-1389)

### F-1349

**More than 7,000 tablets with automated readings had prior editions** · 2026-12-27 · Mixed

How often did further catalogue checks identify a reading beyond the initial ORACC search pilot?

In the December 27 audit of 44,723 tablets, ORACC links rose from 4,108 to 5,774 after checking identifiers, periods and sign sequences. Including CDLI, BDTNS and eBL brought the total with known readings to 7,082.

A link identifies a reading of the object. It does not establish which photographed surfaces the edition covers or whether the reading is searchable in Explorer.

[F-1347](#f-1347) · [F-1344](#f-1344) · [F-1390](#f-1390) · [Oracc JSON Downloads Page](https://oracc.museum.upenn.edu/json/) · [Cuneiform Digital Library Initiative](https://cdli.earth) · [Database of Neo-Sumerian Texts](https://bdtns.cesga.es/) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-1347

**A catalogue match is only the start of linking editions** · 2026-12-27 · Mixed

Some photographs with automated readings might already have searchable editions in ORACC.

Of 44,723 earlier readings, 7,238 identifiers matched ORACC records with adjacent sign pairs. A narrower review of 25 projects retained 3,548 Neo-Assyrian and 560 Old Babylonian tablets after checking identity, period and other source information.

Forty-eight tablets gained their first searchable pair through the reviewed editions. The broader identifier count includes candidates that still need reconciliation.

[F-1344](#f-1344) · [F-1346](#f-1346) · [F-1390](#f-1390) · [Oracc JSON Downloads Page](https://oracc.museum.upenn.edu/json/)

### F-1346

**Adding an independent edition nearly doubled searchable sign pairs** · 2026-12-27 · Positive

ORACC editions might supply sequences a photograph reader missed on the same objects.

On 627 Old Babylonian tablets the existing 24,858 distinct combinations of tablet and adjacent sign pair gained another 22,828 across 594 objects. A conservative spelling comparison still added 19,130 across 589.

These are additional routes to finding relevant tablets. The edition may also draw on material outside the particular photograph.

[F-0586](#f-0586) · [F-1104](#f-1104) · [F-1344](#f-1344) · [Oracc JSON Downloads Page](https://oracc.museum.upenn.edu/json/)

### F-1344

**An outside edition supplied text for nearly empty readings** · 2026-12-27 · Positive

A tablet returning only isolated signs might still have substantial text in another scholarly resource.

Twenty Old Babylonian objects with only isolated signs in 67 lines had matching populated editions in the Digital Corpus of Cuneiform Lexical Texts. P229388 had three automated lines alongside 28 edition rows with words.

Nineteen of these objects were lexical texts. Linking to the edition helps readers assess difficult material without assuming every edited line is visible on that photograph.

[F-0090](#f-0090) · [F-1346](#f-1346) · [F-1347](#f-1347) · [Oracc JSON Downloads Page](https://oracc.museum.upenn.edu/json/)

### F-1338

**A catalogue reference can point to an existing reading** · 2026-12-27 · Mixed

A tablet missing a digital transliteration might already have a printed edition.

Of 27 Yale photographs in a pilot, 11 had primary citations. Two had printed readings, including San Nicolò’s 1951 editions of P295288 and P296454.

Distinguish a bibliographic pointer from a verified reading. Missing digital text cannot establish that a tablet has never been read.

[F-1327](#f-1327) · [Database of Neo-Sumerian Texts](https://bdtns.cesga.es/)

### F-1333

**Could the published tablet list explain NabuOCR’s results?** · 2026-12-27 · Inconclusive

Tablets listed in the published dataset might give NabuOCR an unusual advantage over similar unlisted objects.

Across 227 pairs matched by period, text length and damage, NabuOCR sign F1 was 15.30% on listed tablets and 13.64% on the others. Reader 1.0 showed a larger gap of 3.14 points on the same pairs.

Listed objects may simply be easier to read. Listing alone cannot establish training exposure, and this comparison found no clear extra advantage specific to NabuOCR.

[F-1331](#f-1331) · [F-0048](#f-0048) · [NabuOCR: Neural Cuneiform Transliteration](https://huggingface.co/boatbomber/NabuOCR)

### F-1331

**NabuOCR recognized some features of the right image** · 2026-12-27 · Mixed

If NabuOCR used the photograph, exchanging predictions between similar tablets should reduce its score.

Across 2,629 tablets sign F1 fell from 7.66% to 6.98% after swapping outputs. The paired interval for the advantage of the right image was 0.51 to 0.86 points. Exact lines fell from 13 to seven of 20,152.

The effect was small but measurable for signs. Eleven of the 13 complete lines were recurring phrases, and the difference in exact lines remained uncertain.

[Methods and measurements](experiments/F-1331.md) · [F-1333](#f-1333) · [F-1372](#f-1372) · [NabuOCR: Neural Cuneiform Transliteration](https://huggingface.co/boatbomber/NabuOCR)

### F-1330

**Reader 1.0 recovered 1,488 more exact lines than W** · 2026-12-27 · Positive

A ten-period reader could recover more complete lines than the earlier five-period reader W on the same photographs.

Across all 2,629 tablets sign error fell from 45.60% to 42.22% and sign F1 rose from 65.23% to 68.55%. Exact lines rose from 4,032 to 5,520 of 20,152. W alone recovered 943 lines and Reader 1.0 alone recovered 2,431.

W had training links to 940 tablets, including 487 direct identifiers. Different error patterns suggest complementary readings, although this comparison cannot tell us how to choose between them.

[Methods and measurements](experiments/F-1330.md) · [F-0634](#f-0634) · [F-0714](#f-0714) · [F-1327](#f-1327)

### F-1329

**Dense columns accounted for most Early Dynastic III errors** · 2026-12-27 · Negative

Could a few long, densely written tablets explain the reader?s difficulties with Early Dynastic III?

Of 149 benchmark tablets, 29 had at least four marked columns on one face. They accounted for 8,066 of 12,893 sign edits. Reader 1.0 omitted 2,157 of the 2,453 reference lines on those 29 tablets.

Even setting aside the seven longest texts left an 80.5% sign error rate. Length, layout and historical subdivision varied together, so the comparison cannot isolate the effect of columns.

[F-1327](#f-1327) · [F-1237](#f-1237) · [F-1318](#f-1318)

### F-1327

**Which difficult tablets belong in a benchmark?** · 2026-12-27 · Mixed

A large error may reveal a photograph that cannot support the reference reading.

Review of 1,812 photographs removed five cases with missing necessary views from 2,634 candidates. The resulting benchmark contains 2,629 tablets across ten periods.

Keep difficult tablets when the evidence is present. A low score alone does not establish a defect in the reference.

[F-0005](#f-0005) · [F-1330](#f-1330)

### F-1326

**Two faces entered the reader as one image** · 2026-12-27 · Negative

A photograph containing both faces might yield only one crop if the gap between panels was too narrow.

P387882, P215302 and P222170 each produced one region covering at least 92% of the image. Reducing the distance over which nearby marks were joined separated the two panels on P387882. On P215302 a face still joined an edge.

These are genuine reading failures on usable photographs. They belong in the benchmark and provide concrete examples for improving segmentation.

[F-0870](#f-0870) · [F-1327](#f-1327) · [F-1384](#f-1384)

### F-1318

**Old Akkadian omissions clustered on a few tablets** · 2026-12-27 · Mixed

Wrong reading order might explain most lost lines on tablets with columns.

Twenty-one column-marked tablets accounted for 387 of 585 omitted lines. Even allowing free reordering could match only 744 of 1,831 visible signs, against 563 actually recovered.

Reordering alone cannot supply the missing signs. Revisit image segmentation before trying to rearrange the output.

[F-1237](#f-1237) · [F-1369](#f-1369)

### F-1317

**Old Akkadian gains concentrated in lines containing numbers** · 2026-12-27 · Positive

Better recognition of numeric signs might account for a large share of newly complete Old Akkadian lines.

On 150 tablets, 140 administrative, Reader 1.0 recovered 222 exact lines against 71 for W. Exact lines containing numerals rose from 11 to 123 of 535. Correctly matched numeral components rose from 64 to 681 of 1,390.

The stronger result on numerical lines is important for accounts. Component matches still leave room for errors in the value or unit.

[F-1140](#f-1140) · [F-1316](#f-1316) · [F-1318](#f-1318)

### F-1316

**Old Assyrian gains extended beyond the new sign inventory** · 2026-12-27 · Positive

The ten-period model’s advantage might come mostly from signs the five-period reader could never emit.

On 150 Old Assyrian tablets exact lines rose from 289 for W to 979 for Reader 1.0. Of 727 newly exact lines, none required a sign outside W’s normalized vocabulary. Another 37 lines were exact only for W.

The earlier reader had the necessary sign inventory. The gain involved using those signs more successfully in context on these photographs.

[F-1079](#f-1079) · [F-1317](#f-1317) · [F-1330](#f-1330)

### F-1313

**The benchmark and the Explorer draw on different photograph collections** · 2026-12-27 · Mixed

A period score might be less representative of the material being read in the Explorer than the period name suggests.

In a Neo-Babylonian comparison, only 46 of 538 benchmark inputs came from CDLI. Among 6,323 earlier Explorer readings for the period, 6,319 used CDLI photographs. A separate CDLI validation set also differed in archive composition.

Use the benchmark to compare readers on fixed material. Estimating performance for a particular archive requires checking how closely the photographs and genres match.

[F-0088](#f-0088) · [F-0907](#f-0907) · [F-1312](#f-1312) · [Cuneiform Digital Library Initiative](https://cdli.earth)

### F-1312

**Astronomical texts accounted for most Late Babylonian gains** · 2026-12-27 · Mixed

The overall gain on Late Babylonian tablets might reflect a strong result in one genre.

On 149 tablets Reader 1.0 recovered 216 exact lines against 129 for W. Astronomical texts supplied 77 of the additional 87. Sign F1 rose by 16.70 points on the 104 astronomical objects and by 0.57 on the remaining 45.

This genre split was examined after scoring. Applying the overall improvement to legal texts or another collection would assume a similar mix of texts.

[F-0907](#f-0907) · [F-1313](#f-1313) · [F-1330](#f-1330)

### F-1310

**A complete line can be assigned to the opposite face** · 2026-12-26 · Mixed

An exact transcription might still lead someone to the wrong side of the tablet.

In a ten-period audit before the final photograph review, 201 of 5,257 comparable exact lines had opposing face labels across 86 objects. Only one sequence also appeared on the other reference face.

The discrepancy can originate in the crop, catalogue convention or edition. Show the supporting image alongside an exact reading whenever possible.

[F-0036](#f-0036) · [F-1256](#f-1256) · [F-1326](#f-1326)

### F-1306

**New editions tested readings made before the text was available** · 2026-12-26 · Positive

A fresh group of Middle Babylonian editions could reveal whether previously generated readings held up against newly available reference text.

On 200 photographs chosen before scoring, Reader 1.0 recovered 315 of 2,000 complete lines and achieved 63.03% sign F1. The eBL sign detector with our grouping method recovered four complete lines at 26.59% sign F1.

These photographs tested a realistic discovery workflow. Since 198 came from Nippur, the result says more about that archive than about every Middle Babylonian collection.

[F-0907](#f-0907) · [F-1005](#f-1005) · [F-1330](#f-1330)

### F-1293

**A downloadable CPU reader reproduced aggregate accuracy** · 2026-12-26 · Mixed

Running the portable reader on an ordinary processor might change which lines it recovered.

Across 1,395 matched primary photographs, CPU and GPU sign F1 were 67.2411% and 67.2402%. Of 11,665 eligible lines, 2,883 were exact for both, 46 for CPU alone and 42 for GPU alone.

The aggregate scores were very close. For a specific line, record which implementation produced the transcription. The comparison excluded cases with extra envelope photographs.

[F-1306](#f-1306) · [F-1330](#f-1330)

### F-1291

**A promising corpus can depend on a few very long tablets** · 2026-12-26 · Mixed

Counting visible signs alone might exaggerate the diversity available for a new period.

Ebla supplied 107,642 candidate signs from 387 groups, but 62,243 came from only 38 tablets in two publication volumes. In Middle Assyrian, holding out the KAJ publication series would leave 55 of 182 groups for training.

Plan the split by publication and object before estimating how much material can support a new reader. A large sign count may cover a narrow range of documents.

[F-0090](#f-0090) · [F-0907](#f-0907)

### F-1289

**Language context recovered a thousand more complete lines** · 2026-12-26 · Mixed

Favoring likely sign sequences would resolve visually ambiguous readings.

On 1,510 development tablets from ten periods, the same reader with context gained 1,137 exact lines and lost 119. The total rose from 3,188 to 4,206 of 14,153. It matched 183 fewer explicit numeral signs, even as exact lines containing numerals rose from 978 to 1,234.

Context made whole passages more readable while weakening some quantitative evidence. Check numbers against the photograph.

[Methods and measurements](experiments/F-1289.md) · [F-0194](#f-0194) · [F-0815](#f-0815)

### F-1288

**Similar overall scores concealed different successful readings** · 2026-12-26 · Mixed

Did W and Reader 1.0 recover the same lines on the original five periods?

Among 5,278 eligible lines on 743 tablets from an earlier comparison, both recovered 937 exactly. Reader 1.0 alone recovered another 310 and W alone another 277. On P373080 each got 11 lines right, with just seven in common.

These archived runs used different decoding and sometimes different views. The counts show room for improvement if a selector can identify the better reading without seeing the reference.

[F-0127](#f-0127) · [F-0279](#f-0279) · [F-1330](#f-1330)

### F-1283

**Six extra epochs gained 427 exact lines and lost 448** · 2026-12-26 · Inconclusive

Would extending Reader 1.0 training from 24 to 30 epochs recover more complete lines?

On 1,360 development tablets from the nine Explorer periods, exact lines fell from 4,151 to 4,130 of 11,746. The paired 95% interval for the change was −0.71 to +0.36 percentage points. Sign F1 edged up from 73.05% to 73.16%.

The later checkpoint read different lines correctly without a clear net advantage. Reader 1.0 kept the 24-epoch model.

[F-0209](#f-0209) · [F-1288](#f-1288)

### F-1258

**Writing sign names saved space in a vision-language model** · 2026-12-25 · Positive

A compact representation might reduce the risk of truncating long readings while preserving distinctions between signs.

For the PaddleOCR vision-language tokenizer, sign names used about 11.84 million tokens across 115,347 training examples against 20.17 million for joined glyphs with literal fallback. With the reader’s vocabulary limits, 20 name-based examples exceeded 1,024 tokens, compared with 1,024 glyph-based examples.

The format can change how much of a tablet fits in an answer. This measured token use without training or testing a new reader.

[F-0052](#f-0052) · [F-1383](#f-1383) · [TabletVLM: End-to-End Cuneiform Tablet Transcription with a Spatially Grounded Vision Language Model](https://arxiv.org/abs/2611.35339)

### F-1256

**Repeated disagreements on both faces can flag a possible swap** · 2026-12-25 · Mixed

A strong reciprocal match to the opposite face might distinguish a reversed label from isolated recognition errors.

Of 147 Late Babylonian and 141 Neo-Babylonian development objects, ten and eight respectively improved on both faces when labels were exchanged. Each required a distinctive run of four signs on the opposite face.

Only 61 and 51 objects respectively had enough information on both sides to make this test useful. A flagged pair still needs verification from the photograph.

[F-0015](#f-0015) · [F-0646](#f-0646) · [F-1310](#f-1310)

### F-1237

**Wide tablets benefited from more strips in training examples** · 2026-12-25 · Mixed

Allowing up to eight column strips instead of four might recover writing on wide faces.

On 66 training sides, 65 Early Dynastic III, exact lines rose from 269 to 473 of 1,983. The reader also produced 1,245 additional unmatched signs.

The training examples suggest a way to recover long accounts. Independent photographs are needed to measure the trade against added errors.

[F-0928](#f-0928) · [F-1318](#f-1318) · [F-1369](#f-1369)

### F-1179

**Rebuilding the Ur III word model recovered 549 more intact lines** · 2026-12-23 · Positive

Could adapting word reconstruction to Reader 1.0 recover whole lines without recognizing another sign?

On 245 Ur III validation tablets with the same predicted signs, training on 76,609 objects raised word F1 from 61.75% to 79.82%. Mapping the signs to older labels scored 76.60%. Compared with the original word model, intact lines matching on the correct surface rose from 879 to 1,428 of 2,390.

A large share of the word loss came after sign recognition. Correctly linked numerals increased from 294 to 703, but incorrect ones also increased from 37 to 56.

[F-0815](#f-0815) · [F-1176](#f-1176) · [Cuneiform Digital Library Initiative](https://cdli.earth)

### F-1176

**Old Babylonian words improved when the model learned the new spelling conventions** · 2026-12-23 · Positive

Could retraining the word model on the current sign labels outperform translating those labels into the older conventions?

On 197 Old Babylonian validation tablets with Reader 1.0 sign predictions fixed, word F1 reached 51.44% after retraining and 49.61% with the older mapping. The paired gain was 1.83 points, with a 95% interval of 0.82–2.83. W reached 53.06% on its own signs.

Retraining closed part of the gap. Several aspects of the word model changed together, so the comparison cannot isolate which change helped.

[F-0299](#f-0299) · [F-1179](#f-1179)

### F-1148

**One tablet determined the apparent benefit of rearranging columns** · 2026-12-22 · Negative

A reader might already have found the signs of both columns in the wrong order.

Dividing 17 marked faces at their midpoint and reordering the output lowered total edits from 857 to 761. Removing K.4834 reversed the effect, from 579 edits to 684. Across the 17 faces exact lines fell from 11 to one of 43.

A lower total edit count hid the loss of intact lines. The proposed change depended too heavily on one tablet to justify a general rule.

[F-1318](#f-1318) · [F-1369](#f-1369)

### F-1140

**A matching numeral glyph can leave the amount unresolved** · 2026-12-22 · Mixed

Counting recognized numeral signs might overstate how often a reader gives an explicit number.

In an earlier ten-period confirmation run on 1,417 scorable tablets, 7,221 of 14,538 visible numeric components matched by glyph. Of those matches, 4,566 predictions supplied only a bare sign. Across the sample, 2,633 aligned explicit readings agreed literally.

A bare sign can carry more than one value. For work on accounts, distinguish recognizing the mark from recovering the written value and interpreting its unit.

[Methods and measurements](experiments/F-1140.md) · [F-0815](#f-0815) · [F-0896](#f-0896) · [F-1122](#f-1122)

### F-1122

**A neighboring number exposed a systematic spelling conflict** · 2026-12-22 · Mixed

Low confidence might identify the readings where a numeral spelling and the sign label disagree.

In two Middle Babylonian samples, 194 of 197 disputed readings of one sign as 3(ban2) had the same quantity immediately following. Mean confidence on conflicts was 80.7%, against 79.4% for matched examples without a conflict.

Local repetition was more revealing than confidence in this diagnostic. The pattern alone cannot establish which number the clay carries.

[F-0815](#f-0815) · [F-0850](#f-0850)

### F-1104

**Two consistent spelling systems preserved existing searches** · 2026-12-22 · Positive

Separate indexes for alternate sign spellings could retrieve more of an edition without losing old matches.

Switching spelling systems outright lost 31.3% of literal Late Babylonian sign pairs. Keeping both preserved every original pair. The share of three-sign searches finding the corresponding Late Babylonian edition rose from 41.7% to 66.2%.

Search each spelling system separately. Combining fragments from incompatible conventions could create an apparent sequence neither source contains.

[F-0586](#f-0586) · [F-0969](#f-0969)

### F-1082

**Extra column cuts returned both missing and unsupported lines** · 2026-12-22 · Mixed

Choosing column cuts from the photograph could improve Early Dynastic III readings.

On 150 development tablets, changing 69 faces raised sign F1 from 31.66% to 36.23%. Exact lines rose from 107 to 145, while output lines with no corresponding reference rose from 411 to 508.

The additional 38 exact lines came with 97 more unsupported lines. The cost matters if a scholar must review every proposed reading.

[F-0928](#f-0928) · [F-1237](#f-1237) · [F-1381](#f-1381) · [SPAN: a Simple Predict & Align Network for Handwritten Paragraph Recognition](https://arxiv.org/abs/2102.08742)

### F-1079

**A longer training run recovered short line endings** · 2026-12-22 · Positive

A fully trained reader might finish lines where the early pilot stopped a sign or two short.

Across 5,208 eligible lines from the five additional periods, 53 such predictions became exact and five exact lines lost their endings. Old Assyrian accounted for 40 of the 53 repairs. False extensions also fell from 56 to 50.

The improvement concentrated in one period. Early Dynastic III still had more incomplete endings than before.

[F-0055](#f-0055) · [F-0712](#f-0712) · [F-1316](#f-1316)

### F-1012

**A second detection pass helped some sparse faces** · 2026-12-21 · Mixed

Rerunning detection on difficult photographs could provide enough sign locations to estimate reading scale.

On 672 objects from the five added periods, 223 of 1,336 faces needed another pass. Of those, 89 reached at least three detections. On their eligible lines the four-epoch reader matched 125 of 525 signs against 42 with unrelated images.

The recovered faces contained real information, yet only nine lines matched exactly. Counting detections alone overstates the benefit for complete readings.

[F-0024](#f-0024) · [F-0228](#f-0228) · [F-1005](#f-1005) · [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608)

### F-1005

**A sign detector can miss too many boxes for a full reading** · 2026-12-21 · Negative

Perfect classification of detected signs might be enough for a competitive detector-based reader.

Even allowing every detection to be labeled correctly, the available boxes fell short by 45,958 of 92,382 visible signs when counted by face. Excluding words containing counts still left a deficit of 32,661 of 77,953.

Improving sign classification cannot recover text for which the detector proposed no location. These estimates apply to one detector threshold and layout.

[F-0024](#f-0024) · [F-1012](#f-1012) · [F-1306](#f-1306) · [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608)

### F-0969

**One wildcard cannot express many spelling alternatives** · 2026-12-21 · Negative

Allowing an unknown sign in a search query might recover most matches gained by supporting alternative spellings.

Of 10,302 additional query and location pairs, 6,005 required more than a single wildcard. Queries capable of recovering the other 4,297 also produced 40,378 extra pairs, many involving different counts.

A targeted spelling alternative can be much more selective than replacing an arbitrary sign. Numerical differences warrant particular care.

[F-0586](#f-0586) · [F-1104](#f-1104)

### F-0942

**An apparent loss of Ur III numerals depended on the decoder** · 2026-12-21 · Mixed

A sign model tuned for another setting might distort comparisons of two image readers.

On 16 Ur III tablets, W recovered 203 explicit numeral components without language context, 144 with a shared language model and 205 with its own. Exact lines were 72, 56 and 82 respectively.

A common decoder can isolate one part of the system while understating the quality of a complete reader. The small diagnostic shows why both comparisons can matter.

[F-0597](#f-0597) · [F-1289](#f-1289)

### F-0928

**Texture helped count columns** · 2026-12-21 · Positive

Patterns in the photographed surface might distinguish writing from gaps better than shape alone.

On 189 marked Early Dynastic III sides, geometry alone gave the correct column count on 90. Adding texture raised that count to 124.

Counting columns is only a first step. A reader also needs the boundaries and the order of the text.

[F-1237](#f-1237) · [F-1369](#f-1369)

### F-0913

**Unrelated photographs could earn credit for restored signs** · 2026-12-20 · Negative

If the reader recovered damaged signs from the clay, correct photographs should outperform unrelated ones at those positions.

W received 252 matches among 6,682 aligned restored positions with the right photographs. After predictions were shifted to the next tablet within each group, it received 442 among just 3,214 positions. Reversing the shift gave 457 matches.

Alignment selects which fragments to compare, and common signs can agree by chance. Counting matches in restored text cannot establish visual recovery.

[F-0912](#f-0912) · [F-1372](#f-1372)

### F-0912

**Editorial restorations contributed little to the pooled sign score** · 2026-12-20 · Mixed

Allowing a prediction to match reconstructed text could inflate estimated precision.

Keeping the line alignment fixed and removing credit for restorations cost W 252 of 50,178 credited signs on 838 objects. Precision fell by 0.387 points and sign F1 by 0.167 points.

The aggregate effect was small. The distinction still matters when interpreting a particular damaged line, where the restoration may be the very reading in question.

[F-0188](#f-0188) · [F-0913](#f-0913)

### F-0907

**Validation missed collections represented in the reading backlog** · 2026-12-20 · Mixed

The development sample might give little guidance about some of the collections a reader would encounter.

Among 45,468 photographed objects with usable collection names, 9,774 lacked a matching collection in the same validation period. Grouping known variants of names still left 9,607.

This is a measure of coverage rather than accuracy. Sampling some of these collections would show where existing validation results transfer.

[F-0082](#f-0082) · [F-1313](#f-1313)

### F-0902

**The right tablet can contain the wrong match** · 2026-12-20 · Mixed

Finding the requested word somewhere on a tablet might confirm the highlighted search result.

Among 1,071 Old Akkadian query and tablet matches, 615 contained the word somewhere, while only 516 placed it at the matching span.

Evaluate the passage a scholar will actually inspect. A tablet-level count can overstate how often search finds the intended evidence.

[F-0422](#f-0422) · [F-0622](#f-0622)

### F-0896

**A synthetic counting error escaped both metrics** · 2026-12-20 · Negative

Changing a numeral by a factor of sixty should damage an otherwise perfect score.

In a constructed test, replacing ten instances of 1(disz) with 60(disz) left both sign scores perfect. The parser omitted zero places.

Measure quantities before reducing readings to glyphs. This example demonstrates a blind spot without estimating how often it occurs.

[F-0815](#f-0815) · [F-0893](#f-0893) · [Numbers and Metrology in Oracc Corpora](https://oracc.museum.upenn.edu/doc/help/editinginatf/metrology/index.html)

### F-0893

**Repeating an answer can raise sign F1** · 2026-12-20 · Negative

A higher sign F1 should indicate a better reading even when lines repeat.

Artificially duplicating predictions for P394157 raised sign F1 from 38.06% to 46.01% while the edits needed to recover the reference increased from 498 to 576.

Report ordered sign error alongside F1. Repetition adds insertions that an edit count exposes.

[F-0896](#f-0896) · [F-1383](#f-1383)

### F-0873

**An annotated collection at Haft Tappeh offers an independent check** · 2026-12-20 · Mixed

Sign and line annotations from Haft Tappeh could test whether readers trained elsewhere locate writing correctly.

Screening the MaiCuBeDa HT data for consistent line and sign geometry left 180 views on 167 objects, with 824 lines and 2,866 annotations. No direct training identifier matched among the 379 CDLI numbers in the sign file.

This is a candidate sample for testing location. Complete visible text and independence from alternate identifiers remain unverified.

[F-0038](#f-0038) · [F-1354](#f-1354) · [The Mainz Cuneiform Benchmark Dataset Series: Sign Annotations of 3D Rendered Tablets](https://doi.org/10.5334/joad.172)

### F-0870

**Two incomplete crops hid readable text** · 2026-12-20 · Mixed

Recovering the full photographic panels might explain near-empty readings on two selected tablets.

On P346607, matched signs rose from two to 27 of 47 with the larger crop. On P101280 they rose from 15 to 82 of 132, with four new exact lines. Unmatched predictions rose by 19 and 22 signs respectively.

These examples identify a recoverable crop failure. Enlarging the image also changes the effective scale, and the selected tablets cannot predict typical gains.

[F-1326](#f-1326) · [F-1384](#f-1384)

### F-0850

**A text export can change numbers while preserving the signs** · 2026-12-20 · Positive

Writing a reading to a file and parsing it again should preserve the full numeral sequence.

An older spelling convention changed 1,939 of 2,412 Achaemenid training lines containing numbers despite identical signs. The replacement preserved all 8,490 lines tested both with and without uncertainty marks.

Testing the exported text against its input caught a failure that a visual sign score missed. A faithful export can still preserve an incorrect reading.

[F-0460](#f-0460) · [F-1382](#f-1382)

### F-0815

**Matching a number can conceal a different unit** · 2026-12-20 · Negative

An exact sequence of normalized signs might guarantee an exact quantity.

An audit of W found 32 pairs on 19 tablets with the same count but different unit qualifiers. Five appeared on lines that matched at the glyph level.

Check unit readings directly when comparing amounts across accounts. A glyph match alone cannot settle them.

[F-0896](#f-0896) · [F-0461](#f-0461) · [Numbers and Metrology in Oracc Corpora](https://oracc.museum.upenn.edu/doc/help/editinginatf/metrology/index.html)

### F-0791

**Context resolved many Achaemenid word readings** · 2026-12-20 · Positive

A word model using neighboring signs might improve precision even with errors in the photographic reading.

On 75 Achaemenid development tablets, word F1 requiring the correct face rose from 18.55% to 46.98% for the shorter pilot and from 19.07% to 48.41% for its continuation. Exchanged readings scored about 5%.

Of 586 contributing sources, 577 were from eBL. Restricting the source list sharply reduced the gain, making the training collection an important part of the result.

[F-0568](#f-0568) · [F-0622](#f-0622) · [F-0850](#f-0850)

### F-0733

**What changed in the ten-period training collection?** · 2026-12-18 · Mixed

Adding five periods might change the balance of training examples in the original five as well.

The five-period reader used 97,154 faces. After revised exclusions and split assignments, the new collection retained 95,392 original-period faces and added 19,955 faces from the other five. The total was 115,347 faces from 64,459 identifiers.

Reader 1.0 saw 18.7% more faces overall. Its historical comparison with W combines added periods, different exclusions and a changed training mix.

[F-0048](#f-0048) · [F-0634](#f-0634) · [F-1330](#f-1330)

### F-0714

**The same output can earn different scores** · 2026-12-18 · Mixed

Changing how written sign names are parsed might affect reported accuracy even with identical predictions.

Rescoring the five-period reader under two parsing conventions moved Ur III sign F1 from 85.53% to 84.39% on 245 validation tablets. Old Babylonian moved from 72.96% to 72.32% on 197.

Use one scoring convention across a comparison. Results published under different conventions need a common rescore.

[F-0815](#f-0815) · [F-0896](#f-0896) · [F-1330](#f-1330) · [Numbers and Metrology in Oracc Corpora](https://oracc.museum.upenn.edu/doc/help/editinginatf/metrology/index.html)

### F-0712

**Two additional training passes helped Old Assyrian most** · 2026-12-18 · Positive

Extending the ten-period pilot from two to four passes might improve recognition in the newly added periods.

On 672 validation objects the equally weighted sign F1 gain was 2.04 points, with a paired interval of 1.72 to 2.39. Exact lines rose from 1,418 to 1,617. Old Assyrian supplied 131 of the 199 extra lines. Swapped photographs gained no exact lines.

Continued training was useful for these readers. The gain varied from 131 lines in Old Assyrian to just four in Early Dynastic III.

[F-0634](#f-0634) · [F-0642](#f-0642) · [F-1079](#f-1079)

### F-0646

**Two disputed face labels explained most apparently confident errors** · 2026-12-17 · Mixed

Some high-confidence readings classed as wrong might belong to the opposite face.

Exchanging side labels on K.216 and Rm-II.147 without changing any sign reduced apparent Neo-Assyrian misses among 2,924 highly rated signs from 377 to 101. K.216 alone went from 350 matched signs to 512 of 516.

These selected cases reveal how sensitive confidence checks are to side labels. Establish the physical orientation independently before correcting a record.

[F-0331](#f-0331) · [F-0610](#f-0610) · [F-1256](#f-1256)

### F-0644

**More edge readings hurt Late Babylonian precision** · 2026-12-17 · Negative

The Old Assyrian gains from extra edges might transfer to Late Babylonian.

On 25 eligible tablets the additional views produced 50 more matched signs alongside 115 more wrong signs. Only one more line was exact and sign F1 fell 0.67 points.

On this small sample, adding all three edges by default cost more in false readings than it recovered.

[F-0639](#f-0639)

### F-0642

**A short ten-period pilot still trailed the mature reader** · 2026-12-17 · Negative

The gains from adding five periods might already be enough for the pilot to replace W on the original five.

Across 898 validation objects with period-specific decoding, W recovered 2,201 of 6,259 exact lines. The short five-period control recovered 1,601 and the ten-period pilot 1,701.

The pilot beat its matched control by 100 lines yet remained 500 behind W. The comparison justified testing a fully trained reader before choosing one for release.

[F-0484](#f-0484) · [F-0712](#f-0712) · [F-1330](#f-1330)

### F-0639

**Old Assyrian edges carried readable text** · 2026-12-17 · Positive

Adding the left, bottom and top edges could recover lines omitted from the two main faces.

On 150 Old Assyrian tablets sign F1 rose from 71.84% to 74.92%. Exact lines rose from 759 to 844 out of 2,835.

The gain in complete lines made edge coverage valuable here. Other periods require their own comparison.

[F-0644](#f-0644) · [F-1387](#f-1387)

### F-0634

**What survived a repeat of ten-period training?** · 2026-12-17 · Mixed

Expanding coverage could improve the new periods without a large loss on the original five.

Across two fresh pairs, the original periods averaged a change of −0.05 sign F1 points, with an interval from −0.81 to +0.72. The added periods gained 501 and 522 exact lines out of 8,281 over applying the earlier reader without adaptation.

The clearest benefit was the newly readable material. The earlier gain on the original five did not repeat reliably.

[Methods and measurements](experiments/F-0634.md) · [F-0484](#f-0484) · [F-1330](#f-1330)

### F-0622

**Context helped recover Old Assyrian words** · 2026-12-17 · Positive

Choosing readings with their neighbors could beat choosing each independently.

On 148 Old Assyrian development photographs, visible-word F1 reached 45.37% with context against 26.76% using word frequency alone. The paired gain interval was 17.10 to 20.10 percentage points.

Context helped substantially in this early experiment, though many words still differed from the edition.

[F-0902](#f-0902) · [F-1289](#f-1289)

### F-0610

**An accurate average concealed overconfidence on Kassite texts** · 2026-12-17 · Mixed

A sign confidence scale learned on Middle Babylonian tablets might transfer to a separate Kassite sample.

Across 838 development objects, average estimated correctness was 75.78% against 75.22% matched signs. On 54 Kassite objects it was 73.37% against 64.87%, an 8.5-point gap with an interval of 5.48 to 12.02.

Report confidence quality by collection. Good agreement across the full sample can give a misleading impression for a scholar studying one group.

[F-0270](#f-0270) · [F-0646](#f-0646) · [F-1360](#f-1360)

### F-0597

**A change to numeral signs explained most newly exact Ur III lines** · 2026-12-17 · Mixed

Better contextual decoding could make a line match by correcting a single number, even if all other signs were unchanged.

Among 179 newly exact Ur III lines in an early ten-period trial, 106 improved solely through numeric sign changes. In Old Babylonian, 31 improved that way but four of 12 newly broken lines lost a numeric sign.

Measure both newly correct and newly damaged numbers. Correct numeral components alone do not establish the full amount or unit.

[F-0815](#f-0815) · [F-0942](#f-0942)

### F-0586

**The longest edition can hide alternative readings** · 2026-12-17 · Mixed

Choosing one transcription for each tablet might discard searchable evidence found only in another edition.

On 2,555 Ur III objects with matched sources, the alternatives supplied 7,869 additional tablet and sign-pair combinations across 1,686 objects. A stricter check that excluded several kinds of spelling and position ambiguity isolated 20 substitutions.

Differences in notation account for some added matches. Preserve source attribution so a scholar can inspect which edition supports a reading.

[F-0969](#f-0969) · [F-1104](#f-1104) · [F-1346](#f-1346)

### F-0573

**Period-specific sign sequences recovered 606 more lines** · 2026-12-16 · Positive

Learning which four signs tend to occur together in each period could help an early ten-period reader choose among possible readings.

With the same visual predictions on 674 validation tablets, contextual decoding beat choosing the strongest signs independently in all five additional periods. Exact lines rose from 514 to 851 for Old Assyrian and from 168 to 307 for Achaemenid.

These two periods supplied most of the 606 additional exact lines. The comparison changed the full decoding method, so a separate test isolated language context alone.

[F-0568](#f-0568) · [F-1289](#f-1289)

### F-0568

**A second text collection enlarged two small language models** · 2026-12-16 · Positive

Matching eBL and CDLI identifiers might supply enough text to learn common sign sequences in two additional periods.

After exclusions, CDLI contributed 50 Late Babylonian and 287 Achaemenid texts. Adding distinct eBL sources increased those totals to 3,075 and 1,546 respectively.

The language model can learn from editions without corresponding photographs. Overlapping identifiers still need to be resolved before counting the gain.

[F-0090](#f-0090) · [F-0573](#f-0573) · [F-0791](#f-0791) · [electronic Babylonian Library](https://www.ebl.lmu.de) · [Cuneiform Digital Library Initiative](https://cdli.earth)

### F-0484

**An encouraging first ten-period run** · 2026-12-16 · Mixed

Adding five periods might harm the five already covered.

On 898 tablets in the original periods, sign F1 averaged equally across periods rose from 64.64% to 66.15% using the simplest decoder in one comparison.

A single pair of runs made broader training promising. Repeating it would show how much of the gain survived a different start.

[F-0634](#f-0634)

### F-0461

**What was visible at near matches?** · 2026-12-15 · Mixed

Close matches might still point to the correct region of text.

Of 87 additional suggestions, 55 could be mapped across their full displayed span to visible reference text. The filter did not protect quantities next to a match.

A nearby passage may be useful even when the reading is uncertain. Check the amount on the tablet before citing it.

[F-0422](#f-0422) · [F-0815](#f-0815) · [Oracc Sign List: Sort Order](https://oracc.museum.upenn.edu/osl/signlist/SortOrder/index.html)

### F-0460

**Normalizing sign names broke the boundary between amount and item** · 2026-12-15 · Negative

A spelling conversion might change how the same sequence of signs is divided into quantities and commodities.

On 248 Ur III validation tablets, only 372 of 1,140 original boundaries stayed identical. For P100560, the first sign of 1(u) 6(disz) became U and the quantity shrank to its second sign alone.

The experiment held reference readings fixed. Preserve explicitly numeric spellings before extracting amounts, even if a simpler spelling helps search.

[F-0195](#f-0195) · [F-0815](#f-0815) · [F-0850](#f-0850)

### F-0422

**One differing sign can hide a passage** · 2026-12-15 · Mixed

One additional near match could recover passages missed by exact sign search.

Among 172 Neo-Babylonian queries on 94 validation objects, a filtered extra result raised correctly located passages in the first five from 46 to 56. It also returned 72 unconfirmed extras and withheld all 17 quantity queries.

Near matches can help discovery if readers can distinguish them from exact evidence.

[F-0461](#f-0461) · [F-0902](#f-0902)

### F-0404

**A layout gain shrank after automatic selection** · 2026-12-15 · Mixed

Training on split images would help the reader recover complete lines from multi-column accounts.

A repeat on 31 Old Babylonian development tablets gained 2.76 sign F1 points. Exact lines rose from 35 to 38 of 770. On 17 automatically selected tablets they fell from 34 to 33.

The improvement depended partly on knowing where to split. A usable system must make that choice from the photo.

[F-0323](#f-0323) · [F-0928](#f-0928) · [F-1369](#f-1369)

### F-0388

**An extra training objective helped letters but hurt Middle Babylonian** · 2026-12-15 · Mixed

Supervising an intermediate layer of the image reader might help it learn complete lines.

After three epochs on a single training start, the extra objective gained 81 exact lines of 4,954 across 1,105 validation objects. Old Babylonian letters contributed 75. In Middle Babylonian, the share of unsupported lines rose by 1.57 points and false signs by 1.68 points.

A pooled gain in complete lines concealed a cost in another period. The decline matters for collections where false readings are especially costly.

[F-0040](#f-0040) · [F-0072](#f-0072)

### F-0378

**Blurring line boundaries made endings harder to read** · 2026-12-14 · Negative

Could softening the cut between rows during training reduce the extra omissions at line endings?

Two pairs of training runs started from W and continued for four epochs. On 68 Middle Babylonian validation tablets, blurring increased the gap between deletion rates at the last two signs and the middle by 1.09 points, with an interval of 0.31–1.91 points.

Overall sign F1 rose by an uncertain 0.29 points on average. That aggregate missed the deterioration at the positions the intervention targeted.

[F-0197](#f-0197) · [F-1079](#f-1079)

### F-0350

**Finding a second photograph of the same sign** · 2026-12-14 · Mixed

Could the five-period reader’s image features retrieve a useful visual parallel on another tablet?

For 1,264 confirmed Middle Babylonian sign crops from 16 tablets, the top five results included the correct sign 454 times, versus 329 with a simpler image gradient descriptor. The query tablet was excluded. The three best matches agreed across multiple tablets for 55 queries and were correct for 45.

Agreement yielded promising examples for inspection but covered just 4.4% of queries. Replacing uncertain readings automatically would risk introducing errors.

[F-0338](#f-0338) · [F-0873](#f-0873)

### F-0347

**Ranking disagreements did no better than random suggestions** · 2026-12-14 · Inconclusive

A confidence ranking could direct scholars to the alternative readings most likely to fix a whole line.

On 987 validation tablets, 390 ranked suggestions recovered 17 newly exact lines. Random suggestions recovered 19. The paired interval for the difference ran from −13 to +10 lines. Ranked suggestions also challenged 49 correct lines.

A choice of alternatives has a review cost even when the original reading remains available. Count how many correct lines are questioned as well as how many are fixed.

[F-0219](#f-0219) · [F-0279](#f-0279)

### F-0338

**A sign’s strongest visual cue often lay on a neighboring sign** · 2026-12-14 · Negative

Could the pixels most influential in a prediction locate that sign more precisely?

For 43 signs on 15 previously studied Kassite tablets, a fixed position correction landed inside 36 annotated boxes. The centre of the gradient map hit 21 and its peak hit 24. Of the 22 misses by the centre, 16 fell on another sign.

Surrounding signs can influence recognition. On this small sample, a map of that influence was a poor substitute for a sign location.

[F-0294](#f-0294) · [F-1354](#f-1354)

### F-0335

**Two photograph sources did not recover additional Neo-Assyrian text** · 2026-12-14 · Mixed

A second photograph might cover a side absent from the preferred source.

Across 130 paired tablets, reading CDLI images alone and supplementing them with sides found only in eBL gave identical sign F1 of 79.16% and 98 exact lines of 349. No additional physical side was found.

This comparison tested coverage. A clearer second photograph of the same side could still help a different reader.

[F-0088](#f-0088) · [F-0331](#f-0331) · [Cuneiform Digital Library Initiative](https://cdli.earth) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-0331

**Matching physical sides across photographic collections** · 2026-12-14 · Positive

Image features could link views of the same side even when their face labels disagreed.

On 130 Neo-Assyrian pairs from CDLI and eBL, visual matching identified eight contested side assignments on six tablets. Of 34 sides apparently missing from one source, 33 were present elsewhere in its composite image.

A view can be absent from the extracted crops while present on the original photograph. Inspect the whole sheet before declaring a side missing.

[F-0038](#f-0038) · [F-0335](#f-0335) · [Cuneiform Digital Library Initiative](https://cdli.earth) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-0323

**Cutting accounts into columns lost whole lines** · 2026-12-14 · Negative

Separating columns should help a reader follow long Old Babylonian accounts.

On eight account fronts the reader recovered 33 exact lines from whole images, 13 from separate columns and 16 after joining the strips. A comparison cut also gave 16.

Even sensible cuts can break context. Test the choice to split as carefully as the position of the cut.

[F-0022](#f-0022) · [F-0404](#f-0404) · [F-1369](#f-1369) · [SPAN: a Simple Predict & Align Network for Handwritten Paragraph Recognition](https://arxiv.org/abs/2102.08742)

### F-0322

**Parallel passages can recover text and overwhelm a reader** · 2026-12-14 · Mixed

Related texts might supply plausible parallels for omitted Old Babylonian lines.

On 64 letters and legal texts, neighboring texts contained 69 of 568 complete reference lines absent from the reading. They also supplied 5,057 other candidate lines.

Parallel passages can guide a targeted search. Inserting them directly would risk filling gaps with material from another tablet.

[F-0050](#f-0050) · [F-0135](#f-0135) · [F-0422](#f-0422)

### F-0316

**Removing repeated edge lines discarded real text** · 2026-12-14 · Negative

When an edge repeats signs from a main face, can the reader safely drop the second reading?

Across 843 validation tablets a broad overlap rule removed 146 rows. Pairing edges with unrelated faces still removed 73. After realignment, the rule eliminated 502 incorrect signs but also lost 221 visible matches, eight exact lines and three quantity matches.

Repeated phrases can be genuine. On P408340 the repetition belongs to the text, so a matching sequence alone cannot establish that two views show the same writing.

[F-0639](#f-0639) · [F-0644](#f-0644)

### F-0299

**A small Transformer split words less accurately** · 2026-12-13 · Negative

Would attention improve word boundaries compared with a similarly sized recurrent network?

With the five-period reader’s sign predictions fixed on 365 validation tablets, the Transformer lost in both training runs. Mean word F1 fell by 5.28 points in Middle Babylonian, 3.79 in Neo-Assyrian and 3.78 in Neo-Babylonian.

The recurrent model remained the stronger choice at this size. The comparison leaves open how a larger Transformer would perform.

[F-0291](#f-0291) · [F-1176](#f-1176)

### F-0294

**The right sign in the wrong place** · 2026-12-13 · Mixed

One correction could align sign positions from different readers with the clay.

On 184 shared sign locations a correction raised W’s localization score from 0% to 82.2%. On another reader the same change lowered it from 81.5% to 0%.

Calibrate each reader separately. Only 21.1% of verified centers in view had usable matches in the broader test, limiting the claim.

[F-0024](#f-0024) · [F-0036](#f-0036) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-0291

**Context improved Neo-Assyrian word readings on fixed signs** · 2026-12-13 · Positive

Could a model reading signs in both directions improve words without changing the visual reader?

After selection on validation data, the bidirectional model raised word F1 from 38.88% to 41.38% on 150 Neo-Assyrian test tablets. The paired interval for the gain was 1.34–3.76 points. With readings exchanged between tablets the score rose from 3.96% to 4.44%.

The gain held on the test set with the same sign predictions. The change in character error remained uncertain.

[F-0299](#f-0299) · [F-0622](#f-0622) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-0279

**Choosing the more confident reader lost 57 exact lines** · 2026-12-13 · Negative

When two readers disagree, the higher confidence might indicate which to trust.

Among 2,271 disagreements with a clear winner, the higher score chose 1,088 correct signs and the lower score chose 1,183. Choosing whole faces by confidence recovered 2,485 exact lines against 2,542 from one fixed reader.

A score can rank guesses within one model while remaining a poor way to choose between models.

[F-0168](#f-0168) · [F-0347](#f-0347)

### F-0270

**Removing low-confidence lines also removed correct text** · 2026-12-13 · Mixed

Filtering uncertain lines could reduce the amount of questionable text a scholar has to review.

A confidence threshold of 60% kept 13,726 of 16,224 lines and reduced the unmatched share of predicted signs from 24.58% to 21.36%. Missing reference lines rose from 1,204 to 1,821 and exact matches fell by 49.

Confidence is helpful for directing attention. Automatically discarding the lower-ranked lines hides usable evidence.

[F-0219](#f-0219) · [F-0610](#f-0610)

### F-0256

**How many missing word spellings could Oracc supply?** · 2026-12-12 · Mixed

A larger spelling list might cover many words absent from the reader’s training pairs.

After excluding overlapping texts, Oracc increased coverage of nonnumeric validation words by 1.93 points from a base of 79.9% in Middle Babylonian. Old Babylonian gained 0.06 points, Neo-Babylonian 0.30 and Neo-Assyrian 0.54.

These are gains in available spellings. A word model still has to choose the right one. Including evaluation tablets and their composite editions made the apparent gains much larger.

[F-0291](#f-0291) · [F-0622](#f-0622) · [Oracc JSON Downloads Page](https://oracc.museum.upenn.edu/json/)

### F-0252

**About half the predicted damage marks matched the edition** · 2026-12-12 · Negative

Could visual features from the five-period reader identify damaged signs reliably enough to mark them in a transcription?

We trained a classifier on 8,654 photographed faces. Among signs matched to Neo-Assyrian validation editions, it detected 60.2% of marked damage. Precision was 49.8% (interval 42.6?56.8%), short of the 55% target.

Damage marks were less common in validation than in training. The reader could rank likely damage, but we left automatic marks out of the transcription.

[F-0610](#f-0610) · [F-1360](#f-1360) · [ATF Inline Tutorial](https://oracc.museum.upenn.edu/doc/help/editinginatf/primer/inlinetutorial/index.html)

### F-0250

**Scaling ConvNeXt beyond Small yielded little early advantage** · 2026-12-12 · Inconclusive

A larger Base encoder might repeat the gains seen when moving up from Tiny.

At epoch three, the difference in validation sign error between Base and Small was below 0.7 points in every period. Base slightly led in four periods and trailed on Middle Babylonian. Only one run of each was available.

The early difference offered little reason to spend more on the larger model. Final accuracy at full training length remains unknown.

[F-0178](#f-0178) · [F-0179](#f-0179) · [ConvNeXt](https://github.com/facebookresearch/ConvNeXt)

### F-0228

**Knowing the correct line count could still mislead the reader** · 2026-12-12 · Mixed

Exact line counts from the edition might improve the scale at which a photographed face is read.

Replacing the detector estimate with reference row counts lowered sign F1 by 1.07 points on Neo-Babylonian CDLI photographs and 2.96 points on a broad Old Babylonian sample. Both intervals included zero. On P346115 the 30-line count was applied to a blank face.

An accurate count attached to the wrong side is a misleading instruction. Verify the mapping from written surface to photograph first.

[F-0036](#f-0036) · [F-0038](#f-0038) · [F-1012](#f-1012) · [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608)

### F-0222

**Learning from 44,789 automatically labeled faces** · 2026-12-11 · Negative

A reader that continued training on its own readings of unedited photographs might beat one given the same additional training on edited text alone.

After four more epochs the difference in pooled sign F1 was −0.3 points. The upper end of the interval was +0.8 points, below the desired one-point gain. Even Old Babylonian, which received the most extra material, showed no clear benefit.

This single round did not justify scaling up the same self-training recipe. Better labels or different sampling would change the experiment.

[F-0050](#f-0050) · [F-0209](#f-0209) · [Rethinking Pre-training and Self-training](https://arxiv.org/abs/2006.06882)

### F-0220

**What if every visible sign were recognized correctly?** · 2026-12-11 · Mixed

Supplying correct signs to the word model would show how much error remains in the linguistic step.

In a diagnostic using the five-period reader, word F1 rose from 80.7% to 95.5% on Ur III with the reference signs. Old Babylonian rose from 51.6% to 80.4% and Neo-Assyrian from 41.1% to 63.2%. Between 44% and 63% of wrong words on correct signs had only boundaries wrong.

Improving the image reader would help all three periods. Word division remains a major source of error even with a correct sign sequence.

[F-0188](#f-0188) · [F-0622](#f-0622) · [F-0791](#f-0791)

### F-0219

**How many alternatives would a scholar have to check?** · 2026-12-11 · Negative

A short list of alternative signs might contain the right answer for most substitutions.

On Middle Babylonian validation, sets covering 52.5% of substitutions averaged 8.47 choices when flagged. On Old Babylonian, sets averaging 2.95 choices covered only 27.3%. Across five periods, 18% to 31% of substitutions were assigned confidence of at least 90%.

High confidence did not rule out an error. Displaying every plausible alternative would put a large review burden on readers.

[F-0270](#f-0270) · [F-0347](#f-0347)

### F-0211

**A moving teacher showed modest promise in Middle Babylonian** · 2026-12-10 · Inconclusive

Could a running average of the model label additional photographs as training progressed?

Adding 1,562 automatically labeled faces to training, with the same number of updates as the comparison run, gained 0.79 and 1.08 sign F1 points across two seeds on 68 validation tablets. Both intervals included zero.

The two runs favored extra examples, but a single small validation set left the magnitude uncertain. A larger joint experiment tested whether the gain would carry over.

[F-0222](#f-0222) · [Rethinking Pre-training and Self-training](https://arxiv.org/abs/2006.06882) · [Star Temporal Classification: Sequence Classification with Partially Labeled Data](https://arxiv.org/abs/2201.12208)

### F-0209

**Four more epochs barely moved the final reading** · 2026-12-09 · Inconclusive

Additional training would translate lower sign error into better decoded text.

The monitored sign error rate fell from 31.55% to 31.19%. Across six validation sets the pooled sign F1 gain was 0.16 points with a 95% interval extending 1.09 points either way.

Small improvements during training were insufficient evidence for changing the deployed reader.

[F-0206](#f-0206)

### F-0207

**Averaging the last four checkpoints barely changed sign recognition** · 2026-12-08 · Inconclusive

Would averaging the reader?s weights over the last four training epochs improve on the final epoch alone?

Across five periods, we tested the shared reader and a version fine-tuned for each period. The mean change in validation sign F1 across ten comparisons was +0.02 percentage points. The target was +0.30 points.

We kept the final weights. The ten comparisons came from a single training seed.

[F-0206](#f-0206) · [F-0209](#f-0209) · [F-1283](#f-1283)

### F-0206

**A shared reader surpassed its predecessors** · 2026-12-08 · Positive

A longer joint run could retain Ur III accuracy while learning four other periods.

After 24 epochs the five-period reader W gained 3.7 points in sign F1 on 199 Ur III validation tablets (paired interval 2.5 to 4.9) and 6.4 points on 226 Old Babylonian validation tablets. On 75 Old Babylonian test letters, sign F1 rose from 66.3% to 72.2%.

Joint training became a practical alternative to maintaining a different reader for each period.

[Methods and measurements](experiments/F-0206.md) · [F-0143](#f-0143) · [F-0209](#f-0209) · [F-1330](#f-1330) · [ConvNeXt](https://github.com/facebookresearch/ConvNeXt)

### F-0197

**The last two signs of a line were particularly vulnerable** · 2026-12-06 · Mixed

Did sign omissions cluster near the ends of lines?

On aligned validation lines with at least five visible signs, deletion rates for the last two signs exceeded the middle by 4.1 points in Ur III, 9.1 in Old Babylonian, 12.7 in Middle Babylonian, 11.2 in Neo-Babylonian and 8.7 in Neo-Assyrian. Reversing the alignment increased every gap.

The alignment convention affected the size of the loss. The direction held even when restricting the analysis to signs without damage marks.

[F-0378](#f-0378) · [F-1079](#f-1079)

### F-0195

**Identifying a year is easier than reading its full formula** · 2026-12-06 · Mixed

A partial date could identify a regnal year even when the complete formula was uncertain.

An early extractor cut dates after three signs. On a fresh evaluation with full phrases, 70.5% of 88 year suggestions identified the catalogue year but only 34.1% matched its wording exactly. Month names were correct in 76.9% of 91 suggestions.

A date can be useful for finding tablets without being reliable enough to quote as a transcription.

[F-1353](#f-1353) · [F-0460](#f-0460)

### F-0194

**Unfamiliar phrases are harder** · 2026-12-06 · Mixed

An Ur III reader might rely on familiar sequences of signs.

Scoring 149 Ur III tablets line by line gave 83.6% sign F1. On lines with no visible four-sign sequence in visual training texts it fell to 74.4%, or 69.4% when screening against language-model texts instead.

Only a small fraction of signs survived either screen. Rare wording and harder photographs may coincide, so the gap cannot measure memorization alone.

[Methods and measurements](experiments/F-0194.md) · [F-0048](#f-0048) · [F-1289](#f-1289)

### F-0188

**Restored words distorted the visible-word comparison** · 2026-12-06 · Positive

An editorial reconstruction might count as a word the reader should have recovered from the photograph.

Correcting how reference words were assembled raised measured word F1 in every validation sample without changing the photographs. The change was 0.48 points on Ur III and 3.71 on Neo-Assyrian, with a paired interval of 2.33 to 5.48 for the latter.

Distinguish the visible part of a damaged word from the reading supplied by the editor. The difference varies by corpus.

[F-0220](#f-0220) · [F-0912](#f-0912)

### F-0185

**Two editions of one tablet can disagree about the signs** · 2026-12-05 · Mixed

How much disagreement would the sign scorer find if one published edition were used to predict another?

After excluding copies with at least 98% agreement, 244 pairs remained. Sign error rates included 7.5% on 132 Neo-Babylonian pairs and 20.4% on 33 Ur III pairs. Different numeral conventions accounted for 280 of 374 Ur III substitutions.

Many pairs digitize the same publication. This measures differences between records and scoring conventions, not the accuracy of independent human readers.

[F-0815](#f-0815) · [F-0912](#f-0912) · [Cuneiform Digital Library Initiative](https://cdli.earth) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-0179

**Self-supervised image features started slowly** · 2026-12-03 · Mixed

Pretraining without image labels might transfer better to the texture of clay tablets.

With the same ConvNeXt Tiny architecture, DINOv3 initialization trailed supervised ImageNet initialization by 1.6 to 2.8 sign error points across four periods after three epochs. The gaps were smaller than at epoch two.

The early comparison favored supervised features. The narrowing gaps leave open whether a full training run would change the ranking.

[F-0178](#f-0178) · [F-0250](#f-0250) · [ConvNeXt](https://github.com/facebookresearch/ConvNeXt) · [DINOv3](https://arxiv.org/abs/2508.10104)

### F-0178

**A larger visual encoder learned faster in four periods** · 2026-12-03 · Positive

Moving from ConvNeXt Tiny to Small could improve recognition early enough to justify its cost.

After three epochs of the same schedule, Small had lower validation sign error in all four periods. The advantage was 3.8 points for Ur III, 2.4 for Old Babylonian, 4.9 for Middle Babylonian and 2.7 for Neo-Babylonian.

The early advantage supported a longer run with Small. The two models were compared at the same training stage, before either had finished learning.

[F-0179](#f-0179) · [F-0250](#f-0250) · [ConvNeXt](https://github.com/facebookresearch/ConvNeXt)

### F-0175

**How often did a training label disagree with the photograph?** · 2026-12-02 · Mixed

An imperfect association between image and text could place a limit on what a shared reader learned.

A stratified sample of 1,658 faces and a blinded visual review of 80 by two agents yielded an estimated label error rate of 9.3%, with an interval from 5.3% to 14.5%. Some groups lacked predictions for the disagreement screen.

The estimate was imprecise and depended on the screening method. It established a reason to inspect training pairs before increasing the amount of training.

[F-0015](#f-0015) · [F-0038](#f-0038) · [F-0733](#f-0733) · [A Human-in-the-Loop Label Error Detection Framework Applied to Arabic-Script HTR Datasets](https://arxiv.org/abs/2601.16713)

### F-0173

**The Neo-Babylonian gain carried over to CDLI photographs** · 2026-12-02 · Positive

Would a jointly trained reader tuned to Neo-Babylonian still beat the specialist on a different photo collection?

On the same 118 CDLI validation objects, sign F1 rose from 51.1% to 58.5% with decoding fixed. The gain reached 9.6 points on 57 Babylon receipts from an archive well represented in training and 6.2 points on the other 61 objects.

The gain extended beyond the familiar archive, though including its receipts increased the overall estimate.

[F-0088](#f-0088) · [F-0143](#f-0143) · [F-1313](#f-1313) · [Cuneiform Digital Library Initiative](https://cdli.earth)

### F-0168

**A second reader judged whole candidate sequences** · 2026-12-02 · Inconclusive

Scoring complete candidate readings with both readers could avoid the mismatch between their image positions.

Each reader supplied up to 16 alternatives per region. After choosing the combination on 124 Ur III tablets, the gain on the other 124 was 0.17 sign F1 points. The interval allowing for training variation ran from −1.0 to +1.3 points.

A small gain on the full sample became uncertain once the choice of combination was separated from evaluation.

[F-0165](#f-0165) · [F-0279](#f-0279) · [F-1330](#f-1330) · [Guiding CTC Posterior Spike Timings for Improved Posterior Fusion and Knowledge Distillation](https://arxiv.org/abs/1904.08311)

### F-0165

**Two readers could agree on signs yet disagree on their location** · 2026-12-01 · Negative

Averaging probabilities at each image position might combine the strengths of two similarly accurate Ur III readers.

On 248 tablets, the second reader favored the same sign at only 3.9% of the first reader’s 15,962 nonblank positions. Allowing one neighboring cell on the same row raised agreement to 5.7%. Offsets varied across regions.

Combining the readers at the same coordinates risks averaging a sign with blank space. Comparing complete candidate readings avoids this particular problem.

[F-0168](#f-0168) · [F-0294](#f-0294) · [Guiding CTC Posterior Spike Timings for Improved Posterior Fusion and Knowledge Distillation](https://arxiv.org/abs/1904.08311)

### F-0162

**Predicting edited text better did not guarantee better photo readings** · 2026-12-01 · Inconclusive

A language model carrying context across line breaks might resolve ambiguous sign readings.

Longer context and Kneser–Ney smoothing lowered perplexity, a measure of surprise at the reference signs, by 11% to 27% across periods. On the held-out half of a Middle Babylonian decoding trial the cross-line model gained 0.5 sign F1 points with an interval from −0.1 to +0.9.

An edition gives the model cleaner preceding signs than a photograph can. Test the combined reader before choosing a language model on text scores.

[F-0573](#f-0573) · [F-0942](#f-0942) · [Revisiting N-Gram Models: Their Impact in Modern Neural Networks for Handwritten Text Recognition](https://arxiv.org/abs/2404.19317) · [Large Language Models in Machine Translation](https://aclanthology.org/D07-1090/)

### F-0153

**Rare signs were harder, but common signs accounted for most errors** · 2026-11-30 · Mixed

Would collecting more examples of rare signs address most errors inside lines the reader found?

Across six validation sets, the reader missed 85–97% of signs seen 1–99 times in training. Yet signs seen at least 100 times accounted for 86–98% of all missed signs within aligned lines.

A scholar looking for rare signs faces a much higher risk per occurrence. Improving common signs would affect more of the text overall.

[F-0197](#f-0197) · [F-0350](#f-0350)

### F-0152

**Gaps between detected signs missed column boundaries** · 2026-11-30 · Negative

Vertical gaps in the pattern of detected signs might identify separate columns without cutting single-column text.

When tested on different Old Babylonian objects from those used to choose the rule, the best qualifying cuts covered 45% of reference signs on multi-column faces. The target was 60%.

A clear gutter between columns cannot be assumed. The next comparison needs cues beyond the distribution of detected boxes.

[F-0323](#f-0323) · [F-0928](#f-0928) · [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608)

### F-0148

**Making a photograph look clearer did not help this reader** · 2026-11-30 · Negative

Sharpening, reducing noise or emphasizing surface relief might make faint signs easier to recognize.

Across Old Babylonian and Ur III validation, none of nine image treatments gained more than 0.15 sign F1 points. Sharpening, denoising and simulated relief cost between 1.6 and 3.3 points.

These tests changed the images only at reading time. Training on a different representation remains a separate question.

[F-0024](#f-0024) · [F-0055](#f-0055)

### F-0147

**Parallel manuscripts rarely resolved which face came first** · 2026-11-30 · Negative

If two fragments of text matched one composition, their order in another manuscript might identify the obverse.

On 1,614 Neo-Babylonian grid photographs, matching each side to other manuscripts suggested 65 swaps. Only 18 agreed with the 240 potential reversals flagged in an earlier review.

Passage order caught only 7.5% of suspected reversals. The review labels themselves can reflect transcription errors.

[F-0036](#f-0036) · [F-0331](#f-0331) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-0143

**Who benefited from sharing a reader?** · 2026-11-30 · Mixed

A reader trained across periods and then specialized could outperform separate readers.

In a single training comparison, validation sign F1 rose by 4.0 percentage points for Old Babylonian, 6.7 for Middle Babylonian and 3.8 for Neo-Babylonian. Ur III lost 1.2 points.

The benefit varied by period. Retain the strongest specialist as a comparison when testing broader training.

[F-0123](#f-0123) · [F-0206](#f-0206)

### F-0139

**Clay envelopes supplied text missing from tablet photographs** · 2026-11-30 · Positive

Could reading the separate envelope photograph recover signs that editors included in the same transcription?

On nine Old Babylonian and Ur III validation tablets with envelope photos, sign F1 rose from 51.6% to 63.5%. The paired 95% interval for the gain was 6.8 to 16.4 percentage points. The wrong-tablet score fell by 0.9 points.

Few tablets had these photographs. Across all 228 tablets in one Old Babylonian validation set, the gain was just 0.32 points.

[F-0004](#f-0004) · [F-0639](#f-0639) · [Cuneiform Digital Library Initiative](https://cdli.earth)

### F-0135

**A sealer’s name can lead to a known legend** · 2026-11-30 · Mixed

A seal owner named in the text might identify an inscription too small to read from the photograph.

On 64 sealed Ur III validation tablets, the lookup found eight correct legends. Retrieved signs were 77% correct against 29% after exchanging tablets. Pooled sign F1 barely changed.

A linked parallel can help interpret a particular seal. Its text should remain distinct from signs read directly on the clay.

[F-0017](#f-0017) · [F-0322](#f-0322)

### F-0134

**Reading around a prism or cone** · 2026-11-30 · Mixed

Using the catalogue’s object type to read extra sides could recover signs hidden by a two-face layout.

On nine Old Babylonian prisms, cones, barrels and cylinders, matched reference signs rose from 233 to 455. Only about 94 of the 222 extra matches exceeded the estimate from mismatched tablets. Two objects accounted for much of the gain.

Extra views helped some objects, while additional guesses also collected chance matches. Measure the value by object type.

[F-0017](#f-0017) · [F-0028](#f-0028) · [F-1372](#f-1372) · [Cuneiform Digital Library Initiative](https://cdli.earth)

### F-0127

**Voting between two readers rarely beat the stronger one** · 2026-11-29 · Inconclusive

Could two runs trained with different random seeds cover each other’s omissions?

Merging aligned readings and retaining confident extra signs gained 0.18 sign F1 points on Old Babylonian validation. Across five sets the difference from the better individual run stayed within 0.3 points. Simple majority voting lost 0.4 to 1.1 points.

The small gain over an average run did not establish an advantage over the stronger run at twice the reading cost.

[F-0168](#f-0168) · [F-0279](#f-0279) · [F-1288](#f-1288)

### F-0123

**Ur III training gave an Old Babylonian reader a head start** · 2026-11-29 · Positive

Learning the appearance of signs in one period could help a reader learn another.

On the same Old Babylonian data, one reader trained from scratch still had about 98% validation sign error after 30 epochs. Two starts from Ur III reached 54.3% and 54.4% after six.

The contrast warranted shared training. Learning rates differed and a single failed start cannot establish the general cost of training from scratch.

[F-0143](#f-0143) · [F-0206](#f-0206)

### F-0115

**Middle Babylonian gains held on fresh tablets** · 2026-11-29 · Positive

A retrained Middle Babylonian reader might generalize beyond the development collection.

Across 40 previously unread test objects, sign F1 reached 35.9%, a gain of 3.9 points with a paired interval from 1.8 to 6.2. A second training run gained 3.4 points. Precision was 61.7% and recall only 25.3%.

The improvement was consistent across starts. Recovering just one in four reference signs still left most of the text inaccessible.

[F-0090](#f-0090) · [F-0134](#f-0134)

### F-0109

**Filling blank rows can add false signs** · 2026-11-28 · Negative

A detector could supply useful signs on rows the sequence reader left empty.

Across variants, pooled sign F1 changed by −0.06 to +0.02 percentage points. None reached the proposed gain of 0.3 points.

Locating marks and reading their identities are different tasks. Automatically filling every gap gave too little benefit.

[F-0024](#f-0024) · [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608)

### F-0103

**Rebuilding training data helped Ur III recognition** · 2026-11-28 · Positive

The revised Ur III reader would improve on the earlier one when both read the same tablets.

On 149 test tablets sign F1 rose from 78.9% to 80.6%. The paired interval for the gain was 0.9 to 2.5 percentage points. Precision reached 89.4% and recall 73.4%.

Replacing the language model alone produced no gain. This early test has a different roster from the 458 Ur III tablets in the benchmark.

[F-0194](#f-0194) · [F-1330](#f-1330)

### F-0101

**Could an image model name the obverse?** · 2026-11-28 · Mixed

A model comparing two photographs might identify face swaps more reliably than a date formula.

On British Museum layouts, a frozen visual encoder achieved 42% precision when finding one fifth of swaps. Adding other visual cues and inked numbers brought precision to 52%.

Even at low coverage, nearly half the proposed changes could be wrong. These cues are better suited to ranking cases for review.

[F-0029](#f-0029) · [F-0041](#f-0041)

### F-0097

**A second successful training run retained the Ur III gain** · 2026-11-28 · Positive

Did a favorable random start explain the improvement after rebuilding the training examples?

Validation sign F1 rose from 78.63% to 80.86% with the original seed. A second seed collapsed early, but a third reached 80.43%. Pairing those last successful readings with unrelated references gave 11.4%.

The improvement survived a different initialization. The failed start also shows why successful runs alone understate training risk.

[F-0087](#f-0087) · [F-0103](#f-0103)

### F-0091

**A blank symbol helped the reader start learning** · 2026-11-28 · Positive

Most image positions lie between emitted signs. Giving the blank symbol a head start might prevent an early collapse.

Initializing the output layer to favor blanks rescued the previously failed Ur III start. Among healthy starts, first-epoch sign error averaged 6.7 points lower.

This helped early learning. The trial did not establish a lasting accuracy advantage at the end of training.

[F-0087](#f-0087) · [F-0064](#f-0064)

### F-0090

**Pairing across catalogues found Middle Babylonian training material** · 2026-11-28 · Positive

An edition in one collection might describe a photograph catalogued elsewhere.

The search found 175 usable objects outside the training set, about 27,000 visible reference signs. Many were eBL fragments with only a CDLI photograph or texts with ORACC editions.

Matching the object across sources can increase usable material before any new photography. The added sign count alone cannot predict recognition gains.

[F-0115](#f-0115) · [F-1344](#f-1344) · [Cuneiform Digital Library Initiative](https://cdli.earth) · [electronic Babylonian Library](https://www.ebl.lmu.de) · [Oracc JSON Downloads Page](https://oracc.museum.upenn.edu/json/)

### F-0088

**Different photographs of the same clay** · 2026-11-28 · Inconclusive

Comparing the same objects from two sources could isolate the effect of the photograph.

On 42 Kassite tablets the reader scored 2.8 sign F1 points lower from CDLI photographs than from eBL images. The interval spanned −6.1 to +0.2 points. A smaller Neo-Babylonian sample also favored eBL without settling the difference.

The uncertainty permits a meaningful loss as well as little difference. A source preference needs evidence from the period being read.

[F-0082](#f-0082) · [F-0335](#f-0335) · [Cuneiform Digital Library Initiative](https://cdli.earth) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-0087

**One training run mistook line breaks for empty space** · 2026-11-28 · Negative

A change of random seed alone might derail an otherwise successful Ur III recipe.

One run assigned 94% of validation image positions to line breaks after its first epoch. A successful run assigned 99% to the dedicated blank symbol. The failed run still had 85.1% sign error after its second training stage.

The distribution of predicted symbols exposed a failure before the final scores were available.

[F-0080](#f-0080) · [F-0091](#f-0091)

### F-0082

**Were Penn Museum photographs harder to read?** · 2026-11-27 · Mixed

A large score difference by collection might reflect photographic quality.

Sixteen Penn tablets scored 12.3 sign F1 points below 234 other Ur III validation tablets. After accounting for provenance, genre and length, the estimated collection effect was close to zero.

Compare like texts before recommending that a collection be photographed again. The small Penn sample limits certainty.

[F-0088](#f-0088) · [F-0907](#f-0907)

### F-0080

**More photographed faces improved Ur III reading** · 2026-11-27 · Positive

A larger training set assembled from an updated CDLI collection might recover more signs at the same number of training passes.

The rebuild provided 51% more faces. Validation sign F1 rose by 2.2 points, with a paired interval of 1.7 to 2.8. The comparison used the same number of epochs.

More faces in each epoch also entail more updates, so this comparison cannot isolate the value of size alone.

[F-0087](#f-0087) · [F-0103](#f-0103) · [Cuneiform Digital Library Initiative](https://cdli.earth)

### F-0079

**Line numbers were being read as cuneiform** · 2026-11-27 · Positive

A label such as 1.a. might contribute a spurious A to a transcription.

An audit found 12,578 dropped or misread lines in the 2022 corpus, about 0.57%. Correcting the parser added or repaired 139 reference lines on 15 evaluation tablets without changing the main conclusions.

A rare notation can affect many lines on the same object. Examples of nested labels belong in parser tests.

[F-0014](#f-0014) · [F-0052](#f-0052) · [F-0714](#f-0714) · [ATF Inline Tutorial](https://oracc.museum.upenn.edu/doc/help/editinginatf/primer/inlinetutorial/index.html)

### F-0072

**Learning from the reader’s own alignment reduced recall** · 2026-11-26 · Negative

Supervising individual image positions with the reader’s own estimated alignment might clarify where signs lie.

At a self-distillation weight of 0.025, the reader emitted fewer signs. Validation sign F1 fell by 1.9 points on the main Old Babylonian set and 2.5 on the broader genre set, with greater uncertainty on the latter.

This version of the alignment objective made omissions worse. It would need a way to protect weak signs before another trial.

[F-0040](#f-0040) · [F-0064](#f-0064) · [F-0388](#f-0388) · [Self-distillation Regularized Connectionist Temporal Classification Loss for Text Recognition: A Simple Yet Effective Approach](https://arxiv.org/abs/2308.08806)

### F-0064

**A training change made signs repeat within rows** · 2026-11-26 · Negative

Changing the assumed frequency of output labels in sequence training could help a reader emit more of the text.

With label-prior CTC at weight 0.2, predicted sign counts roughly doubled and Old Babylonian validation sign F1 fell from 58.6% to 41.3%. The extra signs often repeated a reading a few positions to the right on the same row.

The positions distinguished a repeated sign from an entire row being read twice. More output by itself was a misleading measure of recovery.

[F-0072](#f-0072) · [F-0893](#f-0893) · [Less Peaky and More Accurate CTC Forced Alignment by Label Priors](https://arxiv.org/abs/2406.02560)

### F-0055

**Why did the reader stop before the right margin?** · 2026-11-26 · Inconclusive

Extra space at the right edge of a crop might recover omitted final signs.

Padding by two sign widths improved Old Babylonian validation sign F1 by 0.4 points. In the broader genre sample the gain was 0.2 points with an interval from −0.3 to +0.7. Few lost endings returned.

Extending the crop alone explained little of the missing text at line ends.

[F-0025](#f-0025) · [F-1079](#f-1079)

### F-0052

**A sign qualifier can overrule a dictionary guess** · 2026-11-26 · Mixed

A written qualifier should identify a sign when the reading alone leaves the choice uncertain.

For example, kux(DU) specifies DU where the previous lookup guessed TU. Respecting the qualifier lowered the existing Ur III test score by 0.4 sign F1 points. On the other sets the change was at most 0.03 points.

An evaluation convention can become more faithful to the edition while an older reader’s score falls.

[F-0079](#f-0079) · [F-0714](#f-0714) · [Oracc Sign List: Sort Order](https://oracc.museum.upenn.edu/osl/signlist/SortOrder/index.html) · [ATF Inline Tutorial](https://oracc.museum.upenn.edu/doc/help/editinginatf/primer/inlinetutorial/index.html)

### F-0050

**Can another manuscript supply training text?** · 2026-11-26 · Inconclusive

An edition assembled from several manuscripts might help label unedited Old Babylonian literary and lexical tablets.

Aligning parallel manuscripts supplied additional signs at about 58% precision. Only 14 candidate tablets with 18 faces survived the quality and overlap checks.

The experiment measured the potential labels. There were too few eligible examples to learn whether a reader trained on them would improve.

[F-0048](#f-0048) · [F-0222](#f-0222) · [Cuneiform Digital Library Initiative](https://cdli.earth)

### F-0048

**How much did near copies matter?** · 2026-11-26 · Mixed

Similar training tablets might account for much of the measured performance.

The screen linked 24 Old Babylonian validation tablets and seven Ur III test tablets to near copies. Removing the linked tablets moved sign F1 from 59.2% to 58.5% and from 79.24% to 79.19% respectively.

The sensitivity was small for these detected links. Unknown relationships remain possible.

[F-0001](#f-0001) · [F-0194](#f-0194) · [F-1330](#f-1330)

### F-0041

**The left image is not always the obverse** · 2026-11-25 · Negative

A consistent museum photography convention could identify the obverse in side-by-side photographs.

The left image was the obverse on all six British Museum fragments checked through eBL, but on only 12 of 18 Neo-Babylonian tablets in a second sample.

Six clean examples were too few to establish a naming convention across collections.

[F-0038](#f-0038) · [F-0101](#f-0101) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-0040

**Consistency training traded recall for precision** · 2026-11-25 · Inconclusive

Encouraging a reader to agree with itself under image variation would improve recognition.

With the same seed and training steps, the regularized reader returned fewer incorrect signs but recovered less text. No clear sign F1 gain emerged.

The trade only helps if a task values fewer false readings enough to accept more omissions.

[F-0209](#f-0209) · [CR-CTC: Consistency regularization on CTC for improved speech recognition](https://arxiv.org/abs/2410.05101)

### F-0038

**Expert sign locations distinguished missed text from reversed faces** · 2026-11-25 · Mixed

Sign locations annotated independently of the reader could reveal where a photograph was divided incorrectly.

Of 371 eBL fragments whose orientation could be judged, 31 had the face labels reversed. A separate check found 18 cases where the crop missed the writing.

A correct crop can have the wrong name. Check the region and its identity separately when diagnosing a misplaced passage.

[F-0015](#f-0015) · [F-0041](#f-0041) · [F-0294](#f-0294) · [electronic Babylonian Library](https://www.ebl.lmu.de)

### F-0036

**Right text on the wrong side** · 2026-11-25 · Mixed

Some apparently missing text might be assigned to the wrong face.

Relaxing face order raised Neo-Babylonian sign F1 by 3.7 percentage points. The change on every other sample was at most 0.8 points.

Compare side assignments separately from recognition. A correct sequence can still send someone to the wrong photograph.

[F-0028](#f-0028) · [F-1387](#f-1387)

### F-0029

**A closing date could misidentify the reverse** · 2026-11-25 · Negative

A date formula near the end of a supposed obverse might mean that the two faces were reversed.

Among 3,565 Neo-Babylonian training tablets, a rule scanning the last 20 signs flagged 46. Only 13 matched the list of suspected swaps identified from the editions. Even varying the search window found at most 6% of the swaps.

A dating formula is a useful clue for inspection but would introduce many errors as an automatic switch.

[F-0015](#f-0015) · [F-0101](#f-0101)

### F-0028

**How much could extra photographs add?** · 2026-11-25 · Mixed

Reading every available view could rescue many missing signs.

Even when reference texts guided face assignment, the estimated best gains across Old and Middle Babylonian development samples were only 0.3 to 1.1 percentage points in sign F1.

Other views may matter for a particular fragment. These samples give little reason to process every copy indiscriminately.

[F-0639](#f-0639) · [F-0644](#f-0644)

### F-0025

**Slicing long faces into horizontal bands** · 2026-11-25 · Inconclusive

Reading a face in shorter sections might help with texts longer than 24 lines.

Across 52 Middle Babylonian objects, sign F1 changed by −0.1 points. On 101 Old Babylonian objects from several genres the gain was 0.9 points with an interval from −0.2 to +2.0.

Neither sample established a clear advantage for splitting every long face by height alone.

[F-0014](#f-0014) · [F-0323](#f-0323)

### F-0024

**A second look at sparse surfaces** · 2026-11-25 · Mixed

Small signs might reappear when the detector sees a larger image.

At double resolution the detector found at least three signs on 18 of 34 sparse Old Babylonian validation faces and 25 of 74 in the broader collection.

Enlargement can reveal overlooked writing. A count alone cannot tell us whether those signs were read correctly.

[F-0109](#f-0109) · [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608)

### F-0022

**What a letter collection misses** · 2026-11-25 · Mixed

The original Old Babylonian validation set represented the layouts encountered across genres.

Multi-column faces accounted for 18.5% of visible training signs, none in the original validation set and 44.4% in a broader genre sample.

An improvement on short letters can tell us very little about reading long accounts in columns.

[F-0323](#f-0323) · [F-0404](#f-0404)

### F-0017

**Cylinder seals changed the average more than the pooled score** · 2026-11-25 · Mixed

A handful of unusual objects could account for low Middle Babylonian scores.

Removing 14 cylinder seals from 52 validation objects raised pooled sign F1 from 35.6% to 36.1%. Giving every object equal weight instead moved the mean from 26.1% to 34.2%. The seals had only 385 of 19,969 reference signs.

A pooled score describes the average sign. A specialist looking up individual objects may care more about the experience on the typical tablet.

[F-0134](#f-0134) · [F-0135](#f-0135)

### F-0015

**A comparison of the two faces exposed reversed labels** · 2026-11-24 · Mixed

Swapping the assigned faces could make some Neo-Babylonian readings agree more closely with their editions.

On 54 of 590 training tablets, the reading fit the reference better with the two faces exchanged. In one example the supposed obverse of BM.47031 began with the opening signs of its reverse.

This is a way to find suspect training pairs. It still depends on an edition, which is unavailable when reading a new tablet.

[F-0029](#f-0029) · [F-0036](#f-0036) · [F-0038](#f-0038) · [Cuneiform Digital Library Initiative](https://cdli.earth)

### F-0014

**A tablet with 1,501 predictions and no reference signs** · 2026-11-24 · Negative

One exceptionally bad reading might explain a sudden loss of precision.

P227856 alone accounted for a 9.2-point drop in precision when reading in horizontal bands. The parser had returned zero reference signs. It skipped lines with labels such as 1-2. and 1′=227.

Check how an edition numbers its lines when a clearly inscribed tablet appears to have no text.

[F-0079](#f-0079) · [F-0714](#f-0714)

### F-0009

**Annotated fragments were easier even without the detector** · 2026-11-24 · Mixed

Were overlapping training images responsible for high scores on annotated Neo-Babylonian fragments?

On 150 validation fragments, sign F1 was 57.2% for the 48 with eBL annotations and 42.9% for the others. Replacing detector-based sizing with a rule that ignored the detector still gave 38.3% versus 28.3%.

The detector cannot explain the whole gap. Which photographs receive annotations matters when comparing collections.

[F-0173](#f-0173) · [F-1313](#f-1313) · [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608)

### F-0005

**Missing surfaces can inflate a score** · 2026-11-24 · Negative

Readers could be compared by scoring the surfaces each returned.

An early scorer silently dropped surfaces without predictions. A reader could miss a whole side and avoid a recall penalty.

Start from a shared list of tablets. A blank prediction recovers none of the visible reference signs.

[F-1327](#f-1327)

### F-0004

**Some reference signs never reached the reader** · 2026-11-24 · Negative

A missed sign might be visible in the edition but absent from the reader’s input.

On the original Old Babylonian validation set, 3.2% of reference signs were on seals, edges or envelopes the reader skipped. Another 4.8% belonged to a main face for which it received no image.

Measure how much of the reference the photographs cover before attributing every omission to recognition.

[F-0005](#f-0005) · [F-0639](#f-0639) · [F-1327](#f-1327)

### F-0001

**Training texts had slipped into validation** · 2026-11-24 · Negative

The Old Babylonian reading tagger could generalize to unfamiliar texts.

An early training list included texts used in validation. After exclusions and retraining, the tagger still tied the competing method on both samples.

Check the text behind each photograph when separating examples.

[F-0048](#f-0048) · [F-0194](#f-0194) · [cuneiform-stoicheia](https://huggingface.co/Ericu950/cuneiform-stoicheia)

### L-0046

**A sign detector could set the magnification** · 2026-11-22 · Positive

Measuring typical sign height might work better than counting lines when text filled only part of a tablet.

On 75 Old Babylonian letters, using detected sign height raised sign F1 from 35.6% to 51.3%. Even supplying the reference line count gave 49.4%. On 149 Ur III tablets, sign height and language context together reached 75.5%.

The detector measured scale while a whole-face model read the inscription. This division of labor worked in both periods.

[Methods and measurements](experiments/L-0046.md) · [L-0037](#l-0037) · [F-1289](#f-1289) · [F-1372](#f-1372) · [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608)

### L-0037

**The reader learned where to change lines** · 2026-11-22 · Positive

Reading an entire face could avoid cutting through signs and make more photographs usable for training.

Whole faces supplied 226,912 Ur III lines for training, up from about 45,000 individual strips. Without a language model, sign F1 on the same 149 Ur III tablets was 40.7% for the line reader and 62.1% for the whole-face reader. Adding a language model to the line reader raised its score to 44.5%.

A line count was still useful for sizing the image. The reader could now place line breaks itself.

[Methods and measurements](experiments/L-0037.md) · [L-0022](#l-0022) · [L-0046](#l-0046) · [F-0206](#f-0206) · [SPAN: a Simple Predict & Align Network for Handwritten Paragraph Recognition](https://arxiv.org/abs/2102.08742) · [OrigamiNet: Weakly-Supervised, Segmentation-Free, One-Step, Full Page Text Recognition by learning to unfold](https://arxiv.org/abs/2006.07491)

### L-0022

**A trained line reader overtook direct prompting** · 2026-11-21 · Positive

A model trained on cropped lines could suggest signs for Claude to check against the photograph.

On 20 Ur III tablets Claude scored 20.2% sign F1, or 15.9% when scored against the other tablets’ texts. Using Claude’s line counts, the first trained reader scored 21.1% and a second trained on more examples reached 30.9%. Claude’s review of the second reader’s proposals yielded 30.0%.

The stronger line reader recovered more signs. The next experiments focused on visual recognition.

[Methods and measurements](experiments/L-0022.md) · [L-0003](#l-0003) · [L-0006](#l-0006) · [F-0206](#f-0206) · [F-1289](#f-1289)

### L-0006

**Drawings made quantities easier to read** · 2026-11-21 · Mixed

A hand copy might reveal whether Claude struggled with sign forms or with the appearance of clay.

On the same 15 Ur III tablets, Claude reached 20.7% sign F1 from hand copies and 13.8% from photos. Numeral precision rose from 39% to 58%. The study excluded one long account unread in either form.

The result pointed toward training a reader on clay. Hand copies also contain the copyist’s interpretation and sometimes marginal notes.

[Methods and measurements](experiments/L-0006.md) · [L-0003](#l-0003) · [L-0022](#l-0022) · [F-0004](#f-0004)

### L-0003

**Claude guessed familiar formulas on the wrong tablets** · 2026-11-21 · Negative

Encouraging a best guess might recover signs that cautious instructions left unread.

On 20 Ur III photographs, five Claude agents first proposed just 44 signs against 889 visible in the references. Asking for guesses raised sign F1 from 5% to 20.2%. Even with the wrong tablet, those guesses scored 15.9%.

The reader could earn substantial credit from recurring formulas. We needed to know what it could actually see.

[Methods and measurements](experiments/L-0003.md) · [L-0006](#l-0006) · [L-0022](#l-0022) · [F-0194](#f-0194) · [F-1372](#f-1372)

## Literature and resources

- Asim Niaz, Morris Alper, Shai Gordin, Enrique Jiménez (2026). [Domain-Specific Self-Supervised Learning for Cuneiform Sign Representation](https://arxiv.org/abs/2611.28712). arXiv. [DOI](https://doi.org/10.48550/arXiv.2611.28712)
- BDTNS (consulted 2026). [Database of Neo-Sumerian Texts](https://bdtns.cesga.es/). BDTNS.
- Barret Zoph, Golnaz Ghiasi, Tsung-Yi Lin, Yin Cui, Hanxiao Liu, Ekin D. Cubuk, Quoc V. Le (2020). [Rethinking Pre-training and Self-training](https://arxiv.org/abs/2006.06882). arXiv. [DOI](https://doi.org/10.48550/arXiv.2006.06882)
- Chuanjun Zhou, Adam G Anderson (2026). [What Transfers Across Cuneiform? Script-Level Substrate and Language-Specific Regularities via Segmentation and Representation](https://arxiv.org/abs/2611.19094). arXiv. [DOI](https://doi.org/10.48550/arXiv.2611.19094)
- Cole Simmons, Richard Diehl Martinez, Dan Jurafsky (2026). [SumTablets: A Transliteration Dataset of Sumerian Tablets](https://arxiv.org/abs/2602.22200). arXiv. [DOI](https://doi.org/10.48550/arXiv.2602.22200)
- Craig Vander Galien (2026). [Cuneiform Photo Transliteration Benchmark](https://github.com/CraigVG/cuneiform-photo-transliteration-bench/tree/8a0e0a0a9c3ee80751fb414079c39d2df2aaae19). v1.2.
- Cuneiform Digital Library Initiative (consulted 2026). [Cuneiform Digital Library Initiative](https://cdli.earth). CDLI.
- Denis Coquenet, Clément Chatelain, Thierry Paquet (2021). [SPAN: a Simple Predict & Align Network for Handwritten Paragraph Recognition](https://arxiv.org/abs/2102.08742). arXiv. [DOI](https://doi.org/10.48550/arXiv.2102.08742)
- Edward C. Williams, Grace Su, Sandra R. Schloen, Miller C. Prosser, Susanne Paulus, Sanjay Krishnan (2023). [DeepScribe: Localization and Classification of Elamite Cuneiform Signs Via Deep Learning](https://arxiv.org/abs/2306.01268). arXiv. [DOI](https://doi.org/10.48550/arXiv.2306.01268)
- Eric Cullhed (consulted 2026). [cuneiform-stoicheia](https://huggingface.co/Ericu950/cuneiform-stoicheia). Hugging Face.
- Fabian Simonjetz, Jussi Laasonen, Yunus Cobanoglu, Alexander Fraser, Enrique Jiménez (2024). [Reconstruction of Cuneiform Literary Texts as Text Matching](https://aclanthology.org/2024.lrec-main.1197/). Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024).
- Gakuto Kurata, Kartik Audhkhasi (2019). [Guiding CTC Posterior Spike Timings for Improved Posterior Fusion and Knowledge Distillation](https://arxiv.org/abs/1904.08311). arXiv. [DOI](https://doi.org/10.48550/arXiv.1904.08311)
- Jan Kohút, Michal Hradiš (2023). [Fine-tuning Is a Surprisingly Effective Domain Adaptation Baseline in Handwriting Recognition](https://arxiv.org/abs/2302.06308). arXiv. [DOI](https://doi.org/10.48550/arXiv.2302.06308)
- Jerry Cheng, Tiantong Lu, Adam G. Anderson (2026). [TabletVLM: End-to-End Cuneiform Tablet Transcription with a Spatially Grounded Vision Language Model](https://arxiv.org/abs/2611.35339). arXiv. [DOI](https://doi.org/10.48550/arXiv.2611.35339)
- Jingjing Wu, Zhengyao Fang, Pengyuan Lyu, Chengquan Zhang, Fanglin Chen, Guangming Lu, Wenjie Pei (2024). [WeCromCL: Weakly Supervised Cross-Modality Contrastive Learning for Transcription-only Supervised Text Spotting](https://arxiv.org/html/2407.19507v1). arXiv. [DOI](https://doi.org/10.48550/arXiv.2407.19507)
- Koren Lazar, Benny Saret, Asaf Yehudai, Wayne Horowitz, Nathan Wasserman, Gabriel Stanovsky (2021). [Filling the Gaps in Ancient Akkadian Texts: A Masked Language Modelling Approach](https://arxiv.org/abs/2109.04513). arXiv. [DOI](https://doi.org/10.48550/arXiv.2109.04513)
- Luis Sáenz, Steffen Bauer, Hubert Mara, Mark Altaweel, Shai Gordin (2026). [3D Dataset of Cuneiform Bearing Objects at the Sulaymaniyah Museum](https://doi.org/10.1038/s41597-026-08923-4). Scientific Data. [DOI](https://doi.org/10.1038/s41597-026-08923-4)
- Meta Platforms, Inc. and affiliates (consulted 2026). [ConvNeXt](https://github.com/facebookresearch/ConvNeXt). Meta AI.
- Mohamed Yousef, Tom E. Bishop (2020). [OrigamiNet: Weakly-Supervised, Segmentation-Free, One-Step, Full Page Text Recognition by learning to unfold](https://arxiv.org/abs/2006.07491). arXiv. [DOI](https://doi.org/10.48550/arXiv.2006.07491)
- Open Richly Annotated Cuneiform Corpus (consulted 2026). [Oracc JSON Downloads Page](https://oracc.museum.upenn.edu/json/). Oracc.
- Open Richly Annotated Cuneiform Corpus (consulted 2026). [Numbers and Metrology in Oracc Corpora](https://oracc.museum.upenn.edu/doc/help/editinginatf/metrology/index.html). Oracc.
- Oracc Sign List (consulted 2026). [Oracc Sign List: Sort Order](https://oracc.museum.upenn.edu/osl/signlist/SortOrder/index.html). Oracc.
- Oriane Siméoni, Huy V. Vo, Maximilian Seitzer, Federico Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov, Marc Szafraniec, Seungeun Yi, Michaël Ramamonjisoa, Francisco Massa, Daniel Haziza, Luca Wehrstedt, Jianyuan Wang, Timothée Darcet, Théo Moutakanni, Leonel Sentana, Claire Roberts, Andrea Vedaldi, Jamie Tolan, John Brandt, Camille Couprie, Julien Mairal, Hervé Jégou, Patrick Labatut, Piotr Bojanowski (2025). [DINOv3](https://arxiv.org/abs/2508.10104). arXiv. [DOI](https://doi.org/10.48550/arXiv.2508.10104)
- Raphael Baena, Syrine Kalleli, Mathieu Aubry (2024). [General Detection-based Text Line Recognition](https://arxiv.org/abs/2409.17095). arXiv. [DOI](https://doi.org/10.48550/arXiv.2409.17095)
- Ruizhe Huang, Xiaohui Zhang, Zhaoheng Ni, Li Sun, Moto Hira, Jeff Hwang, Vimal Manohar, Vineel Pratap, Matthew Wiesner, Shinji Watanabe, Daniel Povey, Sanjeev Khudanpur (2024). [Less Peaky and More Accurate CTC Forced Alignment by Label Priors](https://arxiv.org/abs/2406.02560). arXiv. [DOI](https://doi.org/10.48550/arXiv.2406.02560)
- Sana Al-azzawi, Elisa Barney, Marcus Liwicki (2026). [A Human-in-the-Loop Label Error Detection Framework Applied to Arabic-Script HTR Datasets](https://arxiv.org/abs/2601.16713). arXiv. [DOI](https://doi.org/10.48550/arXiv.2601.16713)
- Solène Tarride, Christopher Kermorvant (2024). [Revisiting N-Gram Models: Their Impact in Modern Neural Networks for Handwritten Text Recognition](https://arxiv.org/abs/2404.19317). arXiv. [DOI](https://doi.org/10.48550/arXiv.2404.19317)
- Steve Tinney (2019). [ATF Inline Tutorial](https://oracc.museum.upenn.edu/doc/help/editinginatf/primer/inlinetutorial/index.html). Oracc.
- TRACCERR (consulted 2026). [Qwen3-VL-8B-Instruct-Cuneiform-v4](https://huggingface.co/TRACCERR/Qwen3-VL-8B-Instruct-Cuneiform-v4). Hugging Face.
- Thorsten Brants, Ashok Popat, Peng Xu, Franz Josef Och, Jeffrey Dean (2007). [Large Language Models in Machine Translation](https://aclanthology.org/D07-1090/). Proceedings of the 2007 Joint Conference on Empirical Methods in Natural Language Processing and Computational Natural Language Learning (EMNLP-CoNLL).
- Tiantong Lu, Jerry Cheng, Adam G. Anderson (2026). [From Signs to Sequences: Compositional Synthesis for Cuneiform Recognition Across Periods and Collections](https://arxiv.org/abs/2611.35319). arXiv. [DOI](https://doi.org/10.48550/arXiv.2611.35319)
- Timo Homburg, Lukas Ahlborn, Kai-Christian Bruhn, Hubert Mara (2025). [The Mainz Cuneiform Benchmark Dataset Series: Sign Annotations of 3D Rendered Tablets](https://doi.org/10.5334/joad.172). Journal of Open Archaeology Data. [DOI](https://doi.org/10.5334/joad.172)
- Tobias Dencker, Pablo Klinkisch, Stefan M. Maul, Björn Ommer (2020). [Deep learning of cuneiform sign detection with weak supervision using transliteration alignment](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0243039). PLOS ONE. [DOI](https://doi.org/10.1371/journal.pone.0243039)
- Vineel Pratap, Awni Hannun, Gabriel Synnaeve, Ronan Collobert (2022). [Star Temporal Classification: Sequence Classification with Partially Labeled Data](https://arxiv.org/abs/2201.12208). arXiv. [DOI](https://doi.org/10.48550/arXiv.2201.12208)
- Wentao Che, Esteban Garcés Arias, Asim Niaz, Andreas Bender, Enrique Jiménez (2026). [Automated sign detection across the Electronic Babylonian Library: A large-scale dataset and end-to-end cuneiform OCR pipeline](https://arxiv.org/abs/2606.22608). arXiv. [DOI](https://doi.org/10.48550/arXiv.2606.22608)
- Zack Williams (2025). [NabuOCR: Neural Cuneiform Transliteration](https://huggingface.co/boatbomber/NabuOCR). Hugging Face.
- Zengwei Yao, Wei Kang, Xiaoyu Yang, Fangjun Kuang, Liyong Guo, Han Zhu, Zengrui Jin, Zhaoqing Li, Long Lin, Daniel Povey (2024). [CR-CTC: Consistency regularization on CTC for improved speech recognition](https://arxiv.org/abs/2410.05101). arXiv. [DOI](https://doi.org/10.48550/arXiv.2410.05101)
- Ziyin Zhang, Ning Lu, Minghui Liao, Yongshuai Huang, Cheng Li, Min Wang, Wei Peng (2023). [Self-distillation Regularized Connectionist Temporal Classification Loss for Text Recognition: A Simple Yet Effective Approach](https://arxiv.org/abs/2308.08806). arXiv. [DOI](https://doi.org/10.48550/arXiv.2308.08806)
- electronic Babylonian Library (consulted 2026). [electronic Babylonian Library](https://www.ebl.lmu.de). eBL.
