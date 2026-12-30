# Reproducing Cuneiform Reader 1.0

Reader 1.0 reads ten periods with one sign model. You can run the released weights, inspect the training code and check the benchmark results. Repeating training requires additional data.

[Try browser OCR](https://cuneiformexplorer.org/read/) · [Download the Reader](https://cuneiformexplorer.org/reader/) · [Compare results](https://cuneiformexplorer.org/benchmark/) · [Assemble the source](../research/README.md)

Code paths below start in the assembled directory. Model filenames such as `arch.json`, `vocab.json` and `gate.json` may have a hash prefix in the ONNX archive.

## 1. Overview

Reader 1.0 has two layers.

1. **The sign reader.** One network reads every period. It is a segmentation-free CTC model that reads a whole tablet face at once and emits sign names with line breaks. The released network is the epoch 24 checkpoint ("E24") of one joint training run over ten periods: Ur III (`ur3`), Old Babylonian (`ob`), Middle Babylonian (`mb`), Neo-Babylonian (`nb`), Neo-Assyrian (`na`), Late Babylonian (`lb`), Old Akkadian (`oakk`), Early Dynastic III (`ed3`), Old Assyrian (`oa`) and Achaemenid (`ach`). Training started from ImageNet-22k ConvNeXt-S weights. No earlier tablet reader supplied weights.
2. **Per-period decoding and words.** At read time, a period-specific sign n-gram model guides a CTC beam search. A period-specific word model then turns sign names into transliterated words. Early Dynastic III is experimental and has no word model.

Main entry points:

| Step | Public path |
|---|---|
| Training driver | `scripts/studies/i717_train.py` |
| Inputs, reserved IDs, initialisation | `scripts/studies/i717_inputs.py`, `scripts/studies/i717_init.py` |
| Per-epoch sampling plan | `src/cuneiform/reader/joint_draw.py`, `src/cuneiform/reader/paired_draw.py` |
| Training step, loss, optimiser | `scripts/studies/i472_profile.py` (`step`), `scripts/studies/i472_pair.py` (`train_epoch`) |
| Batch loading and augmentation | `src/cuneiform/reader/paired_loader.py`, `src/cuneiform/reader/face_ctc.py` |
| Network | `src/cuneiform/reader/face_ctc.py` (`FaceCTC`), `src/cuneiform/reader/convnext_trunk.py` |
| Epoch checkpoints and diagnostics | `scripts/studies/i713_train.py`, `scripts/studies/i472_validation.py`, `src/cuneiform/reader/paired_checkpoint.py` |
| Export of the final epoch | `scripts/studies/i717_export.py` |
| Job definition (settings, expected step counts) | `jobs/specs/i717_train.py` |
| Read-time decoding | `src/cuneiform/face_read.py`, `src/cuneiform/reader/decode.py` |
| Word models | `src/cuneiform/word_model_train.py`, `src/cuneiform/reading.py`, `src/cuneiform/word_layer.py` |
| Reading photos with the release | [Desktop Reader instructions](../reader/README.md) |

## 2. What you can and cannot reproduce

### What you can check

- **Reading with the released weights.** The reader source ZIP and the ONNX model ZIP run Reader 1.0 on a CPU. A CDLI catalogue lookup can supply an object type that affects the reading. For a repeatable comparison, use the same photo files and `--local-only` to skip catalogue requests. Every installed file is checked against its SHA-256 ([the desktop Reader guide](../reader/README.md)).
- **Scoring.** [The scoring guide](../reader/SCORING.md) explains how to score one reading against your own transcription. The [benchmark kit](../benchmark/EVALUATE.md) scores your predictions and compares them with Reader 1.0’s recorded counts on the same objects. The full set covers 2,629 objects.
- **The per-epoch period quotas.** `joint_draw.quotas` takes only the period counts written into `src/cuneiform/reader/joint_draw.py`. It needs no data and gives the exact number of training faces drawn from each period in each epoch (Section 6.2).
- **The architecture and the starting trunk.** The ConvNeXt-S ImageNet-22k checkpoint is public. Its URL and SHA-256 are pinned in `src/cuneiform/reader/convnext_trunk.py`. The model's `arch.json` (`{"encoder": "cnxt", "encoder_size": "s"}`) and `vocab.json` are in the ONNX model ZIP.
- **ONNX parity.** The model ZIP's `gate.json` records the tolerances and the measured maximum differences between the ONNX exports and PyTorch.

### What you need to repeat training

- **The training images.** The training faces were cut from CDLI and eBL photographs. Those photographs carry their providers' terms, and we do not redistribute them. The snapshot contains no photographs, crops, reference editions or model weights (`README.md`).
- **The crop manifests, split records and training indices.** The training scripts read pinned input records: two ordered training indices, crop ledgers, a split record and a precomputed epoch plan. The snapshot does not include them. Each one is checked by SHA-256 before use (for example `TRAIN`, `PREFLIGHT` and `SPLIT` in `scripts/studies/i717_inputs.py` and `scripts/studies/i717_init.py`). A rebuilt corpus will not match these digests, so the scripts stop by design. To retrain on your own corpus, replace the pins with your own records. The method stays the same, but the result will not be bit-identical.
- **Sealed held-out membership.** Some held-out sets are reserved for future confirmation. Their membership is not published (Section 5).
- **The training revision of the code.** The snapshot includes source maintenance made after training (`README.md`). Its code identity differs from the training run's, so only the method is reproduced, not the exact revision.
- **Bit-identical weights, even with identical data.** GPU kernels, including CTC, are not deterministic. Training was not run with deterministic flags.
- **Run-to-run variation.** Only one 24-epoch run (seed 79) exists for this recipe. Seed-to-seed variation of the final model has not been measured.
- **The word-pair builder and some word recipes.** The snapshot has the word-model trainer but not the command that builds training pairs. It also omits the special options used by the Old Akkadian and Late Babylonian word models (Section 10).

## 3. Environment and hardware

**Training environment.** One NVIDIA GeForce RTX 5070 (12 GB) on Windows 11. The training configuration specifies Python 3.12 with PyTorch 2.11.0 (CUDA 12.8 build). PyTorch is pinned in the snapshot's `uv.lock` (`torch` 2.11.0, with `+cu128` and `+cpu` variants). The export toolchain recorded in each ONNX manifest is torch 2.11.0+cu128, onnx 1.23.2, onnxruntime 1.32.0 and onnxscript 0.7.2.

The job set `GOLD_PARSE=v7`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` (`jobs/specs/i717_train.py`). The script also sets OpenCV and PyTorch to one CPU thread each. It caps the process at 88% of GPU memory (`torch.cuda.set_per_process_memory_fraction(0.88)` in `scripts/studies/i717_train.py`). Batches load in 4 worker processes with pinned memory (`scripts/studies/i472_pair.py`).

**Observed resources.**
- Each epoch took 12,183 to 12,537 s in the training loop, about 3.4 h. The 24 epochs took 296,378 s, or 82.3 h.
- From checkpoint times, the whole run took an estimated 84 h of wall-clock time. Per-epoch validation and checkpointing took a few minutes each.
- Peak allocated GPU memory per epoch was 5.9 to 6.8 GB, and peak reserved memory was 9.1 to 9.8 GB. No epoch ran out of memory. In every epoch the largest batch was one oversize face of 64,872 to 75,048 grid cells.
- Each epoch checkpoint (`state.pt`, including optimiser state) is about 428 MB. All 24 take about 10 GB.
- The script will not start an epoch unless the output drive has at least 50 GiB free plus 0.5 GiB for each remaining epoch, and the drive holding the source has at least 15 GiB free (`space` and `checkpoint_space` in `scripts/studies/i713_train.py`).

**Research environment.** Follow the [Python 3.12 setup and CPU tests](../research/README.md#assemble-and-test). Training needs a CUDA GPU and the CUDA 12.8 build of PyTorch, which the `research` dependency group selects (`[tool.uv.sources]` in `pyproject.toml`).

**Released reader environment.** The reader runs on onnxruntime on a CPU with Python 3.12 (`uv sync --locked --python 3.12 --no-default-groups --group portable`). One CPU read used about 6.3 GiB of memory ([the desktop Reader guide](../reader/README.md)).

## 4. Inputs and data preparation

### 4.1 Sources

Training faces come from photographs of transliterated tablets in two sources: CDLI (photos and catalogue) and eBL (fragment photos). For the five added periods, each candidate's photo was fetched in a fixed order of options. The options were CDLI's main photo as served or eBL's API photo downscaled to 2,400 px, and each fetch kept a provenance record. Labels come from those sources' transliterations, parsed into visible sign names. See the docstrings of `scripts/studies/i541_v7_candidates.py`, `scripts/data/ebl_photos.py` and `scripts/data/build_face_dataset.py`.

### 4.2 From photo to training face

`scripts/data/build_face_dataset.py` and `src/cuneiform/reader/face_arrays.py`:

1. **View selection.** The obverse and reverse are taken from each photo by the view filter (`src/cuneiform/viewfilter.py`). It skips colour charts, scale bars, envelopes and edge strips that the plain layout rule would take for faces.
2. **Normalisation.** Each face is converted to grey and deskewed. CLAHE is applied (clip limit 2.5, 8 × 8 tiles). The face is then resized so the mean line pitch is 64 px. The pitch comes from the reference line count for training and from detector sign-box heights at read time.
3. **Columns and bands.** In a column build (`COLUMNS=1`), a face with several reference columns gives one sample per column. The face is split into equal-width parts. Obverse columns run left to right and reverse columns right to left. A sample is capped at 24 reference lines, with longer faces cut into bands, and at 2,000 px width (`MAX_LINES`, `MAX_W`). Of the 95,392 original-period rows, 3,268 are bands. So are 596 of the 19,955 added-period rows (`scripts/studies/i472_bands.py`).
4. **Target.** The target is the face's visible sign sequence, with a `<nl>` token between lines. It is parsed with gold parse `v7` (`GOLD_PARSE=v7`). Builds record what they drop and why (`drops.json`, `tablet_drops.jsonl`).
5. **Size rule.** Rows under 32 px on a side, or with more than 400 target tokens (signs plus `<nl>`), are left out (`src/cuneiform/facefilter.py`). The training inputs repeat the 400-token cap and also require at least one sign (`material` in `scripts/studies/i717_inputs.py`).

### 4.3 The training inventory

Training uses two ordered indices (`scripts/studies/i717_inputs.py`, counts in `src/cuneiform/reader/joint_draw.py`):

| Group | Period | Training rows (faces, columns or bands) |
|---|---|---:|
| Original | `ur3` | 57,667 |
| Original | `ob` | 9,631 |
| Original | `mb` | 772 |
| Original | `nb` | 12,250 |
| Original | `na` | 15,072 |
| Original total | | 95,392 |
| Added | `ed3` | 8,567 |
| Added | `oakk` | 4,678 |
| Added | `lb` | 3,170 |
| Added | `oa` | 2,525 |
| Added | `ach` | 1,015 |
| Added total | | 19,955 |
| All | | 115,347 |

The original rows come from 56,202 distinct object IDs and the added rows from 8,257. A face can give several rows, as columns or bands.

Every row's crop is checked against its recorded SHA-256 when it is loaded, and again for dimensions after decoding (`image` in `src/cuneiform/reader/paired_loader.py`).

### 4.4 Vocabulary

The output layer has 1,357 classes: CTC blank, unknown, `<nl>` and 1,354 sign names (`src/cuneiform/reader/vocab.py`). The released `vocab.json` lists the 1,355 non-blank, non-unknown entries. Class order was taken from an earlier pilot reader's vocabulary, and no weights were taken from it (`scripts/studies/i717_init.py`, `scripts/studies/i717_inputs.py`). A digest binds every training row and the ordered vocabulary (`pc.input_digest`, checked against `TRAIN`).

## 5. Exclusions and held-out sets

The rule: **no evaluated object, and no other record of the same physical object, may appear in training.** Other manuscripts of the same composition and recurring formulae are legitimate training material.

How this was enforced:

- **Evaluation tablets out at build time.** The face builder drops every evaluation tablet: test hold-outs, validation sets, frozen manifests and benchmark splits. It also drops any eBL fragment whose CDLI number is excluded or is shared with an excluded fragment (`scripts/data/build_face_dataset.py`).
- **Internal reservations.** Training also leaves out 2,696 reserved IDs (`reserved` in `scripts/studies/i717_inputs.py`). These are 2,250 internal hold-outs across the five original periods, used for the per-epoch diagnostic, and 446 internal reservations across the five added periods. One further object, reassigned from another period, is excluded explicitly (`src/cuneiform/reader/paired_seeds.py`).
- **Same-object closure.** The reserved set is closed over known ID aliases (CDLI numbers, museum numbers, eBL fragment links: `src/cuneiform/idaliases.py`). The script stops if any training row, or any alias of one, falls in the closed set (`material` and `paths` in `scripts/studies/i717_inputs.py`).
- **Diagnostic split disjoint from training.** The diagnostic population must be exactly 2,250 IDs and disjoint from training (`scripts/studies/i472_validation.py`, `scripts/studies/i717_export.py`).
- **Checks on text models.** Sign language models and word pairs leave out evaluation texts, other records of evaluation objects and near-verbatim copies. Near-verbatim means sign 3-gram Jaccard ≥ 0.8, or ≥ 0.8 of the evaluation text's 3-grams covered (`src/cuneiform/wordpairs.py`, `src/cuneiform/sign_lm_fit.py`).
- **Retrospective check.** After training, all 115,347 training faces and their 64,459 source texts were checked against protected IDs, museum keys and text matches for the confirmation panels. None were found. The remaining alias matches all linked to shared compositions, not the same object. Sixteen very short references were below the minimum length of the text-match screen and could not be tested by it.
- **Benchmark overlap.** The benchmark kit's `training_links.tsv` lists zero direct, alias, related or possible links between E24's training data and the benchmark objects in every period.

**Held-out evaluation.** The training policy reserves these references for evaluation and excludes them from model selection and calibration. The retrospective overlap check could not screen 16 short references. See the [benchmark](../benchmark/) for the published evaluation sets.

## 6. Model architecture and training

### 6.1 Network

`FaceCTC` (`src/cuneiform/reader/face_ctc.py`) with `encoder="cnxt"`, `encoder_size="s"` (`ARCH` in `scripts/studies/i717_init.py`):

- **Input.** One grey channel, `x = (g/255 − 0.5)/0.25`. Each sample is cropped to a multiple of 16 px in height and 4 px in width and padded with its own mean (`face_arrays.batch`).
- **Trunk.** The first three ConvNeXt-S stages: widths 96/192/384, depths 3/3/27 (`SIZES["s"]`). Stage 4 and the classification head are not used.
  - The later downsamplings keep stride 2 in height but stride 1 in width. Width taps are dilated by 1, 2 and 4, so the output grid is H/16 × W/4 and keeps the pretrained receptive fields.
  - The RGB stem is folded exactly into a grey stem. A LayerNorm and a 1 × 1 convolution project to 256 channels (`src/cuneiform/reader/convnext_trunk.py`).
  - During training each ConvNeXt block uses activation checkpointing. Stochastic depth is off.
- **Heads.** A horizontal BiLSTM (192 per direction) runs along each grid row. A vertical BiLSTM (128 per direction) runs along each column. A linear layer maps to 1,357 classes (`ARCH_DEFAULT`).
- **CTC sequence.** Each face's valid cells are flattened in row order into one CTC sequence. Padding frames get a confident blank, with a blank logit of 30 (`flatten_cells`).
- **Size.** 35,645,101 parameters.

### 6.2 Sampling (one epoch)

`joint_draw.plan_epoch` and `paired_draw.batch_draws`:

- **Original-period rates.** Draws are proportional to the square root of each period's row count. No period may exceed three passes over its rows (`period_shares`). One epoch draws 95,392 original-period faces, the size of the original pool.
- **Added-period rates.** Each added period is tied to an original-period neighbour (`src/cuneiform/periods.py`): `ed3` and `oakk` to `ur3`, `oa` to `ob`, and `lb` and `ach` to `nb`. Its rate is its row count times the neighbour's per-row rate. The added rates are then scaled to a fixed 19,324 draws per epoch (`ADDED_DRAWS`).
- **Rounding.** Shares become integers by cumulative largest-remainder rounding across epochs, so totals hold exactly (`apportion`).
- **Result.** Every epoch draws 114,716 faces. Epoch 1's draws:

| `ur3` | `na` | `nb` | `ob` | `ed3` | `lb` | `oa` | `oakk` | `mb` | `ach` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 39,094 | 19,986 | 18,019 | 15,977 | 5,808 | 4,663 | 4,189 | 3,171 | 2,316 | 1,493 |

  In every epoch, each period's count is within one face of epoch 1's. `mb` hits the three-pass cap (3 × 772). You can reproduce these numbers without data:

  ```python
  from cuneiform.reader import joint_draw as j
  j.quotas(j.ORIGINAL, j.ADDED, 1)
  ```

  The training script stops if an epoch's realised period counts differ from these quotas.
- **Row selection.** Within each period, rows are drawn as independent seeded permutations. A partial pass never repeats a row.
- **Batching.** The plan's random generator draws a 64-bit seed for each slot. Slots are shuffled, then packed in blocks of 256 by area. A batch holds at most 18,000 grid cells, counted as `(h/16)·(w/4)` per padded face. It also keeps a 1.6× allowance for scale jitter. A face too large for that budget trains alone in its own batch (`_pack`, `max_cells=18000`). Batch order is shuffled too.
- **Seeds.** The plan depends only on the ordered inputs, the seed (79) and the epoch number. Its keys are `paired-draw:79:<epoch>` and `joint-draw:79:<epoch>`. Restarting does not change it. The recorded epochs had 48,088 to 48,286 updates, 1,156,291 in total (`COUNTS` in `jobs/specs/i717_train.py`), or about 2.4 faces per update.

### 6.3 Augmentation

The defaults of `face_ctc.augment_face` apply. Each face's Python and NumPy random streams are reseeded from its slot seed before augmentation (`paired_loader.image`), so the same plan replays the same augmentation.

- **Scale.** Uniform 0.75–1.25, with an extra width stretch of 0.9–1.1.
- **Rotation.** With probability 0.5, uniform −2° to +2°, with replicated borders.
- **Contrast and brightness.** Contrast ×0.7–1.3 and brightness ±25 grey levels.
- **Blur.** Gaussian, with probability 0.3 and σ 0.5–1.5.
- **Noise.** Gaussian, with probability 0.3 and σ 6.

No masking, elastic warp or line cutting was used.

### 6.4 Initialisation

`scripts/studies/i717_init.py`:

- **Seed.** `torch.manual_seed(79)` and `random.seed(79)`.
- **Trunk.** Load the official ImageNet-22k ConvNeXt-S checkpoint `convnext_small_22k_224.pth`, SHA-256 `4f20d49d…d8374`. The trunk then fine-tunes from those weights.
- **Heads.** Random initialisation. The output layer's blank bias is set from the expected blank share of training frames, 0.987767, which gives a bias of 11.6055 (`intermediate_ctc.initialize`, rule `prior`).
- **Layout.** Channels-last memory format.

### 6.5 Optimiser, loss and schedule

- **Optimiser.** AdamW with weight decay 1e-4 and three parameter groups with peak learning rates (`PEAKS`):
  - pretrained trunk 1e-4 (`ENCODER_LR`)
  - new trunk projection 5e-4
  - BiLSTMs and output layer 5e-4
- **Schedule.** `OneCycleLR` over 1,156,341 steps, the 1,156,291 updates plus a 50-step cushion (`Schedule.steps`), with `pct_start=0.1`. Warm-up takes the first 10% of steps, about 2.4 epochs. Its other settings are PyTorch defaults: start at max/25, cosine annealing to max/25e4, and AdamW β1 cycled between 0.85 and 0.95. The run ends near zero learning rate.
- **Precision.** bfloat16 autocast on CUDA for the forward pass. CTC is computed in float32 from the log-softmax.
- **Loss.** `ctc_loss` with blank 0, `zero_infinity=True` and no reduction. Each face's loss is divided by its target length, then averaged over the batch.
- **Gradient clipping.** Global norm 5.
- **Step guard.** A step stops the run unless every per-face loss and the gradient norm are finite and positive (`step` in `scripts/studies/i472_profile.py`).
- **Length.** 24 epochs (`EPOCHS` in `src/cuneiform/reader/joint_draw.py`), fixed in advance with no early stopping.

### 6.6 Checkpoints and restarts

After each epoch the script runs the diagnostic (Section 7.1). It then writes `e<N>/` with `state.pt` (network, optimiser, scheduler, Python, PyTorch and CUDA random states), `inputs.json`, `epoch<N>.json`, the diagnostic decodes and `hashes.json`. The folder is staged first and then renamed, so an interrupted write never leaves a partial epoch (`write_epoch` in `scripts/studies/i713_train.py`).

On restart the script resumes only from complete, hash-verified epochs. It refuses a changed schedule, vocabulary, inputs or code identity (`checked_epochs`, `paired_checkpoint.restore`). Live training requires a clean source checkout, and the commit is recorded. The recorded run trained all 24 epochs in one process.

### 6.7 Command lines

These commands document the original job (`jobs/specs/i717_train.py`). They require the training files listed in Section 2, including the split record read by `reserved` in `scripts/studies/i717_inputs.py`.

```sh
GOLD_PARSE=v7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  CUDA_VISIBLE_DEVICES=-1 \
  uv run python scripts/studies/i717_train.py logs data            # CPU check of inputs and existing epochs
GOLD_PARSE=v7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run python scripts/studies/i717_train.py logs data --live     # train
```

`logs` holds the input records and `data` is the data root. Training recomputes each epoch’s plan and checks its digest. Set `OUTPUT` in `scripts/studies/i717_train.py` to an absolute checkpoint path with no links (`safe_path` in `scripts/studies/i713_train.py`).

The training script writes `logs/i717_train_results.json`. Export also requires two records written by the original jobs, `logs/i717_profile.verdict.json` and `logs/i717_train.verdict.json`. The snapshot omits both. The exporter (`scripts/studies/i717_export.py logs data --verdict-sha <sha256> --manifests-sha <sha256>`) checks these records, all 24 epoch manifests and the final optimiser state before writing `face.pt`, `vocab.json`, `arch.json` and `meta.json`.

For a new corpus, supply your own indices, plans, job records and matching checksums. Keep the sampling, augmentation, network and schedule code unchanged to follow this recipe.

## 7. Validation and model selection

### 7.1 Per-epoch diagnostic (monitoring only)

After every epoch the model runs greedy CTC decoding on a fixed internal hold-out: 2,250 tablets (3,720 face rows) from the five original periods, relabelled under parse `v7` (`scripts/studies/i472_validation.py`). It reports sign error rate (Levenshtein distance between sign sequences divided by reference signs, ignoring `<nl>`), per-period SER and the shares of blank and `<nl>` frames. At epoch 1 the run stops if the model has collapsed (blank share < 0.8 or `<nl>` share > 0.1: `face_ctc.collapse_problem`). This diagnostic never selects a checkpoint.

Recorded diagnostic SER:

| Epoch | 1 | 2 | 4 | 6 | 8 | 12 | 16 | 20 | 22 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|
| SER | 0.9998 | 0.5448 | 0.4318 | 0.3885 | 0.3639 | 0.3428 | 0.3206 | 0.3210 | 0.3170 | 0.3175 |

At epoch 24 the per-period SER was `ur3` 0.214, `ob` 0.393, `nb` 0.339, `na` 0.415 and `mb` 0.524. The mean training loss per epoch fell from 4.687 (epoch 1) to 1.401 (epoch 24).

### 7.2 Selection

- **Fixed in advance.** The rule before training was to validate epoch 24 externally against the saved readers, with no automatic switch (`PROFILE.rule` in `jobs/specs/i717_train.py`). The export keeps the last epoch (`keep="last"`, `kept_epoch=24`) and no selection tablets (`sel_pids=[]`).
- **External validation.** E24 was compared with the earlier readers on matched validation photographs: 838 objects on six original-period panels and 672 objects on five added-period panels, using each period's decoder and common scoring (`jobs/specs/i717_original.py`, `jobs/specs/i717_added.py`, `jobs/specs/i724_decoder.py`). Reported measures included sign F1, exact lines, omitted and invented lines, quantities, paired tablet-bootstrap intervals and wrong-tablet controls.
- **First comparison.** Against the earlier readers, E24 gained exact lines in all five added periods. In Early Dynastic III, however, it omitted many more lines (long readings were lost). In Ur III it lost exact lines, mostly numeral lines. The other original periods did not separate from the earlier five-period reader. No adoption was made at that point.
- **Adoption.** The sign n-gram models for the five original periods were then refitted to the `v7` labels. With them, E24 gained exact lines in all five original periods, Ur III included, though only Ur III separated in descriptive paired intervals. Explicit quantity pairs were audited separately. E24 was then adopted as the single sign reader for all ten periods, with the refitted sign models for the original periods and native sign models for the added ones. Early Dynastic III is marked experimental.
- **Test sets.** Test sets were not used for selection.

## 8. Decoding

Settings per period from each `manifest-<code>.json` in the ONNX model ZIP (`read.env`). Code paths: `src/cuneiform/face_read.py`, `src/cuneiform/reader/decode.py`.

- **Line count and scale (`NSCALE=detr`, `DETR_K=1.0`).** The eBL Deformable DETR sign detector (Che 2025, Zenodo) finds sign boxes. The face's line count is face height divided by the median height of boxes with score ≥ 0.3. The face is then scaled to a 64 px line pitch. With fewer than 3 boxes, a heuristic estimate is used. Faces with few boxes are detected again at twice the scale.
- **Beam search (`decode.beam_lines`).** CTC prefix beam search, width 16, prune −8 nats. The score is `log P_ctc + α·log P_LM + β·(number of signs)`, with α = 0.3 and β = 1.0. The sign n-gram context resets at each line break. A blank penalty is subtracted from blank log-probabilities: `LM_BLANK` 0.0 for `ur3`, 0.5 for `ob` and 1.0 for every other period.
- **Sign models.** Each period has its own sign n-gram model (`cuneiform-reader-1.0-sign-model-<code>.pkl`). The fitting code is `src/cuneiform/sign_lm_fit.py` (`scripts/recog/build_signlm.py`). Training texts and evidence for these models are documented separately.
- **Other settings.**
  - view filter `v0`, edges `v3`, envelope `v0`, sparse re-detection `v0`
  - live crops through a quality-95 JPEG round trip
  - no column split: a multi-column face is read as one column
  - CDLI object type from the catalogue for CDLI lookups, absent for local files and eBL inputs
- **Sign confidence.** Each sign's confidence comes from one legal CTC path (`src/cuneiform/reader/ctc_witness.py`).

**Calibration and the `?` mark.** For each period except Early Dynastic III, an isotonic map from sign confidence to P(correct) was fitted on a validation read of Reader 1.0. It uses 20 equal-count bins, and tied confidences share a bin (`isotonic-20bins-v2`, `src/cuneiform/calibration.py`). A sign gets `?` when its confidence is at or below the 20% quantile of the scored signs' confidences (`DOUBT_BUDGET = 0.2`, `fit_doubt` in `src/cuneiform/edition.py`). Thresholds and fit sizes from the manifests:

| Period | `ur3` | `ob` | `mb` | `nb` | `na` | `oakk` | `oa` | `lb` | `ach` |
|---|---|---|---|---|---|---|---|---|---|
| `?` at or below | 0.833 | 0.522 | 0.399 | 0.538 | 0.6984 | 0.4068 | 0.572 | 0.424 | 0.646 |
| Signs fitted | 12,914 | 15,531 | 12,116 | 9,517 | 10,403 | 6,050 | 25,693 | 16,221 | 15,279 |

Early Dynastic III has no calibration. Its manifest states that its confidences are uncalibrated.

## 9. Export and packaging

`scripts/studies/i717_export.py` writes the final weights with their lineage. The lineage covers training-index digests, initial state, schedule and per-epoch period draws.

The PyTorch model is exported to ONNX (`src/cuneiform/reader/face_onnx.py`) and checked against PyTorch. Tolerances: reader `logits_rel` ≤ 0.001, `conf_max_diff` ≤ 0.0005; detector logits ≤ 0.001, boxes and scores ≤ 0.0001; word taggers ≤ 0.0001. Measured maxima: reader 0.00043 and 0.00017; all networks passed (`gate.json` in the ONNX model ZIP). The release format and installer are in `src/cuneiform/portable/release.py`.

## 10. Word layer

`src/cuneiform/word_layer.py` runs each predicted line's sign names through the period's word model. The model predicts each sign's value, any determinative and whether a word ends after it, and writes ATF words (`src/cuneiform/reading.py`). There are two kinds of model.

- **Backoff** (`ReadingModel`): for each sign, take the most frequent label of the first context window seen at least twice in training. Windows run s−2..s+2, then s−1..s+1, then (s, s+1), then (s−1, s), then s alone. Fitted on every pair; nothing is tuned.
- **BiLSTM tagger** (`TaggerNet`): 128-d sign embeddings, a 2-layer bidirectional LSTM with 256 units per direction and dropout 0.2, and label and word-end heads. A seeded 1/50 of the texts, at least 50 (split seed 0), is held out to choose the epoch. Labels seen fewer than twice are not trained and never output. Signs the tagger has no embedding for, because they were seen fewer than twice, are labelled by a backoff model fitted on the same training texts and saved inside the model (`src/cuneiform/word_model_train.py`).

Released word models. Kind, text counts (including any held-out texts) and parses come from each word model's `.meta.json` in the ONNX model ZIP. Epoch details are from the training records. Some word models use an older parse than the `v7` used for sign targets.

| Period | Kind | Texts | Parse (`gold_parse`, `gold_words`) | Notes |
|---|---|---:|---|---|
| `ur3` | backoff | 76,609 | v7, v2 | |
| `ob` | backoff | 18,910 | v7, v2 | |
| `oakk` | backoff | 7,158 | v7, v2 | Adds numeral-group entries; lines cut at gaps, gapped words left out |
| `oa` | backoff | 4,434 | v7, v2 | |
| `lb` | backoff | 3,059 | v7, v2 | Label rule: name support 0.9 |
| `ach` | backoff | 1,426 | v7, v2 | |
| `nb` | BiLSTM | 11,242 | v5, v2 | 6 epochs, epoch 5 kept |
| `na` | BiLSTM | 12,960 | v5, v2 | eBL texts only, 6 epochs, epoch 5 kept |
| `mb` | BiLSTM | 984 | none recorded, v1 | 8 epochs, epoch 7 kept (50 texts held out) |

- **Training pairs.** Pairs come from CDLI and eBL transliterations of each period. The same guards as the sign models apply (Section 5). The pair builder records the texts used in a sources sidecar. The released `.sources.json` files list the training text IDs, so they identify the training texts. The snapshot does not include the command that rebuilds pairs from them.
- **Slimming.** Released models are slimmed to the entries used at read time. Tagger weights, signs and labels are unchanged (`slimmed.how` in each manifest).
- **Reproducibility.** The trainer for the standard kinds is `python -m cuneiform.word_model_train CODE OUT --kind bilstm|backoff [--epochs N] [--seed 0] [--source cdli|ebl]`. The snapshot does not include the pair-building command or the special options of the Old Akkadian and Late Babylonian models. Those two models cannot be rebuilt from the snapshot alone.
- **Trained texts.** A tablet whose text trained a word model still gets words in a portable read, but it is listed as trained, so its words may be recalled rather than read.

## 11. Expected results and tolerances

**Earlier evaluation.** Use the [2,629-tablet benchmark](../benchmark/README.md) for cross-model comparisons. On the separate sign evaluation (1,417 tablets with references, all lines) Reader 1.0 scored as follows. The 95% intervals come from resampling tablets ([the desktop Reader guide](../reader/README.md)).

| Period | Tablets | Sign F1 (95% interval) | Exact / eligible lines | Unpaired reference lines |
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

**Tolerances.**

- **Reading with the released files.** On the same engine and device, with the same photo file and catalogue answer, expect the same draft. This is how the pipeline is designed; it has not been measured as a tolerance. ONNX and PyTorch agree within the gate tolerances in Section 9. CPU and GPU reads can still differ on quantities and omit different lines ([the desktop Reader guide](../reader/README.md)), and arithmetic precision alone can change a sign.
- **Retraining with the same recipe on a comparable corpus.** No measured tolerance exists, because only one seed was trained. As a sanity check, compare the per-epoch diagnostic trajectory (Section 7.1) and the exact per-epoch period draws (Section 6.2). On a different hold-out, absolute SER will differ.
- **Training health.** Epoch-1 diagnostic SER is near 1.0 while the model is still mostly emitting blanks. It fell to 0.545 by epoch 2 in the recorded run. A run whose blank share is under 0.8 at epoch 1 has collapsed and stops.

## 12. Research path versus the portable reader

| Aspect | Research path (training and validation reads) | Portable Reader 1.0 |
|---|---|---|
| Engine | PyTorch on CUDA with bfloat16 autocast | onnxruntime on the CPU, float32; optional PyTorch pack |
| Detector | eBL DETR, run on the GPU in research reads | Same network from its ONNX export, on the CPU |
| Crops | Saved or live crops, as each job states | Live crops through a quality-95 JPEG round trip |
| Columns | Some research sets were read with column splits | No column split |
| Object type | From the catalogue snapshot | From the CDLI API at read time |
| Words | Scored only on tablets not in word training | Words on every tablet; trained tablets are marked |

The snapshot's shared Python sources match the Reader 1.0 source download (`README.md`). Each source file is listed with its SHA-256 in `SHA256SUMS`.

## 13. Troubleshooting

**Training**

- *A script stops with "drift", "changed input" or "unexpected diagnostic population".* These are identity checks against the original pinned records. On a rebuilt corpus, replace the pins and recompute your own plan.
- *"exposure changed" or "joint plan drift".* The realised period counts or plan digest differ from the expected ones. Check the input order. The plan depends on row order, seed and epoch.
- *"epoch one collapse".* The model emits almost no blanks or too many line breaks after epoch 1. Check the targets (signs plus `<nl>`), the blank-bias initialisation and the learning rates.
- *"bad training step".* A face's CTC loss or the gradient norm was not finite or positive. Rows whose target cannot align with their grid are refused when they are loaded ("invalid or unalignable target").
- *Slow steps on ConvNeXt.* Keep `DW_KERNEL = "native"` (`src/cuneiform/reader/convnext_trunk.py`). Almost every batch has a new shape, and with cuDNN each new shape costs 0.3 to 1.9 s of host time per depthwise convolution.
- *GPU memory.* The recorded run peaked at 6.8 GB allocated on a 12 GB card capped at 88%. The peak came from single oversize faces of up to about 75,000 cells, which train whole whatever `max_cells` is. On a smaller card, the levers are the builder's `MAX_W` and `MAX_LINES` or a narrower scale jitter. Either changes the data or the plan, so the run no longer follows this recipe.
- *Disk.* The script will not start an epoch without the free space in Section 3.
- *Restart.* Restart with the same command. Only complete epochs are reused, and partial epoch folders are ignored.

**Reading**

- Follow [the desktop Reader guide](../reader/README.md). If verification fails, extract a clean copy of the verified ZIP into a new folder.
- Use `--home` consistently if you keep several releases. Expect several minutes for a photo that needs the second, higher-resolution detection pass.
