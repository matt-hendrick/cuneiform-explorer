"""The drafts release (IDEAS I-529): one numbered folder of data files that the public site, Cuneiform Explorer
(a separate repository, I-530), builds from. This repository writes releases; the site reads them.

  files.py     the typed models of every release file, their one reader and one writer each, schema.json
  figures.py   a measure's figures (release.json's measured) and their provenance: status, reader, decoder, lines,
               numerals, languages, scripts, each given with its source or missing with the reason
  grams.py     sign n-grams and the 256-shard posting files (signgrams/2/, signgrams/3/)
  edited.py    the index of edited CDLI/eBL texts: catalogue facts, sign n-grams, line numbers and links, never the
               edition's text; cached per text on its hash and the parse version
  advisories.py  each tablet's per-surface review advisories (repeat, missing text) from its draft and the read's
               detector evidence, as the period's detector_evidence requires (cuneiform.advisories holds the rules)
  envelopes.py  match envelope inputs to the separate photograph by replaying the crops
  credits.py   verified CDLI captions and artifact links matched by exact source image URL
  notices.py   the sources, credits and terms notices (the release's NOTICE.md and NOTICES.json, hashed files; the
               reader ZIPs' notices and THIRD_PARTY.md): quotes and stated licences only, the owner's licences for
               the project's own material, open items as open, nothing private in public text
  notice_terms.py  their records, one per source group, with private evidence for the provenance file (I-687)
  cohorts.py   a period whose photos were staged as a backlog cohort, possibly on another drive: verified, its photos
               read from the cohort's image folder alone, overlays only on a photo the read proves it read
  measures.py  the period's measured numbers: reads of record, calibration (FINDINGS §65), sign and fact precision
               at the line threshold
  exclusions.py  a measure's exclusion rules from ids alone: the pinned screens, the held-out tablets (an ids-only
               manifest's where there is one) and the tablet accounting
  valgold.py   a validation-only gold folder from the pinned set files of the new periods (held-out tablets left
               out), with its manifest, and its verification
  receipt.py   a regenerated measure's receipt: its origin, the per-tablet gold bytes it was scored on, the gold
               parse, revision and parser, bound to its ser.json and scorecard bytes

Measures (release format 9, I-692; format 10 below). Each entry of a period's measured, sign-only periods included, gives its status:
final_test (a frozen test set read by the drafts' model; measured.test is always this), validation (a frozen val or
dev set) or historical (an earlier figure on any set; on a set that is not frozen, with its run named, published with
frozen_set false). The builder refuses a status the set's frozen role does not allow and a stand-in read of another
set, so a validation figure is never labelled or used as a test figure; the line-threshold precisions are computed on
measured.test alone. The drafts' model is judged by the reader SHA-1s both config.json files record, else by name; a
read by another model (validation or historical only) needs a public model_label. Every figure comes from the read's
own records: sign scores, SER and CER from its ser.json; whole lines (reference, omitted, eligible, exact) and numeral
signs (references, matches, predicted, precision) from its scorecard.parquet (cuneiform.scorecard, counted on
validation and dev reads only, arm "all"; a file with stale inputs or counting rules stops); the scored tablets'
languages from the release's CDLI catalogue, under every id of each object (cuneiform.idaliases); reader and decoder
from its config.json. A figure without a record is None and named in the measure's missing with a plain reason
(scripts always: no source records them); sources names each given figure's record in plain words, and the
provenance file the exact run, file and version. Nothing is scored here. A named run (a stand-in, with its reason)
is published as not the read of record, its record never looked up, so a set whose read of record is pending can be
measured. A read's set is found from its tablets (records.read_set_code: a read of part of a frozen set is that
set's); the frozen set less its exclusions (format 10 on) and its refusals (the config's, each with a reason, and the tablets
ser.json scored none of for want of gold) must be exactly the tablets of its predictions, ser.json and scorecard,
whose ser.json must be current (ser.stale) and share the scorecard's predictions SHA-1; the counts (format 10's
names below) are published, the ids and SHA-1s go to the provenance file. No frozen set is made here.
A format 9 release has no exclusions: its roster is the frozen set less its refusals.

Release format 12 (I-712, 2026-12-22; the coordinator's ruling of 18:09). What changed from format 11:
  tablets.parquet  new advisories: review cues per surface read (rows.SurfaceAdvisory), one per surface and kind.
                   repeat: one sign makes up the whole native reading of an obverse or reverse; missing_text: the
                   detector kept at least 10 boxes (score >= .3) on an obverse or reverse that was read and the draft
                   holds no sign there. status flagged or clear with its evidence (tokens and top_share; boxes, signs,
                   min_boxes and score_threshold), or unchecked with why (no_detector_report, surface_not_covered):
                   unchecked is never a pass. On drafted tablets and on those withheld because the read produced no
                   line (rows.ADVISED_WITHHELD); None elsewhere. Computed from the saved draft and the read's
                   detector box folder (cuneiform.advisories); no reading is changed, removed or inferred blank. A
                   period config's detector_evidence "required" stops the build on a face read without its box file,
                   naming the object and surface; "optional" (the default) leaves that face unchecked.

Release format 11 (I-689, 2026-12-18; the coordinator's decisions of 22:18-22:19). What changed from format 10:
  tablets.parquet  new photo_display ('inline' or 'link'; None only with no photo), photo_display_basis (why),
                   photo_licence and photo_licence_url (the licence label the source's verified caption of that exact
                   image prints, with its canonical page; None when it prints none). Inline only where that label is in
                   the config's inline_licences and the caption's recorded SHA-256 is the photograph's; every other
                   photograph (eBL, unverified, unlabelled, other labels, no credit inventory) is 'link'.
  envelope_photo   the same four as display, display_basis, licence, licence_url; page_url as before.
  release.json     new overlay_credit: what the marks drawn over a photograph are (files.OVERLAY_CREDIT), apart from
                   the photograph's own credit.
                   new inline_licences: the labels the config listed (sorted), so the release names what it shows
                   inline. The row validators (credits.display_fault) refuse any inline row without a CDLI source,
                   known bytes, a known label with its canonical page and its basis, and any link without LINK_BASIS.
For cohort periods the recorded digest is the staged copy's (credit inventory v2, I-689), so the per-file basis
there is the exact image_url match against the staging record, not a hash taken when the caption was read.
Set inline_licences in CONFIG (a list of credits.LICENCE_URLS keys; default empty: every photograph a link). The
first setting (coordinator, 22:18): CC0-1.0, CC-PDM-1.0, CC-BY-4.0; NC and SA labels stay links pending a use audit.

Release format 10 (I-692, 2026-12-18; the coordinator's decisions of 10:17-10:18). What changed from format 9, all in
the Measure of PeriodInfo.measured (figures.py) and its MeasureProvenance; every other file and field is as in 9, and
NOTICE.md (and, since 2026-12-18, NOTICES.json) stays a hashed file in release.json's files, as format 9 allows
(I-687), with no field of its own:
  tablets          tablets -> scored; refusals {reason: n} -> unavailable (the total) and unavailable_reasons; new
                   exclusions (MeasureConfig.exclusions: tablets left out by rule before reading, a held-out
                   benchmark tablet or one the pinned screen flags) -> excluded (the total) and excluded_reasons; new
                   eligible = set_tablets - excluded, the comparison's denominator. scored + excluded + unavailable = set_tablets, each total
                   its reasons' sum; outside a frozen set set_tablets and eligible are None and the others 0 / {}.
                   LB: set_tablets 150, excluded 1 (held out), eligible 149, unavailable 2, scored 147: the figures
                   are on the 147, their coverage 147 / 149.
  numerals         new kind: "glyphs_at_reference_numerals" (glyph recovery at reference numeric positions) when the
                   gold parse names a numeral by its glyph (v7: measures.glyph_numerals), else "numeral_signs" (v5:
                   a numeral sign is its count and unit together). predicted is nullable: None, with precision, for
                   glyph recovery, each named in missing ("numerals.predicted", "numerals.precision") with the reason;
                   never a zero standing for an unknown. The scorecard's pred_num finds a numeral by its N(UNIT)
                   key, which a v7 glyph does not have: 9's v7 predicted counts were wrong (Ach 932 matched > 425
                   predicted) and are withheld, not recounted.
  sources          each scored figure's public source ends with its gold parse, revision and gold source.
  provenance       refused -> unavailable; new excluded, gold_parse, gold_revision, gold (the data root's, or a
                   validation-only gold folder named by its manifest SHA-256: valgold.py, written by scripts/release/
                   measure_regen.py gold, verified against the pinned set files), runs_root, screen, gold_files
                   (SHA-256 of each scored tablet's actual gold bytes, a version's corrected file where it corrects
                   one), gold_digest and receipt.
The checks behind it: a measure's tablet accounting is decided from ids before any gold file is opened (measures.
accounting, scripts/release/measure_regen.py's preflight): the exact positive roster, every tablet sharing an object
(cuneiform.idaliases) with a held-out benchmark tablet excluded, and the other exclusions exactly the pinned screen's
(MeasureConfig.screen, measures.SCREENS: F-0702's benchmark/guards/release_lm_exposure_v1.json). A read of part of a
forward version (the screened W reads of na-valv2 and the other versioned sets, which records.read_set_code gives to
the base set or to no one set) is measured as that version only for a screened validation figure, its exclusions and
refusals stating exactly the rest (measures.versioned_part). A validation figure is quoted
from a read regenerated into an isolated runs root (MeasureConfig.runs; never runs/active), whose receipt (receipt.py)
must match the gold bytes hashed now, tablet for tablet, its ser.json and scorecard bytes and the parser; the
reference-length check of format 9 (gold_agrees) is gone.
  matching.py  draft-to-edition retrieval, and its measurement on the release's own drafts that have an edition
  build.py     the builder: a config mapping each period to the run that supplies it -> one release folder

For audited photo credits, set the optional top-level photo_credits object in CONFIG. Its path names the
I-687 CSV relative to CONFIG and its sha256 pins the exact inventory. Only verified rows supply a caption.
A separate envelope_credits object follows the same rules for kind envelope, heading Photo (envelope)
and the exact _e.jpg URL. Envelope readings require their own source. Older reads without input hashes
retain their text with envelope_photo null. Never attribute that text to the tablet photograph.
Keep main and detail views separate. A recorded image digest must match. The caption records attribution
and any licence label printed by the source. It does not establish redistribution permission.

For a period read from a staged backlog cohort (I-544), set the period's optional cohort object: root (the absolute
cohort root, e.g. a cohorts folder on another drive), manifest_version, manifest (the version's absolute folder) and
manifest_sha256. The build verifies the cohort and stops on a missing photo; it never looks in data/img for that
period. A tablet whose read records no hash identifying its photo keeps its text, with positions_withheld set and no
face regions or sign positions. A live read of a cohort takes its edge candidates (thickness-rejected views on any
edge, including edges the period does not read) from the edge set prepared beside its crops
(cohort_root.crop_set): the set must exist and name the view filter the read recorded, and each verdict counts
only on a photo whose SHA-1 the set records and the read's own record proves (I-689 gap 3); a live read
with the view filter off stops. A period without it
finds its photos in data/img under the same rule (I-705): its read's hash, or its saved crop set's photo hash, must
name the photo; a resized copy (eBL) needs a transform record
linking it to the photo served (photo_identity.served_photo_carries_positions), else the photo is a reference only.

`python -m cuneiform.release build CONFIG --out DIR` builds one (the module's __main__). The builder reads runs and
the local source copies only: it never writes into a run and never fetches from the web. A release holds no image,
no crop and no display setting (colours, legends, labels: the site decides those)."""
