# Cuneiform Explorer

A static website over a Cuneiform Explorer release folder (`release.json`, the tables, `signgrams/`, `schema.json`):
sign-by-sign readings of photographed tablets with the chance that each sign is right, the release's measured
error rates, and a search over the readings and the edited texts by sign sequence, word, number and catalogue.

## Build and run

Node 22 or later. The data is not in this repository: you need a release, a zip such as
`explorer-release-v0.1.zip` from the site's owner. Unzip it anywhere; it holds a folder (`v0.1/`) with a
`release.json`.

```sh
npm ci
cp .env.example .env        # then set the two values (below)
npm run dev                 # http://localhost:4321
npm run build               # dist/, validated against the release; links checked
npm run preview             # serves dist/
```

`.env`, for example on your own computer:

```sh
CUNEIFORM_RELEASE=/home/you/releases/v0.1     # Windows: C:\Users\you\releases\v0.1
SITE_URL=http://localhost:4321
```

- `CUNEIFORM_RELEASE`: absolute path of the unzipped release folder. Required: the build stops if it is unset or the
  folder has no `release.json`.
- `SITE_URL`: the site's origin, for canonical URLs, citation metadata and the sitemap. Required.

Each footer gives the release ID and exact build time. Open **Release** for each period's reading model
and the SHA-256 of the loaded `release.json`. To identify a static build, compare that digest with the
manifest in the intended folder. Set `SITE_URL` to the public origin before building for publication.

Development serves one snapshot, including downloads. Each request checks the configured folder and
manifest bytes, including the listed file hashes. Changing either or losing the manifest stops requests
with HTTP 503. Restart `npm run dev` and refresh the page after replacing a release. The server checks
the actual data files when it loads them, not on every request.

The build copies everything it needs from the release into `dist/`, so the folder is needed only to build. Tablet
photos load from CDLI and eBL, so tablet pages need an internet connection.

Checks (`npm run check` runs them in order):

| Command | What it checks |
| --- | --- |
| `npm run lint` | ESLint, type-aware, no warnings allowed |
| `npm run typecheck` | `astro check`: strictest TypeScript over `.ts` and `.astro` |
| `npm test` | vitest: release validation, shard parsing, query parsing, search, the photo check (a synthetic release written by `tests/fixture.ts`) |
| `npm run build` | reads and validates the release; fails on any broken internal link or fragment |
| `npm run check:budget` | page weight (gzip, HTML + CSS + JS + fonts) of the heaviest tablet page, search, home and release pages, and the search data the first query fetches |
| `npm run test:e2e` | Playwright with axe (WCAG 2.2 A/AA) on the main pages of the built site, plus the tablet view, the photo check and search |

The release data is not in the repository. Tests use the synthetic fixture.

## Reading coverage

The site accepts release formats 3 through 11. Format 11 records display rights for the tablet and its envelope
separately. A photo can load here only if its display decision is `inline` and its licence is listed in
`release.json` under `inline_licences`. A contradictory decision stops the build. Earlier releases and photos marked
`link` offer source links. Where the release has no source page the link opens the file at its source.
The release page and tablet readings remain available in either case. Format 9 gives each measured figure its status (final test, validation or historical), whether its tablets are a fixed set and which were not scored, the reader and decoder, whole lines, numeral signs and catalogue languages, each with its source or the reason it is missing; sign-only periods may carry measures, never a character error rate. Format 6 adds `positions_withheld` to `tablets.parquet`. When this field gives a reason, the reading remains available and the photo is for reference only. No face boxes, position frames or sign coordinates may accompany that reading. Formats 5 and 6 can combine periods with calibrated readings and periods with sign readings only. A sign-only period states why word readings, editions from the model and probability estimates are unavailable. Existing scholarly editions remain separate. The sign search includes uncalibrated readings at the default setting. Raising the minimum probability excludes them.

The line table uses null for unavailable sign probabilities, doubt marks and mean probability. All sign-only lines are included for comparison. There is no threshold for these periods. Raw line confidence is a decoder score and cannot be interpreted as the probability of a correct reading.

## Architecture

```
src/lib/release/   read.ts        reads a release folder; every check that can stop the build
                   validate.ts    JSON Schema (Ajv, 2020-12) and the schema comparison
                   invariants.ts  cross-table checks: counts, coverage, spans, edition links
                   shards.ts      the signgrams shard format (parse, encode, shard of a gram)
                   model.ts       the site model: tablets, lines as word groups, groups, similar texts
                   similar.ts     the similar-edited-texts ranking
src/lib/search/    query.ts       parsing sign, word and number queries
                   engine.ts      the search, shared by the browser and the tests
                   build.ts       the search files written at build time
src/client/        browser code: tablet view, photo and overlay, search page
src/pages/         pages and the static data endpoints (JSON, shards, downloads)
contracts/         the release schema the site's types were written for
```

### Reading the release

The build reads the folder once (`readRelease`) and stops with a message naming the file and field on any of:

- an unknown `format` in `release.json`, `schema.json` or the signgrams;
- a `schema.json` that differs from its pinned contract for formats 3 through 10 in `contracts/` (titles, descriptions and the withheld reasons' sentences aside);
- a `release.json` or a table row that fails the schema, a row count or SHA-256 that differs from `release.json`, a
  listed file that is missing;
- a shard whose head, sizes or postings disagree with `release.json`;
- a format 9 measure whose status, set count and refusals disagree; a format 10 measure whose scored, excluded and
  unavailable tablets do not make up its set (or whose eligible count is not the set less the excluded), or whose
  numerals counted as glyphs at reference numeral positions carry a predicted count or precision; or a figure with
  neither a value and source nor a reason it is missing;
- tables that disagree with each other: coverage counts per period, line and sign counts, word and fact spans
  outside their line, edited-text ids, a drafted tablet with words but no draft edition (or the reverse), an
  edition whose count of signs marked ? differs from its lines'.

Nothing is filled in: a missing value stays missing on the page, and the row that would show it is left out.

Parquet is read with [hyparquet](https://github.com/hyparam/hyparquet) and hyparquet-compressors (the tables are
ZSTD-compressed); it is pure JavaScript with no native or WebAssembly step.

### Pages

- `/`: the release in one table, proveniences and collections.
- `/release/`: per period, coverage with its denominators, the measured sign error rate with its 95% CI and the
  wrong-tablet control, precision at the line threshold and per fact kind, the model, word model, calibration and its
  bins, the rule that marks a sign ? in the draft editions; edited-text scope, source snapshots, withheld tablets,
  files with SHA-256.
- `/periods/<period>/`, `/proveniences/<slug>/`, `/collections/<slug>/`, `/browse/`: tablet lists, 200 tablets a
  page (`<list>/2/`, `<list>/3/`, ...).
- `/withheld/<reason>/`: the tablets withheld for one reason, each linked to its photo at the source; the release
  page counts them by reason.
- `/tablets/<id>/`: the reading in the HTML (signs and words, signs, or words); the edition first when the tablet
  has one; the confidence legend; the draft edition to download; the photo; Ur III year, month and commodity facts (when the release has them);
  similar edited texts; Highwire `citation_*` and Dublin Core meta tags, COinS and JSON-LD.
- `/tablets/<id>.atf`: the tablet's draft edition as the release writes it (`editions.parquet`): C-ATF, readings
  from the word layer, ? after each sign the release marks, a header of `#` comment lines. A tablet whose words are
  withheld has none.
- `/search/`: the search page. **Compare two occurrences** offers each matched line of a photo reading as A, then
  as B. The URL holds the choice (`compare=choose`, then A's occurrence key with its release and source digest), so
  later result pages, Back, reload and shared links keep it. B opens `/compare/` with both exact passages.
- `/guide/`: reading and checking a reading; `/guide/methods/`, `/guide/limitations/`, `/guide/citing/`; `/release/notes/`. Prose is fixed; the period summary, test figures, coverage table,
  sign-only and word-search period lists, release notes and example citations come from `release.json`
  (`src/lib/guide.ts`); validation evidence about a period appears only when the release has that period.
- `/passage/` resolves release-specific links to single lines and inclusive line ranges.
- `/edit/?tablet=P100001` edits numbered readings in a private copy of a released C-ATF file.
- `/collection/` builds a private research collection and previews portable JSON files.
- `/compare/?a=P100001&b=P100002` opens two tablet readings by ID.
- `/concordance/?sign=MU` compares one sign across tablets read here.

### Tablet view

On wide screens the photo stands in its own column beside the header, the text and the rest of the page, kept in
view and never taller than the window; on narrow screens it comes after the header.

Readings are shown in the conventional Unicode transliteration, converted at display time from the release's ASCII
C-ATF (`src/lib/translit.ts`): `sz` → š, `s,` → ṣ, `t,` → ṭ, `h` → ḫ, `j` → ĝ, value indices as subscripts
(kiszib3 → kišib₃), determinatives as superscripts (copied text keeps them in braces: {d}šu-{d}suen). Sign names stay
in capitals with plain-digit indices (UŠ, |SAL.TUG2|). ASCII ATF is a typing format (ORACC's
[ATF primer](https://oracc.museum.upenn.edu/doc/help/editinginatf/primer/index.html) recommends Unicode for new
files), so there is no ASCII display switch; every query box accepts both forms (š or sz, ₂ or 2, ᵈ or {d}).

Each word is a focusable group (one tab stop; arrow keys, Home and End move between words). Focusing or hovering a
word outlines its signs and lights their positions on the photo, and the line's trace; hovering a dot lights its
word. Sign colours: four classes of calibrated chance right (95% or more, 90–95%, 80–90%, under 80%); a word is
underlined in the colour of its least likely sign. A sign the release marks doubtful (`sign_doubt`, the rule in
`release.json`'s `doubt`) carries a ? after its name, as in the draft edition.

### Photo

For photos marked `inline`, the browser loads `photo_url` on request, or automatically when the file is
under 2.5 MB and scrolls into view. Before loading, the panel shows the source and `photo_bytes`. On arrival
`src/lib/photo-check.ts` compares it with the photo the model read: the SHA-256 when the source allows CORS reads,
otherwise the size (the read size, scaled to `photo_max_side` when that is set, within one pixel). A mismatch shows
"Photo changed at the source" and draws nothing. Otherwise an SVG overlay scaled from the read size to the received
size draws face boxes and, for calibrated lines, estimated sign positions and traces. Each layer has a checkbox. Its setting persists in
`localStorage` for the next tablet.

Choose an underlined line number or a word to frame the line with neighbouring clay. Arrow keys move between
words or linked lines. Enter or Space selects the focused item. Shift with Left or Right cycles through signs within a linked word. Choose a sign or dot for one sign, or a trace
for the full line. The up and down buttons move through linked lines in text order across surfaces. Go to line focuses the selected reading and centers it in the text. The line strip and full view use the same source image
and overlay, in photo orientation. Use + and − to zoom, then drag, swipe or use the arrow keys on the photo
to pan. Full photo resets the view. Only lines with calibrated positions on a photo that passes the source
check have these links. Dots are estimates, and a size check alone cannot establish photo identity.

### Similar edited texts

At build time each tablet's included lines are cut into sign triples; edited texts are ranked by the sum over
shared triples of log(N / df), N the number of edited texts and df the number holding the triple. The top five are
listed with the number of shared triples and the score. It is a ranking of candidates.

### Revising ATF

Choose **Edit a private copy** alongside the ATF download. The page checks the original file's
SHA-256 and tablet ID and verifies the number of editable readings. Only the text after each
numbered line label is editable. The editor preserves headers, surface and column boundaries,
unread rows, line endings and unchanged readings. It makes basic structural checks on changed
ASCII C-ATF, including paired delimiters. It cannot validate every syntax construct or sign value.
Keep uncertainty (`?`), damage (`#`) and proposed restorations (`[...]`) explicit.

Unchanged downloads reproduce the release bytes. Changed downloads add comments identifying
the personal copy, release, original URL, SHA-256, photo source and original readings.
**Download change record** produces a separate `cuneiform-explorer-atf-changes-1` JSON file
with these sources and each original file row (one-based), section, line label and before/after text.
The editor sends no revisions to the server and stores none in the browser. Download your work
before leaving the tab.

### Private research collections

**My collection** opens a temporary workspace in the current tab. From a tablet page its ID is
prefilled. Add an entire tablet, choose a range or paste a passage link. **Save to my collection**
from a passage previews the exact selection. Restore a browser copy or import a file if desired,
then confirm with **Add passage**. If another tab holds unsaved work, paste the passage link in
that tab instead. Follow saved references in
new tabs to keep the workspace open. Notes are separate from published text. The page loads one
digest-checked reference index so that importing and checking a file sends no individual lookups.
Browser recovery starts off. **Start autosave** stores bookmarks and citations in this browser profile.
Check **Include private notes in autosave** to save notes too. Uncheck it while saving to remove notes
from the browser copy. **Stop autosave** leaves the last saved copy in place. **Clear browser copy**
removes it without changing the entries open in this tab.

On a later visit choose **Restore saved copy** to merge saved entries into the current tab. Exact
duplicates are skipped when merging and differing notes are kept separately. Restore does not start
autosave. Each tab needs explicit consent to store notes. Browser data is plain text. One tab at a
time can save, using Web Locks and a check for intervening edits. Other tabs can read and download.
If local storage is denied, full, cleared or the browser cannot safely lock the copy, use file backups.

**Download collection** writes UTF-8 JSON in the `cuneiform-explorer-collection-2` format. The
`entries` array records each tablet, inclusive release line IDs (`from` and `to`, both null for a
whole tablet), optional sign range key (`hit`), release ID, source digest, citation and plain-text note.
Version 1 files import with no sign range. Anyone with the file can
read its contents. Check the download before closing the tab.

Choose **Preview a file** to review changes. Import skips exact duplicates and keeps different
citations or notes on the same reference separately. Cancel leaves the workspace untouched.
Unknown versions and malformed entries reject the whole file. Unavailable references keep their
saved citation and note. Only links reconstructed from the current catalogue can be opened.

### Citing a passage

Choose **Cite a passage** above the tablet text. The selected line or a `#line-…` fragment supplies
the initial line, otherwise the first line opens. Choose **From** and **Through** in reading order.
Copy the citation with its tablet ID, surface, column where applicable, line labels, sign range where selected, period, model, photo source,
release and URL, or copy the URL alone. Both use the configured public origin.

`passagePath(identity, tablet, from, to, hit?)` in `src/lib/passage-link.ts` uses inclusive release
line numbers. The build derives `passageIdentity(info)` from the release ID and SHA-256 of the
concatenated tablet, line and word table digests in that order. A changed release, changed data
or invalid range yields an explicit notice and a link to the tablet if still available.
Ordinary tablet fragments continue to navigate within the current reading.

### Comparing passages

Choose **Compare tablets** on a tablet or passage page. A linked passage sets the starting line
and keeps its cited lines shaded and selected signs outlined independently of later changes to
alignment. Enter the other tablet's ID and select
a starting line in each pane. The URL records both starts using the release's line numbers.
Each pane scrolls independently until **Scroll together** is checked. Linked scrolling moves by
line count from the chosen starts and reports when a passage runs out. It makes no inference about
textual parallels. Choose a new start on either side to account for a gap.

Each pane can load an approved photo separately on request. A checked image follows the top line as a strip
in photo orientation, with the full photo shown where that line lacks calibrated positions.
The readings and links to each line remain available if a source photo fails to load.

### Sign concordance

Choose **Compare one sign in photos** in Search. The concordance groups occurrences by the released sign name
and tablet. Repeated signs keep their line positions. Word readings provide context and never determine identity.
The view includes all released lines on read tablets, labelling those below threshold. Each occurrence links to
its exact sign on the tablet. Edited texts carry no corresponding photo positions in the release.

The page fetches a directory of sign names, the selected sign's list of tablets and up to twelve tablet records
at a time. Files in `data/concordance/` are addressed and checked by SHA-256. A tablet record includes only
calibrated coordinates. Loading its source photo requires a click and uses the tablet page's photo checks.
The browser centres a window of clay on each estimated position at a scale derived from nearby signs.
Coincident, isolated, out-of-frame or uncalibrated positions retain the labelled line alone.

### Search

The search runs in the browser over static files; nothing runs on a server.

- `data/signgrams/<n>/<hh>.bin`: the release's shards, served as they are: for each sign pair (n = 2) and triple
  (n = 3), postings `(text, line, position)`. A gram's shard is the first byte of the SHA-1 of its sign names.
- `data/search/catalog.json`: what every query filters on, one row per text, columnar: kind, edited, catalogue
  facets dictionary-encoded, tids as runs (about 50 kB gzip for 87,000 texts).
- `data/search/names/<k>.json`: each text's number, designation, museum number, link and photo attribution where available, in chunks of 64 tids,
  fetched for the page of results shown.
- `data/search/ids/<k>.json`: 1,024 shards of the texts' numbers, normalised. A text is in the shard of each of its
  numbers' three-character runs (FNV-1a); a number query fetches the smallest shard of its own runs (the catalog
  counts each shard's texts) and checks each text in it. A number query needs three characters.
- `data/search/drafts/<k>.json`: the read tablets' lines with column, inclusion flag and per-sign chance, in chunks of 64 tablets.
- `data/search/edited-lines/<k>.json`: edited line references, visible sign counts and the positions of adjacent
  sign pairs, in chunks of 128 tids. Each integer after the count records 30 pair starts as bits, lowest slot first.
- `data/search/words/<x>.json`: 16 shards of word readings with their spans.
- `data/search/facts.json`, `signs.json`: fact values and the sign names the query box accepts.

Sign queries: sign names in a row (`MU UŠ SA` or `MU USZ SA`; case does not matter), `*` for one visible sign,
commas between sequences that must share a line or a text. Each sequence needs two named signs in a row, because
the index holds pairs and triples; a lone sign between wildcards is checked on the read tablets only, and the page
says so. Candidates come from the shards. For a pair with surrounding wildcards or a confidence floor,
search checks a companion file under `data/search/checks`. The build derives one entry per posting
from the checked release. For a reading it records line length and the lower of the two named signs'
probabilities, preserving missing values. For an edition it records the visible run on both sides.
The file must match the page's release manifest and the exact pair shard by SHA-256.
For longer sequences with a wildcard or a floor, search checks the candidate lines directly.
Only named signs have to meet the floor. Editions have no confidence filter.
For an edited wildcard match, every adjacent pair across the entire span must occur in the pair index.
This covers leading, trailing and interior wildcards without crossing gaps. An edition's index slots
include gaps, so the visible sign count cannot supply the last slot. Word queries match consecutive word
readings on one line of a read tablet; number queries match P-numbers, museum numbers and eBL numbers. Results mix
both kinds, read tablets first. Each result shows its period when known. An edited text links to its CDLI or eBL page.

A shared search with an unavailable or repeated setting pauses before searching or offering a download.
Check the listed settings, adjust the form and choose **Use current form instead** to run a new search.
**Clear** resets the entire form. A valid search with no results shows **No match**.

Sign and word searches include lines below the line threshold. Results label these matches **Below line threshold**.
Open **Photo strips** (or **All N matches and photo strips** for more than three hits) to inspect every matching line.
The disclosure fetches the tablet's concordance record through a digest-checked lookup. It shows the source
and size before **Load photo** contacts the source. After the same photo checks as on the tablet page,
the browser shows one strip per matching line, in photo orientation. Each strip links to the passage.
Matches without distinct calibrated positions retain the line and link alone. The first three hits stay
in the main list and opening strips leaves the search order unchanged.

### Exporting search results

Open **Download results** to save all pages as UTF-8 CSV or TSV. The displayed count includes every hit
in result order, including repeated occurrences and hits beyond the three displayed. Catalogue and number
searches have one row per text. The export uses the submitted search and filters, omitting pagination.
There is no row cap. The browser fetches search files in batches on demand and prepares the file in memory.
A missing source or invalid line prevents download.

`tid` and `line_id` identify a release text and its line. `position_start` and `position_end` count from one,
inclusive. `position_unit` distinguishes signs in photo readings from index slots including gaps
in editions. Edition offsets can exceed the known sign count. Photo readings include sign context, a release-specific passage URL and `line_included` (0 below the line threshold, 1 otherwise).
Word searches also include matched index readings in Unicode. Indexed editions supply source links, line
references and offsets. Their sign and word text is unavailable. Text fields beginning with a spreadsheet
formula prefix receive a leading apostrophe, including after whitespace. Both formats use double quotes
for embedded separators, quotes and line breaks.

A future `signkeys` table (readings to sign names) drops in through `SignKeys` in `src/lib/search/query.ts`, whose
constructor already takes extra keys; the query parser resolves through it.

## Decisions

- **Astro, static output.** Every page is HTML at build time, so the reading is in the page for search engines,
  citation managers and readers without JavaScript; the browser code is small islands. Astro 7 builds with Vite 8
  ([Astro 7](https://astro.build/blog/astro-7)) and deploys as static files, e.g. to GitHub Pages
  ([guide](https://docs.astro.build/en/guides/deploy/github/), [action](https://github.com/withastro/action)).
- **No DuckDB-WASM.** DuckDB-Wasm can query Parquet in the browser
  ([DuckDB-Wasm](https://duckdb.org/2021/10/29/duckdb-wasm.html)), and parquet-wasm can read it
  ([parquet-wasm](https://unpkg.com/parquet-wasm/README.md)), but both ship megabytes of WebAssembly before the first
  result. The release's shards already are an index; a query here fetches a few shards and data chunks, and the
  whole search page with its code weighs about 60 kB gzip.
- **The contract is pinned.** Each supported format has its own schema. Formats 4 through 6 identify calibrated positions with `position_frame: photo`. Raw emissions and format 3 coordinates lack confirmed calibration and stay out of the overlay.
- **Link check in the build** rather than a separate crawler such as
  [lychee](https://github.com/lycheeverse/lychee-action): internal links are known at build time, and a broken one
  fails the build ([OpenTelemetry's approach](https://opentelemetry.io/blog/2025/link-checking/)).
- **Notices from the build.** `scripts/notices.mjs` records the packages behind every file the build emits and
  writes `THIRD-PARTY-NOTICES.txt` for those that ship (their lockfile versions, licence files and files), so the
  list follows the build rather than a hand-kept one; a shipped package without a licence file stops the build. A
  release's own `NOTICE.md`, when `release.json` lists it, is offered for download and linked as "Sources, credits
  and terms" from the footer and the release page. When listed, the machine-readable `NOTICES.json` appears
  in the same download table with its size and SHA-256.
- **Design.** Plain ruled tables, one sans-serif (Public Sans) and one monospace (IBM Plex Mono) for sign names,
  white ground, one link colour. Colour is kept for data: the four confidence classes, blue for likely right through
  grey and amber to red. No cards, badges, gradients, icons or animation. Copy is checked against two lists of
  machine-written tells: interface ([LLM UI smells](https://gist.github.com/birep/bb865b2799d3f86d55fde62d7911afbb))
  and prose ([Clark, Martin and Mahowald 2026](https://arxiv.org/html/2610.29162v1)).
- **Accessibility.** WCAG 2.2 AA by axe on every main page; the text view and the photo layers work by keyboard.

## Page weight

From `npm run check:budget` on a release of 4,326 read tablets and 82,556 edited texts (gzip, first visit):

| Page | Weight | Budget |
| --- | --- | --- |
| tablet (heaviest) | 76 kB | 80 kB |
| search | 75 kB | 80 kB |
| home | 54 kB | 80 kB |
| release | 51 kB | 80 kB |
| search data, first query | 55 kB | 200 kB |
| number query, largest shard | 161 kB | 200 kB |

Tablet positions (`data/tablets/<id>.<sha256>.json`) load with the photo. Their digest covers the release,
tablet, source line table hash and calibrated overlay. The browser checks the bytes and matches the line
identifiers and sign counts to the page before drawing the overlay. This requires HTTPS or localhost.

## Static releases on R2

With the same release and site settings, run `npm run stage:r2 -- demo-a ../stage-a`.
Choose a fresh build ID (lowercase letters, digits, hyphens and underscores, starting with
a letter or digit) for each build, even when only the code changes. Use a new directory on
the same volume outside this checkout. The command runs Astro and the link checker locally.
It writes a preview tree under `site/` and a separate `manifest.json`. It has no upload step.
If staging stops on Windows with `EPERM` while renaming `.astro/r2-*/data/search`, another process holds
that folder in this checkout. Stage from a separate checkout (`git worktree add`) instead. Delete the leftover
`.astro/r2-*` folder once nothing holds it.
Use the intended HTTPS origin as SITE_URL when preparing public canonical links and sitemaps.

For an upgrade test, use the test fixture with SITE_URL=https://example.invalid and run

```sh
npm run stage:r2 -- a ../stage-a-test
npm run stage:r2 -- b ../stage-b-test
node scripts/check-r2.mjs ../stage-a-test ../stage-b-test
```

The test intercepts browser traffic locally. A tab loads sign postings on A and issues a
second query by word after B goes live. A reload and the editor use B. After rollback a
tablet page links to A's original ATF. New page navigations always open the active site.
For a historical citation keep the release and source identifiers with the clean URL.
A clean URL on its own can change as readings improve.

### Object layout and cutover

Use a dedicated public [R2 custom domain](https://developers.cloudflare.com/r2/buckets/public-buckets/)
with the development URL disabled. Everything in that bucket is public. Keep manifests,
model files, credentials and unpublished material elsewhere. Use the manifest's `file`
relative to `site/` as source and `key` as destination. Store raw bytes with the specified
Content-Type and Cache-Control. Compare keys, SHA-256 and both headers with retained
manifests. Skip exact matches, upload missing keys and stop on conflicting existing keys.
A new build needs new page and pinned data keys even for byte-identical files. Shared
Astro chunks, hashed data and versioned downloads can be reused. Never replace a release
download in place. Verify the complete new tree before switching any routes.

Scope all rules to the Explorer hostname. For the active ID `demo-a`, configure
[URL rewrites](https://developers.cloudflare.com/rules/transform/url-rewrite/) with these
disjoint path conditions. Leave the query unchanged.

| Incoming path | New path expression |
| --- | --- |
| Ends in / (including root) | `concat("/pages/demo-a", http.request.uri.path, "index.html")` |
| /favicon.svg, /404.html, /THIRD-PARTY-NOTICES.txt or a /sitemap*.xml file | `concat("/pages/demo-a", http.request.uri.path)` |
| All other files | Pass through unchanged |

Use a [Single Redirect](https://developers.cloudflare.com/rules/url-forwarding/) for
slashless page paths (no dot, no trailing slash, exclude asset prefixes). Return 308 to the
same HTTPS host with a slash appended and preserve query strings. Keep the public links
and sitemap on slash URLs. Unknown keys should return 404. The free plan leaves the
provider error body in place ([custom errors](https://developers.cloudflare.com/rules/custom-errors/)
require a paid plan). Do not redirect missing data to HTML. Leave legacy unversioned
/data/search/, /data/signgrams/ and /tablets/*.atf requests on their original frozen
objects if migrating an existing site, or allow missing keys to fail. Never rewrite these
to the newest build. Previously open clients would combine different releases.

Use [Cache Rules](https://developers.cloudflare.com/cache/how-to/cache-rules/settings/)
to bypass caching under the rewritten /pages/ prefix and make /assets/, /_astro/,
/data/tablets/, /data/concordance/ and /downloads/ eligible, respecting origin headers
at edge and browser and bypassing cache when headers are absent. Check for
[negative caching](https://developers.cloudflare.com/r2/reference/consistency/) before cutover.
Keep every staged build: never delete or overwrite its objects, so earlier tabs and rollbacks can
still fetch their dependencies. Staging stays private and each build ID is immutable. The release
step is one change that sets both page rewrite expressions to the new ID; never change one without
the other. Roll back by restoring both previous expressions in one change. Rule
propagation can overlap. Verify root, slash redirects, deep links with query and fragment,
sitemap origin, native 404 status, cache headers, ATF downloads, fonts, worker scripts
and negotiated compression on the actual domain. The local test cannot validate CDN behavior.
