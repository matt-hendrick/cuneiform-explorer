# Deploy Cuneiform Explorer on R2

Use one dedicated bucket and a custom domain. Pages keep their paths across releases. An update transfers only changed files, adds new routes and removes retired pages from the previous manifest. Models, datasets and search assets have immutable URLs.

## Stage a build

Run commands from `website/` in a full checkout. Follow [website setup](../website/README.md#run-locally) and set `CUNEIFORM_RELEASE` and the public HTTPS `SITE_URL`. Keep inputs and stages outside the checkout. Use a new stage directory on the same volume.

```sh
npm run stage:r2 -- build-a ../../stage-a data-a models-a
node scripts/transfer-r2.mjs plan ../../stage-a
```

These commands build and check the site locally. Review `manifest.json` and serve only the listed files in `site/`. The build ID identifies this local stage. The last two arguments name the search assets and downloads. Reuse their IDs until those files change. IDs start with a lowercase letter or digit and allow lowercase letters, digits, hyphens and underscores up to 64 characters.

## Offer Reader downloads

Set `CUNEIFORM_READER_DIR` before building to include `reader.zip`, `cuneiform-release-1.0.zip`, `cuneiform-release-1.0-torch.zip` and the publisher’s `SHA256SUMS` (lowercase SHA-256, two spaces and filename). To include the benchmark, add `benchmark-v1-public.zip` and `results.html` with checksums. The report must match `../benchmark/results.html`. Use only reviewed HTML.

Corpus files and Reader packages share `/downloads/<release>.<download-id>/`. Use a new download ID when either changes. Use a new search asset ID when the corpus data changes. Once the search index uses the separate search checksum, edits confined to `NOTICE.md`, `NOTICES.json` and the build timestamp can keep the search asset ID and corpus version. For the browser Reader, follow the [bundle instructions](../browser-reader/README.md) and set `CUNEIFORM_BROWSER_DIR` to the built directory.

## Transfer and verify

Keep the bucket private until the first upload is verified. Install the optional transfer client and set `SITE_URL`, `R2_ACCOUNT_ID`, `R2_BUCKET`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` in your shell. Use credentials restricted to this bucket. The script does not load an environment file automatically.

```sh
npm install --prefix scripts --no-save --package-lock=false --ignore-scripts @aws-sdk/client-s3@3.1197.0
node scripts/transfer-r2.mjs upload ../../stage-a
node scripts/transfer-r2.mjs verify ../../stage-a
```

Keep the first deployment private through both passes. Upload checks the bucket inventory, compares existing objects and uses create-only writes for missing ones. A conflict stops the transfer. The upload count includes accepted writes. Run `verify` separately for a full readback of the headers and SHA-256 of each decoded file before connecting the domain.

The release manifest measures original bytes. The uploader sends HTML pages of at least 512 bytes as `text/html` with `Content-Encoding: gzip`. Older plain pages remain readable. Downloads and search indexes retain their original bytes, including `application/gzip` indexes without a content encoding. Use this uploader for subsequent updates and rollbacks. Check the live response headers and a decoded page after connecting the custom domain.

### Pause and resume

Press Ctrl+C once to let active requests finish. After the process exits, repeat the interrupted command with the same stage and destination. After an abrupt exit, the most recent requests may be repeated. Only one operator should run a transfer at a time.

Checkpoints under `~/.cuneiform-r2/` are saved every 15 seconds, scoped to the destination, operation and planned files, and cleared after success. The bucket token must allow listing. A resumed command lists remote objects and rechecks missing or changed entries. Verification also compares the last modification time. To force a fresh check, move the checkpoint directory aside while no transfer is running. Keep the stages unchanged through verification.

Progress reports every 30 seconds include completed files, original bytes, recent throughput, retries and an estimated time for the current pass. The estimate can change sharply across file sizes. Set `R2_CONCURRENCY` to a value from 1 to 96 to limit parallel requests. Defaults are 96 for initial upload and 64 for other operations. Files at least 2 MiB transfer individually within each batch.

## Route requests

Create one [URL Rewrite Rule](https://developers.cloudflare.com/rules/transform/url-rewrite/) for the custom domain. Replace the hostname below if needed.

**Match**

```text
(http.host eq "cuneiformexplorer.org" and ends_with(http.request.uri.path, "/"))
```

**Rewrite the path dynamically** and leave the query string unchanged.

```text
concat(http.request.uri.path, "index.html")
```

Connect the verified bucket to the domain. Test `/`, `/read/`, a tablet, a search URL with a query, `/sitemap-index.xml` and a download. Use trailing slashes in links. For example, `/read/` serves `read/index.html` while `/read` can return 404. Files such as `favicon.svg` keep their own paths. No routing changes are needed for updates.

## Update an existing site

Use the last verified stage as A and a new directory as B. Choose the smallest build that covers **all** your changes. Documentation outside the site needs no build.

| What changed | Run from `website/` |
| --- | --- |
| One existing top-level page, such as `reader`, `read` or `search` | `npm run patch:page -- reader ../../stage-a ../../stage-b` |
| Homepage and Guide | `npm run patch:guide -- ../../stage-a ../../stage-b` |
| Research section | `npm run patch:research -- ../../stage-a ../../stage-b` |
| Shared layout, styling or page routes | `npm run patch:pages -- ../../stage-a ../../stage-b` |
| Corpus, search data, downloads, browser Reader bundle or their generators | `npm run stage:r2 -- build-b ../../stage-b data-b models-b` |

Patches inherit the previous data and download URLs. Keep the original input directories configured. A single page can produce new CSS or JavaScript. Use `patch:pages` when other pages need those changes too. For a full build, change only the IDs of assets or downloads that changed.

Append `--compact` to `stage:r2` or `patch:pages` to store HTML as gzip for deployment. The uploader reuses it and verifies the decoded content. Omit the flag for a plain static preview. A patch contains only part of the site. Keep it with its full build and intervening patches.

Run the offline comparison first. Review additions and removals before applying. Use one operator at a time. Changes become public as they are written.

```sh
node scripts/transfer-r2.mjs diff ../../stage-b ../../stage-a
node scripts/transfer-r2.mjs apply ../../stage-b ../../stage-a
node scripts/transfer-r2.mjs check-diff ../../stage-b ../../stage-a
```

`apply` verifies writes before removing obsolete pages. `check-diff` independently reads the changes again. To resume, repeat the interrupted command. To roll back, reverse the stage arguments one update at a time. When restoring a partial stage over a full build, append `--base PATH` with the original full stage that supplies its unchanged files.

After verifying an update, run `node scripts/stale-assets.mjs OLD LIVE ROLLBACK [OTHER_RETAINED...]` with stage directories to list unused assets from OLD. This offline report excludes downloads and deletes nothing. Keep published scientific downloads. Retire older assets only after verification, allowing for cached pages and open tabs. Exclude everything referenced by the live and rollback manifests. Never clear a whole prefix.
