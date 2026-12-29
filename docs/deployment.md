# Deploying Cuneiform Explorer on R2

Run all commands from `website/` in a full checkout. The build reads `../benchmark/results.html` and the JSON files and experiment pages in `../notebook/`. Keep release inputs and stage directories outside the checkout. Serve only the objects in the stage manifest on a dedicated R2 custom domain.

## Offer reader downloads

Set `CUNEIFORM_READER_DIR` to a folder outside the checkout to enable software downloads. Leave it unset to omit the packages.

For Cuneiform Reader 1.0, include these four files.

- `reader.zip`
- `cuneiform-release-1.0.zip`
- `cuneiform-release-1.0-torch.zip`
- The publisher’s `SHA256SUMS` (one lowercase SHA-256, two spaces and the filename per ZIP)

To offer the benchmark and offline report, add `benchmark-v1-public.zip` and `results.html` with a checksum entry for each. Use reviewed HTML from a trusted source. The report must match `../benchmark/results.html` byte for byte. The build checks the model name for every period and verifies the downloads. Keep the folder unchanged during the build.

R2 stages serve these files under `/downloads/<release>.<download-id>/`. Corpus files stay under `/downloads/<release>/` and require a new release ID if their contents change.

The command accepts independent page, search asset and download IDs. The latter two default to the page ID. For example, `npm run stage:r2 -- pages-b ../../stage-b data-a models-a` reuses existing search files and downloads under their original names. Change the corresponding ID whenever those bytes change.

## Stage a build

Follow [website setup](../website/README.md#run-locally) to install dependencies and set `CUNEIFORM_RELEASE`. Set `SITE_URL` to the public HTTPS origin. For a full replacement, choose a fresh build ID. For routine edits, see [Update an existing site](#update-an-existing-site). Use 1–64 lowercase letters, digits, hyphens and underscores, starting with a letter or digit. The stage directory must be new and on the same volume as the checkout.

```sh
npm run stage:r2 -- demo-a ../../stage-a
```

This runs the build and link checks locally. It writes `site/` and a separate `manifest.json` without uploading anything. On Windows, an `EPERM` while renaming a directory can mean another process holds it. Close the preview or stage from a separate checkout.

For each manifest entry, upload the bytes of `site/<file>` to `key` with the specified Content-Type and Cache-Control. Compare keys, SHA-256 and both headers against retained manifests. Skip exact matches and stop on any conflict. Keep existing builds and downloads intact so older tabs and rollbacks still work.

Upload versioned sign indexes (`*.bin.gz`) as `application/gzip` **without a Content-Encoding header**. Preserve the staged bytes. The browser decompresses each file before checking the index. A normal local build still uses raw `.bin` files.

## Transfer and verify

Use trusted, unchanged staging directories. The offline plan compares manifests. For a first deployment use only `../../stage-a` in all three commands. For an upgrade, list the new stage first, followed by the latest verified stage for each retained page ID. Include each ID only once.

```sh
node scripts/transfer-r2.mjs plan ../../stage-a
node --test scripts/transfer-r2.test.mjs
```

Install the optional client for remote operations. Supply `SITE_URL`, `R2_ACCOUNT_ID`, `R2_BUCKET`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` in the shell environment. The transfer script does not load `.env`. Scope credentials to the target bucket. See [Cloudflare's S3 API compatibility notes](https://developers.cloudflare.com/r2/api/s3/api/).

```sh
npm install --prefix scripts --no-save --package-lock=false --ignore-scripts @aws-sdk/client-s3@3.1197.0
```

**Uploading to a public bucket exposes the files immediately**, even before switching the page routes. After approval, use the same stage arguments for both commands.

```sh
node scripts/transfer-r2.mjs upload ../../stage-a
node scripts/transfer-r2.mjs verify ../../stage-a
```

Upload reads each key, creates missing objects with `If-None-Match: *` and reads them back. Rerun after interruption. A byte or header mismatch stops the transfer. Investigate the conflict and stage changed content under fresh keys. Verify reads every listed object without writing. Budget one GET per object per pass plus a PUT and readback for each new object. Neither command changes routing or deletes objects.

## Update an existing site

Edits confined to the repository README or `docs/` need no website deployment. For site changes, start in `website/` with the last verified stage and a new output directory. Read the page, asset and download IDs from its manifest. Older manifests use the page ID for all three.

```powershell
$previous = '../../stage-a'
$next = '../../stage-b'
$manifest = Join-Path $previous 'manifest.json'
$stage = node -e "const {objects, ...ids} = JSON.parse(require('fs').readFileSync(process.argv[1])); console.log(JSON.stringify(ids))" $manifest | ConvertFrom-Json
$assets = if ($stage.assets) { $stage.assets } else { $stage.id }
$downloads = if ($stage.downloads) { $stage.downloads } else { $stage.id }
```

Choose one of these local builds.

- **Existing Research pages** — `npm run patch:research -- $previous $next` reuses the release footer and skips loading the corpus.
- **Homepage and Guide** — `npm run patch:guide -- $previous $next` uses the same `CUNEIFORM_RELEASE` and `CUNEIFORM_READER_DIR` as the previous stage. It reads the corpus but builds only those five pages. Keep shared layouts, styles and data unchanged. For either patch, start from the last verified stage, retain the full baseline and use the resulting stage as the next baseline.
- **Other existing pages, starting from a full stage** — `npm run stage:r2 -- $stage.id $next $assets $downloads`. Use the same release inputs. This rebuilds the full site locally under the current page ID.
- **Other pages after a partial build** (when `$stage.patch` is set), **added or removed routes, or a single coordinated switch** — choose a fresh page ID, for example `npm run stage:r2 -- pages-b $next $assets $downloads`. A partial build lacks the other pages needed for in-place rollback. Follow [Transfer and verify](#transfer-and-verify) with `$next $previous`, then [switch routing](#route-requests) to the fresh ID. Skip the in-place commands below.

Keep asset and download IDs only while their files are unchanged. If immutable keys conflict, use a fresh full deployment with new IDs for the changed files.

For an **in-place update**, run `node scripts/transfer-r2.mjs diff $next $previous` offline to see the transfer size. This compares inventories. The apply step checks the changed files on disk before writing. Set the same credentials and `SITE_URL` as for a full transfer. The following commands update and verify the live site without a routing switch.

```powershell
node scripts/transfer-r2.mjs apply $next $previous
node scripts/transfer-r2.mjs check-diff $next $previous
```

Apply checks the changed objects, uploads new assets first and replaces pages only if their previous contents still match. Pages change individually. Retry an interrupted transfer with the same arguments. Reverse the arguments in both commands to roll back. Keep the latest verified stage for the next update. Unchanged objects are assumed to match the baseline.

## Route requests

Scope the rules to the Explorer hostname and preserve the query string. Redirect slashless page paths to the same HTTPS URL with a trailing slash (308). Exclude file paths, including extensionless checksum lists such as `/downloads/v1-rc1/SHA256SUMS`. Match page routes explicitly so dots in tablet identifiers remain valid. Apply these [URL rewrites](https://developers.cloudflare.com/rules/transform/url-rewrite/) for build `demo-a`.

| Incoming path | Destination |
| --- | --- |
| Ends in `/`, including root | `concat("/pages/demo-a", http.request.uri.path, "index.html")` |
| `/favicon.svg`, `/404.html`, `/THIRD-PARTY-NOTICES.txt` or `/sitemap*.xml` | `concat("/pages/demo-a", http.request.uri.path)` |
| Other files | Pass through unchanged |

Return 404 for missing keys. Never substitute HTML for data. Keep legacy unversioned search, signgram and ATF URLs pinned to their original objects or let them fail. Redirecting them to newer bytes mixes releases.

Bypass caching under the rewritten `/pages/` prefix. For `/assets/`, `/_astro/`, `/data/tablets/`, `/data/concordance/` and `/downloads/`, respect the origin cache headers and bypass caching when they are absent.

## Check the switch and rollback

To rehearse locally, use the synthetic release with `SITE_URL=https://example.invalid` and Chromium installed.

```sh
npm run stage:r2 -- a ../../stage-a-test
npm run stage:r2 -- b ../../stage-b-test
node scripts/check-r2.mjs ../../stage-a-test ../../stage-b-test
```

The test checks an open tab across an upgrade, a reload and an ATF link after rollback. Before switching live traffic, verify all uploaded objects. Change both rewrite expressions together. To roll back, restore both previous expressions.

On the live domain, verify the root, slash redirects, passage links with queries and fragments, sitemap origin, 404 status, cache headers, compression, fonts, worker scripts and downloads. Recheck any previously missing URLs for cached errors.
