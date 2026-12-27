# Deploying Cuneiform Explorer on R2

Serve the [Explorer](../README.md) as static files on a dedicated R2 custom domain. Keep credentials, staging manifests, raw checkpoints and unpublished data outside the public bucket.

Only approved reader and benchmark archives in the stage manifest belong in downloads.

## Offer reader downloads

To add **Read your own photograph** on the Release page, set `CUNEIFORM_READER_DIR` to a folder outside the checkout. Leave it unset for a data-only site.

For Cuneiform Reader-1.0, include these four files.

- `reader.zip`
- `cuneiform-release-1.0.zip`
- `cuneiform-release-1.0-torch.zip`
- The publisher’s `SHA256SUMS` (one lowercase SHA-256, two spaces and the filename per ZIP)

To offer the ten-period benchmark beside the scores, add `benchmark-v1-public.zip` and its entry in `SHA256SUMS`. For **View benchmark results**, also include the matching self-contained `results.html` beside the ZIP and its entry in the same checksum file. Use only a trusted publisher's reviewed HTML and checksums. The viewer runs on the site origin at `/downloads/<release>/results.html`.

The build checks the model name for every period and verifies the archives before serving them under `/downloads/<release>/`. Keep the folder unchanged during the build. Use a new release ID whenever a download changes.

## Stage a build

Configure the release folder and public HTTPS origin as in the README. Pick a fresh build ID for every deployment, including code-only changes. Use lowercase letters, digits, hyphens and underscores, starting with a letter or digit. Choose a new directory on the same volume outside the checkout.

```sh
npm run stage:r2 -- demo-a ../stage-a
```

This runs the build and link checks locally. It writes `site/` and a separate `manifest.json` without uploading anything. On Windows, an `EPERM` while renaming a directory can mean another process holds it. Close the preview or stage from a separate checkout.

For each manifest entry, upload the bytes of `site/<file>` to `key` with the specified Content-Type and Cache-Control. Compare keys, SHA-256 and both headers against retained manifests. Skip exact matches and stop on any conflict. Keep existing builds and downloads intact so older tabs and rollbacks still work.

Upload versioned sign indexes (`*.bin.gz`) as `application/gzip` **without a Content-Encoding header**. Preserve the staged bytes. The browser decompresses each file before checking the index. A normal local build still uses raw `.bin` files. Keep older builds' files available to open tabs.

## Transfer and verify

Use trusted, unchanged staging directories. The offline plan compares the new manifest with any retained manifests. Omit the previous directory for a first deployment.

```sh
node scripts/transfer-r2.mjs plan ../stage-b ../stage-a
node --test scripts/transfer-r2.test.mjs
```

For remote operations, install the optional client in the scripts directory. Set `SITE_URL` to the site's public HTTPS origin. Supply `R2_ACCOUNT_ID`, `R2_BUCKET`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` through the environment. Use bucket-scoped credentials. See [Cloudflare's S3 API compatibility notes](https://developers.cloudflare.com/r2/api/s3/api/).

```sh
npm install --prefix scripts --no-save --package-lock=false --ignore-scripts @aws-sdk/client-s3@3.1197.0
```

**Uploading to a public bucket exposes the files immediately**, even before switching the page routes. After approval, use the same stage arguments for both commands.

```sh
node scripts/transfer-r2.mjs upload ../stage-b ../stage-a
node scripts/transfer-r2.mjs verify ../stage-b ../stage-a
```

Upload reads each key, creates missing objects with `If-None-Match: *` and reads them back. Rerun after interruption. A byte or header mismatch stops the transfer. Investigate the conflict and stage changed content under fresh keys. Verify reads every listed object without writing. Budget one GET per object per pass plus a PUT and readback for each new object. Neither command changes routing or deletes objects.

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
npm run stage:r2 -- a ../stage-a-test
npm run stage:r2 -- b ../stage-b-test
node scripts/check-r2.mjs ../stage-a-test ../stage-b-test
```

The test checks an open tab across an upgrade, a reload and an ATF link after rollback. Before switching live traffic, verify all uploaded objects. Change both rewrite expressions together. To roll back, restore both previous expressions.

On the live domain, verify the root, slash redirects, passage links with queries and fragments, sitemap origin, 404 status, cache headers, compression, fonts, worker scripts and downloads. Recheck any previously missing URLs for cached errors.
