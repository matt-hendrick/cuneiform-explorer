# Deploying Cuneiform Explorer on R2

Serve the [Explorer](../README.md) as static files on a dedicated R2 custom domain. Keep credentials, staging manifests, model files and unpublished data outside the public bucket.

## Stage a build

Configure the release folder and public HTTPS origin as in the README. Pick a fresh build ID for every deployment, including code-only changes. Use lowercase letters, digits, hyphens and underscores, starting with a letter or digit. Choose a new directory on the same volume outside the checkout.

```sh
npm run stage:r2 -- demo-a ../stage-a
```

This runs the build and link checks locally. It writes `site/` and a separate `manifest.json` without uploading anything. On Windows, an `EPERM` while renaming a directory can mean another process holds it. Close the preview or stage from a separate checkout.

For each manifest entry, upload the bytes of `site/<file>` to `key` with the specified Content-Type and Cache-Control. Compare keys, SHA-256 and both headers against retained manifests. Skip exact matches and stop on any conflict. Keep existing builds and downloads intact so older tabs and rollbacks still work.

Upload versioned sign indexes (`*.bin.gz`) as `application/gzip` **without a Content-Encoding header**. Preserve the staged bytes. The browser decompresses each file before checking the index. A normal local build still uses raw `.bin` files. Keep older builds' files available to open tabs.

## Route requests

Scope the rules to the Explorer hostname and preserve the query string. Redirect slashless page paths to the same HTTPS URL with a trailing slash (308). Exclude assets and paths containing dots. Apply these [URL rewrites](https://developers.cloudflare.com/rules/transform/url-rewrite/) for build `demo-a`.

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
