# Cuneiform Explorer

Find a sequence of signs in automated readings of tablet photographs and in texts indexed from CDLI and eBL. Follow a match to the photograph or source edition, then cite the passage with its release.

## Find and check a passage

1. Choose **Signs** and enter two or more adjacent sign names, such as `MU USZ SA` (also `MU UŠ SA`). To allow one unknown sign, try `MU USZ *`. Each sequence needs two named signs together. For a single sign, use the **photo concordance**.
2. Open a photo reading and check the line against the clay. **Photo strips** can show the matching line when the image and positions are available. Otherwise follow the source link. Check quantities and neighboring lines closely. A confident sign can sit beside an omission.
3. On the tablet page, choose **Cite a passage**, set **From** and **Through**, then **Copy citation**. Keep the release ID with the link. Readings can change between releases.

For a known tablet, use **Catalogue ID** with its P-number, museum number or eBL number. **Download results** saves all result pages as CSV or TSV.

### Before concluding a passage is absent

- **Words** searches only photo readings with word analysis. Try **Signs** to include indexed editions and periods with signs alone.
- Leave **Minimum confidence** at 0% to include signs without a calibrated estimate. Search includes lines marked **Below line threshold**.
- **Release → Search coverage** lists the indexed sources. When two editions share a record, only the one with the most indexable signs supplies the searchable sequence. Check other editions for variants.

**My collection** starts in the current tab. Choose **Download collection** before closing it. Browser autosave is optional and saving private notes requires a separate choice. Where ATF is available, **Edit a private copy** lets you download revisions. Edits stay private.

## Run locally

Use Node.js 22.18 or newer. This repository builds a static site from a separate data release. You can try it with synthetic data first.

```sh
npm ci
node scripts/demo.mjs
```

Copy the two printed settings into `.env` in the repository root, then run `npm run dev`. Open [localhost:4321](http://localhost:4321) and search **Signs** for `MU USZ SA`. Expect two photo readings (P100001 and P100002) and three text records. Choose P100001 to try **Cite a passage**. The demo uses invented records and placeholder photo links. Rerun the script and update `.env` if your system clears the temporary directory.

To use real data, unpack an Explorer release and point `CUNEIFORM_RELEASE` at the absolute path of the folder containing `release.json`. Keep the accompanying tables and indexes together. Restart the dev server and refresh the page after switching releases. **Release** shows the manifest digest and per-period models.

## Build and verify

Set `SITE_URL` to the intended origin before building. It determines citation links, canonical URLs and the sitemap.

- `npm run build` validates the release, generates `dist/` and checks internal links. Run `npm run preview` to inspect it.
- `npm run lint`, `npm run typecheck` and `npm test` check code and search behavior.
- For the full [CI checks](.github/workflows/ci.yml), use the synthetic release, install Chromium with `npx playwright install chromium` and run `npm run check`. This also builds the site, checks page sizes and runs browser tests.

See [static deployment](docs/deployment.md) for R2 rewrite rules, publishing and rollback. The **Release** page links to source credits and terms where supplied. Photo display depends on the licence recorded for each image.
