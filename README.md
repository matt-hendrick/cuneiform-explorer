# Cuneiform Explorer

Find a sequence of signs in automated readings of tablet photographs and in texts indexed from CDLI and eBL. Follow a match to the photograph or source edition, then cite the passage with its release.

## Compare a passage across tablets

In the nine-period release, choose **Signs** and search for `UR AN PA SAG SZU BA TI`. Leave the filters at their defaults. Two automated readings and two CDLI text records match, all from Ur III.

- Choose **Compare two occurrences**. On P388913 reverse 4, select **Choose as A**. On P423358 reverse 15, select **Compare with A**. Both readings start with the same seven signs. One stops at TI. The other continues for six more signs. Check the line breaks on each photograph.
- Open the two CDLI records. Look at reverse 14 on P108634 and obverse 12 on P110292. Check the edition for damage and restorations before using either passage as a parallel.

## Find and check a passage

1. Choose **Signs** and enter two or more adjacent sign names, such as `MU USZ SA` (also `MU UŠ SA`). In `MU USZ *`, the wildcard matches one indexed sign position, even an unknown count in a photo reading. To include text records, each named sign needs a named neighbor. For a single sign, use the **sign concordance**.
2. Choose a line number to open the highlighted passage. Find the row on the photo by comparing nearby lines. The nine-period release has no calibrated sign positions. For P388913 you can load the photo in Explorer. For P423358 follow **Photo page** to CDLI.
3. On the tablet page, choose **Cite a passage or search editions**. Check the selected signs and choose **Copy citation**. For a longer passage, use **Change lines** to set **From** and **Through** first. Keep the release ID with the link. Readings can change between releases.

For a known tablet, use **Catalogue ID** with its P-number, museum number or eBL number. **Download results** saves all result pages as CSV or TSV.

Enter P and all six digits for an exact CDLI lookup. Keep leading zeros. Partial museum numbers can match more than one object.

You can also paste a single CDLI artifact link or eBL fragment link into **Catalogue ID**. Explorer checks the local index without opening the link. A fragment may be linked to a text whose indexed reading comes from another edition.

### Before concluding a passage is absent

- **Words** searches photo readings from five reader groups (Ur III, Old Babylonian, Middle Babylonian, Neo-Babylonian and Neo-Assyrian). Use **Signs** to include all nine groups and indexed editions.
- Leave **Minimum confidence** at 0% to include signs without a calibrated estimate. Search includes lines marked **Below line threshold**.
- **Release → Search coverage** lists the indexed sources. When two editions share a record, only the one with the most indexable signs supplies the searchable sequence. Check other editions for variants.

**My collection** starts in the current tab. Choose **Download collection** before closing it. Browser autosave is optional and saving private notes requires a separate choice. Where ATF is available, **Edit a private copy** lets you download revisions. Edits stay private.

## Run locally

You need Node.js 22.22 or a later 22.x release, or Node.js 24.8 or newer, and a **Cuneiform Explorer data release**. This checkout contains the website code only. If you do not have a data release, request the archive from the project maintainer. A model download alone cannot supply the searchable corpus.

1. Extract the archive. Locate the folder with `release.json`, `schema.json`, the Parquet tables and `signgrams/`. Keep them together.
2. Create `.env` in the repository root. Replace the first value with the absolute path to that folder. On Windows use a path such as `C:/data/ur3`.

```dotenv
CUNEIFORM_RELEASE=/home/you/data/ur3
SITE_URL=http://localhost:4321
```

3. From the repository root, run

```sh
npm ci
npm run dev
```

Open [localhost:4321](http://localhost:4321). The first request can take several minutes while the site validates and indexes a full release. On **Release**, check the release ID, manifest digest and periods. Restart the server and refresh the page when switching releases.

## Offer reader downloads

To add **Read your own photograph** to the Release page, set `CUNEIFORM_READER_DIR` to a folder outside this checkout. Leave it unset for a data-only site. For Cuneiform Reader-1.0 the folder must contain only `reader.zip`, `cuneiform-release-1.0.zip`, `cuneiform-release-1.0-torch.zip` and the publisher?s `SHA256SUMS` (one lowercase SHA-256, two spaces and the filename per ZIP).

The build checks the model name for every period and verifies each archive before serving it under `/downloads/<release>/`. Keep that folder unchanged during the build. Use a new release ID whenever a download changes.

## Build a static copy

Set `SITE_URL` to the intended origin for citations, canonical URLs and the sitemap. Run `npm run build` to validate the data and check links, then `npm run preview` to inspect `dist/`. Source photographs still need an internet connection. Check **Release** for credits and reuse terms.

Rebuild the site and its search files together when upgrading. Exact CDLI lookups require the rebuilt number index even if the release itself is unchanged.

[Contributing and testing](docs/contributing.md) · [R2 deployment and rollback](docs/deployment.md)
