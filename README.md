# Cuneiform Explorer

Search signs in photo readings and editions from CDLI, eBL and, in some releases, ORACC. Check a reading against the photograph or follow the source link for the full edition.

A photo reading is an automated transcription (OCR). The tablet may already have a published edition, even if this release has no link to it.

If you have the code and a data release, [run Explorer locally](#run-locally).

## Compare a passage across tablets

Try this search in the nine-period release.

1. Choose **Signs**, enter `UR AN PA SAG SZU BA TI` and keep the default filters. Expect two photo readings and two CDLI records, all Ur III.
2. Select **Compare two occurrences**. Choose P388913 reverse 4 as A, then select **Compare with A** on P423358 reverse 15. The first reading ends at TI. The second continues for six more signs.
3. Check the line breaks on the photographs. Open the photo in Explorer for P388913. For P423358, follow **Photo page** to CDLI. Use neighbouring lines to locate the row. This release has no verified sign positions.
4. Compare the editions on CDLI, especially P108634 reverse 14 and P110292 obverse 12. Check for damage and editorial restorations before citing a parallel.

**Missing a passage?** Try two adjacent signs you trust. **Words** searches only photo readings in five periods. For a known tablet, choose **Catalogue ID**. The **Guide** in Explorer explains gaps, doubtful signs and how to cite a passage.
## Run locally

You need Node.js 22.22 or a later 22.x release, or Node.js 24.8 or newer, and a **Cuneiform Explorer data release**. This checkout contains the website code only. If you do not have a data release, request the archive from the project maintainer. A model download alone cannot supply the searchable corpus.

1. Extract the archive. Locate the folder with `release.json`, `schema.json`, the Parquet tables and `signgrams/`. Keep them together.
2. Create `.env` in the repository root. Replace the first value with the absolute path to that folder. On Windows use a path such as `C:/data/explorer`.

```dotenv
CUNEIFORM_RELEASE=/home/you/data/explorer
SITE_URL=http://localhost:4321
```

3. From the repository root, run

```sh
npm ci
npm run dev
```

Open [localhost:4321](http://localhost:4321). The first request can take several minutes while the site validates and indexes a full release. On **Release**, check the release ID, manifest digest and periods. Restart the server and refresh the page when switching releases.

For a static copy, set `SITE_URL` to the intended origin for citations and links. Run `npm run build`, then `npm run preview`. Rebuild the site and search files together on upgrades. Viewing source photographs requires an internet connection.

[Contributing and testing](docs/contributing.md) · [Reader downloads](docs/deployment.md#offer-reader-downloads) · [R2 deployment and rollback](docs/deployment.md)
