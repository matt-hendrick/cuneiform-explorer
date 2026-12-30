# Run the Explorer website

To search real texts, [open Explorer](https://cuneiformexplorer.org/) or [try a passage comparison](../README.md#compare-two-readings). To [read a photograph](https://cuneiformexplorer.org/read/), you only need a browser.

## Run locally

Use Node.js 24.16 or later in the 24.x series. Keep the whole repository together. The website reads the benchmark report and research notebook from its sibling directories.

**For the full collection**, you need a complete Explorer data release. This includes the Parquet tables and the sign indexes. The Reader models and individual downloads on the site do not supply that directory. [Contact the maintainer](mailto:contact@cuneiformexplorer.org) about access. To work on the interface without the corpus, use the [small test collection](../docs/contributing.md#test-the-website).

1. Extract the release outside the repository. Find the directory containing `release.json`, `schema.json`, the Parquet tables and `signgrams/`.
2. Create `website/.env` with the absolute path to that directory. On Windows use forward slashes, for example `C:/data/explorer`.

```dotenv
CUNEIFORM_RELEASE=/home/you/data/explorer
SITE_URL=http://localhost:4321
```

3. From `website/`, run

```sh
npm ci
npm run dev
```

Open [localhost:4321](http://localhost:4321). The first request can take several minutes while Explorer checks and indexes the corpus. Confirm the release ID and periods on **Release**. Restart the server after changing releases. Viewing source photographs requires internet access.

To include the [browser Reader](../browser-reader/README.md) locally, build its nine-period bundle and set `CUNEIFORM_BROWSER_DIR` in `website/.env` to the absolute path of `browser-reader/dist`. Restart the server and open [/read/](http://localhost:4321/read/).

For a static preview, run `npm run build` and then `npm run preview`. Set `SITE_URL` before building because it appears in citations and canonical links. See [deployment](../docs/deployment.md) to include Reader downloads or stage the site for R2.
