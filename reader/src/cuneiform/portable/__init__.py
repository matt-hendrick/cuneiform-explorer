"""The portable reader for a collaborator (IDEAS I-335): one `cuneiform` command, installed from a clone with uv.

  cuneiform setup  [--from URL] [--period P ...]   download a model release and verify every file's SHA-256
  cuneiform read   PHOTO|P-NUMBER|EBL-ID ... --period P   fetch the photos on demand, read them, write a run
  cuneiform viewer [--runs DIR]                     the viewer (Explorer, Review) over those runs

Everything lives in one folder, the home (cuneiform.portable.home: --home, else $CUNEIFORM_HOME, else ~/.cuneiform;
every command prints it). Its data/ is the data root of every step the read starts (CUNEIFORM_DATA), so the reader,
the detector and the viewer find the release's files, the fetched photos and the sign list there, and nothing in a
research checkout's data/ is read or written.

  release.py   the release format (a flat folder of content-named files, release.json and one manifest per period),
               building one from the recipe's models of record, and installing one (setup)
  photos.py    photos fetched on demand from CDLI and eBL into the home's photo cache, each with its URL and SHA-256
  read.py      the read: view selection, the eBL detector (transformers backend), the reader and the LM beam, each
               step the research pipeline's own script, run with the release's settings
  word_sidecars.py  the public copy of a word model's pairs sidecar (training ids and digests, no evaluation side)
  guards.py    the one switch that turns the research guards off in a portable read (nothing in it is scored)
  viewer.py    starts tools/viewer/server.py over the home's runs and photos
  cli.py       the `cuneiform` entry point ([project.scripts] in pyproject.toml)"""
