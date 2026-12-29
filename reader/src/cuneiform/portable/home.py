"""The portable home: the one folder that holds a collaborator's releases, photo cache, runs and corrections.

The home is --home when given, else $CUNEIFORM_HOME, else ~/.cuneiform. Every command prints which one it uses and
why, so the choice is never silent. Layout:

  <home>/config.json            the release URL setup last used (so a later setup needs no --from)
  <home>/data/                  the data root of every step the read starts (CUNEIFORM_DATA); face_infer.py and the
                                crop and detector steps run with the home as their working directory, so ./data is it
    releases/<version>/...      the installed release files (release.py), releases/installed.json what is installed
    ref/ogsl/ogsl/ogsl-sl.json  the sign list (from the release)
    img/<id>.jpg (+ .prov.json) the photo cache (photos.py), fetch/fetched.jsonl one line per download
    ext/detr_in/<run>/          the face crops of a read; ext/detr_out/<run>/ their detector boxes
  <home>/runs/<run>/            the runs (preds.parquet, words.json, read.tsv, read.log, config.json, portable.json);
                                runs/_<run>/ their source lists
  <home>/corrections/           what the viewer's Review writes"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV = "CUNEIFORM_HOME"
DEFAULT = Path("~") / ".cuneiform"
DATA_DIR = "data"          # the home's data root: face_infer.py reads it as ./data from the home


@dataclass(frozen=True)
class Home:
    root: Path
    how: str = ""

    @property
    def data(self) -> Path:
        return self.root / DATA_DIR

    @property
    def img(self) -> Path:
        return self.data / "img"

    @property
    def releases(self) -> Path:
        return self.data / "releases"

    @property
    def installed(self) -> Path:
        return self.releases / "installed.json"

    @property
    def fetch_log(self) -> Path:
        return self.data / "fetch" / "fetched.jsonl"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def corrections(self) -> Path:
        return self.root / "corrections"

    @property
    def config(self) -> Path:
        return self.root / "config.json"

    def make(self) -> Home:
        for d in (self.data, self.img, self.releases, self.runs, self.corrections):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def env(self) -> dict[str, str]:
        """The environment of every step the read and the viewer start: the home's data root, its runs and its
        corrections (dataroot.ENV is the data-root variable; only the resolver reads it)."""
        from cuneiform.paths import data_root as dataroot
        return {dataroot.ENV: str(self.data), "CUNEIFORM_RUNS": str(self.runs),
                "CUNEIFORM_CORRECTIONS": str(self.corrections)}


def resolve(arg: str | os.PathLike[str] | None = None) -> Home:
    """The home and how it was chosen: ARG (--home), else $CUNEIFORM_HOME, else ~/.cuneiform."""
    if arg:
        p, how = Path(arg), "--home"
    elif os.environ.get(ENV):
        p, how = Path(os.environ[ENV]), f"${ENV}"
    else:
        p, how = DEFAULT, f"the default (no --home, no ${ENV})"
    h = Home(p.expanduser().resolve(), how)
    from cuneiform.paths import data_root as dataroot
    if h.root == dataroot.REPO.resolve():          # its data/ is the research data root: setup would write over it
        raise ValueError(f"{h.root} ({how}) is the research checkout: its data/ is the research data root; choose "
                         "another home folder")
    return h
