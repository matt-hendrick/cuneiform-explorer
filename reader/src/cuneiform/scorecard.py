"""The transcription scorecard's per-read files (IDEAS I-627): runs/<run>/scorecard.parquet (FILE: the per-tablet
counts, long: pid, arm, grp, metric, value) and scorecard_lines.parquet (LINES: one record per scorer line pair), both
written by python -m cuneiform.scorecard_report count RUN (SCRIPT) and derived like the score cache (not in git). The footer
holds what they were computed from (stamp): a file whose stamp is not the read's now is stale, and load stops naming
the command. The registry's scorecard table is live over every read's FILE (`reg.py q scorecard RUN-OR-SET`).

PUBLICATION_RATES are I-612's line, sign and numeral measures (F-0270, cuneiform.publication_risk).
RATES adds I-663 explicit numeral recovery. LINE_RATES covers a line group and WORDS covers CER and words."""
from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

VERSION = "scorecard-v2"
FILE, LINES = "scorecard.parquet", "scorecard_lines.parquet"
SCRIPT = "-m cuneiform.scorecard_report"           # the command, after `uv run python`
COLUMNS = ("pid", "arm", "grp", "metric", "value")
STAMP = ("version", "preds_sha1", "words_sha1", "gold_parse", "gold_revision", "score_stamp")

LINE_RATES = {
    "exact": "eligible", "one": "eligible", "missing": "eligible",
    "exact_signs": "eligible_signs", "one_signs": "eligible_signs",
    "substitution": "eligible", "insertion": "eligible", "deletion": "eligible",
}
PUBLICATION_RATES = {
    **LINE_RATES, "lines": "raw_lines", "signs": "raw_signs", "wrong": "signs",
    "recovered": "visible", "omitted": "refs", "unmatched": "lines", "invented": "lines",
    "lost_num": "num", "false_num": "pred_num", "edits": "visible",
}
RATES = {**PUBLICATION_RATES, "recovered_explicit_num": "explicit_num"}
WORDS = {"char_edits": "chars", "wrong_words": "words", "hit_words": "ref_words"}


class ScorecardError(SystemExit):
    """A missing, stale or mismatched input: the scorecard stops and says which (rule 4)."""


def stamp(run: str, runs_dir: Path | str | None = None) -> dict[str, Any]:
    """What RUN's scorecard is computed from now: VERSION, the predictions' and words' SHA-1s, the gold parse and
    revision (cuneiform.ser.inputs) and the stamp of its sign-level score cache."""
    from . import runs as RU, scorestamp as STP, ser
    inputs = ser.inputs(run, runs_dir)
    return {"version": VERSION, **{k: inputs[k] for k in STAMP[1:-1]},
            "score_stamp": STP.read_score_stamp(RU.run_dir(run, runs_dir), "sign")}


def write(path: Path, df: pd.DataFrame, meta: dict[str, Any]) -> None:
    """DF as PATH (atomic), META in its footer."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    tab = pa.Table.from_pandas(df, preserve_index=False)
    tab = tab.replace_schema_metadata({"scorecard": json.dumps(meta)})
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    pq.write_table(tab, tmp, compression="zstd")
    tmp.replace(path)


def read(path: Path) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """(rows, footer) of PATH, None when there is none."""
    import pyarrow.parquet as pq
    if not path.is_file():
        return None
    t = pq.read_table(path)
    return t.to_pandas(), json.loads((t.schema.metadata or {})[b"scorecard"])


def stale(run: str, meta: dict[str, Any] | None, runs_dir: Path | str | None = None) -> str | None:
    """Why RUN's scorecard footer META is not current (None: it is)."""
    if meta is None:
        return f"no {FILE}"
    now = stamp(run, runs_dir)
    diff = [k for k in STAMP if meta.get(k) != now[k]]
    return f"its {', '.join(diff)} changed" if diff else None


def load(run: str, runs_dir: Path | str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """RUN's counts and footer, checked fresh; missing or stale stops, naming the command that writes them."""
    from . import runs as RU
    got = read(RU.run_dir(run, runs_dir) / FILE)
    why = stale(run, None if got is None else got[1], runs_dir)
    if why is not None or got is None:
        raise ScorecardError(f"{run}: scorecard {why}: uv run python {SCRIPT} count {run}")
    return got


def pooled(df: pd.DataFrame, arm: str = "all") -> pd.DataFrame:
    """ARM's pooled counts of a read's scorecard rows DF: per rate its count, denominator, rate and tablets."""
    import pandas as pd
    part = df[(df.arm == arm) & (df.grp == "all")]
    if part.empty:
        raise ScorecardError(f"no rows of arm {arm!r} (arms: {', '.join(sorted(set(df.arm)))})")
    tot = part.groupby("metric").value.sum()
    raw = df[(df.arm == "all") & (df.grp == "all")].groupby("metric").value.sum()
    tabs = part[part.value > 0].groupby("metric").pid.nunique()
    rows = []
    for metric, den in (RATES | WORDS).items():
        d = raw.get(den.removeprefix("raw_"), 0) if den.startswith("raw_") else tot.get(den, 0)
        if not d or metric not in tot.index or (arm.startswith("wrong_") and metric in ("invented", "edits")):
            continue
        rows.append((metric, int(tot.get(metric, 0)), den, int(d), tot.get(metric, 0) / d, int(tabs.get(den.removeprefix("raw_"), 0))))
    return pd.DataFrame(rows, columns=["metric", "count", "denominator", "of", "rate", "tablets"])


def photo_source(pid: str) -> str:
    """CDLI (a P-number's photo) or eBL (a museum number: the eBL fragment photos)."""
    import re
    return "CDLI" if re.fullmatch(r"P\d{6}", pid) else "eBL"


def registry_strata(reg: Any, pids: list[str]) -> pd.DataFrame:
    """The scorecard's tablet strata (IDEAS I-527; also cuneiform.error_budget's): object (tablets table), genre and language
    (corpus table: CDLI catalogue, else eBL) and photo source of PIDS, from the registry REG."""
    import pandas as pd
    q = ",".join(f"'{p}'" for p in pids)
    obj = reg.df(f"SELECT pid, coalesce(object, '') AS object FROM tablets WHERE pid IN ({q})")
    cor = reg.df(f"SELECT id AS pid, any_value(genre) AS genre, any_value(language) AS language, "
                 f"any_value(atf_lang) AS atf_lang FROM corpus WHERE id IN ({q}) GROUP BY id")
    df = pd.DataFrame({"pid": pids}).merge(obj, on="pid", how="left").merge(cor, on="pid", how="left")
    df["photo_source"] = [photo_source(p) for p in df["pid"]]
    return df
