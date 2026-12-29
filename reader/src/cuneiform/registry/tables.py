"""The registry's live tables and its run, score and model tables (IDEAS I-217): the _t_<table>
builders Registry.ensure calls, as methods of a base class of Registry."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, cast

import pandas as pd

from cuneiform.errors import MissingInputError
from cuneiform.paths import repo_files as AR
from cuneiform import evalsets as E
from cuneiform import predstore as PRED

from cuneiform.registry.connection import RegistryCore
from cuneiform.registry.model_history import (
    RENAMES, comparison_rows, grep_jobs, job_of_log, model_tables, trace_rows, train_log
)
from cuneiform.registry.rows import face_rows, issues, labels, no_text_issues, run_kind, run_row, tablet_row
from cuneiform.registry.schema import OGSL, TABLES, _cols

if TYPE_CHECKING:
    from collections.abc import Callable

    from cuneiform.registry.database import Registry


class RegistryTables(RegistryCore):
    """The live tables and the run, score and model tables (a base class of Registry)."""

    # ---- live tables ------------------------------------------------------------------------------------------------
    def _pred_files(self) -> list[Path]:
        """Every run's preds.parquet (wherever filed) whose footer reads with predstore's columns: one that cannot be
        read, or holds other columns, would stop the view of every run, so it is left out and listed (per_run)."""
        out = []
        for d in AR.live_run_dirs(self.root):
            f = d / PRED.PREDS
            if f.is_file() and self.per_run(("predictions", "prediction_tablets"), [d.name],
                                            lambda f=f: self._pred_columns(f)):
                out.append(f)
        return out

    _PRED_OK: ClassVar[set[tuple]] = set()       # (file, size, mtime) of the preds.parquet files checked

    def _pred_columns(self, f: Path) -> bool:
        """True when F's columns are predstore's (its footer: ~0.5 ms a file, once per process per version of it)."""
        st = os.stat(f)
        key = (str(f), st.st_size, st.st_mtime_ns)
        if key not in self._PRED_OK:
            import pyarrow.parquet as pq
            cols = tuple(pq.read_schema(f).names)
            if cols != PRED.COLS:
                raise ValueError(f"{self.rel(f)} has the columns {list(cols)}, not predstore's {list(PRED.COLS)}")
            self._PRED_OK.add(key)
        return True

    def _pred_source(self, files: list[Path]) -> str:
        lst = ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files)
        return (f"(SELECT regexp_extract(replace(filename, chr(92), '/'), '([^/]+)/{PRED.PREDS}$', 1) AS run, * "
                f"EXCLUDE (filename) FROM read_parquet([{lst}], filename = true))")

    def _t_predictions(self) -> None:
        files = self._pred_files()
        if not files:
            return self._register("predictions", pd.DataFrame())
        cols = ", ".join(f'"{c}"' for c, _ in TABLES["predictions"])
        self.con.execute(f"CREATE OR REPLACE VIEW predictions AS SELECT {cols} FROM {self._pred_source(files)} "
                         "WHERE line IS NOT NULL")

    def _t_prediction_tablets(self) -> None:
        files = self._pred_files()
        if not files:
            return self._register("prediction_tablets", pd.DataFrame())
        self.con.execute(f"CREATE OR REPLACE VIEW prediction_tablets AS SELECT run, pid, reader, faces_read, "
                         f"CAST(n_lines AS INTEGER) AS n_lines, extra FROM (SELECT run, pid, "
                         f"any_value(reader) FILTER (WHERE line IS NULL) AS reader, "
                         f"any_value(faces_read) FILTER (WHERE line IS NULL) AS faces_read, "
                         f"count(line) AS n_lines, any_value(extra) FILTER (WHERE line IS NULL) AS extra "
                         f"FROM {self._pred_source(files)} GROUP BY run, pid)")

    def _t_strata(self) -> None:  # strict-ok: unused-member called as getattr(self, f"_t_{n}") (connection.py)
        from cuneiform import strata as STR
        files = [d / STR.FILE for d in AR.live_run_dirs(self.root) if (d / STR.FILE).is_file()]
        if not files:
            self._register("strata", pd.DataFrame(columns=[c for c, _ in TABLES["strata"]]))
            return
        lst = ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files)
        cols = ", ".join(f'"{c}"' for c, _ in TABLES["strata"][1:])
        self.con.execute(f"CREATE OR REPLACE VIEW strata AS SELECT regexp_extract(replace(filename, chr(92), '/'), "
                         f"'([^/]+)/{STR.FILE}$', 1) AS run, {cols} FROM read_parquet([{lst}], filename = true)")

    def _t_scorecard(self) -> None:  # strict-ok: unused-member called as getattr(self, f"_t_{n}") (connection.py)
        from cuneiform import scorecard as SCF
        files = [d / SCF.FILE for d in AR.live_run_dirs(self.root) if (d / SCF.FILE).is_file()]
        if not files:
            self._register("scorecard", pd.DataFrame(columns=[c for c, _ in TABLES["scorecard"]]))
            return
        lst = ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files)
        cols = ", ".join(f'"{c}"' for c, _ in TABLES["scorecard"][1:])
        self.con.execute(f"CREATE OR REPLACE VIEW scorecard AS SELECT regexp_extract(replace(filename, chr(92), '/'), "
                         f"'([^/]+)/{SCF.FILE}$', 1) AS run, {cols} FROM read_parquet([{lst}], filename = true)")

    def _t_sets(self) -> None:
        fr = pd.DataFrame([(c, r, p, s) for c, r, ids, s in E.frozen_sets() for p in ids],
                          columns=["set_code", "role", "pid", "source"])
        self.con.register("_fr", fr)
        self.con.execute("CREATE OR REPLACE TABLE sets AS SELECT set_code, role, pid, source FROM _fr UNION ALL "
                         "SELECT DISTINCT face_set, 'train_face', pid, 'data/' || face_set || '/index.jsonl' FROM faces")
        self.con.unregister("_fr")

    def _t_records(self) -> None:
        from cuneiform import cleansubset as CS, records as RC
        self._register("records", pd.DataFrame(CS.with_clean(RC.rows()), columns=[c for c, _ in TABLES["records"]]))

    def _t_recipe(self) -> None:
        from cuneiform import recipe as RP
        self._register("recipe", pd.DataFrame(RP.table_rows(RP.load()), columns=[c for c, _ in TABLES["recipe"]]))

    def _t_findings(self) -> None:
        from cuneiform.notebook import findings as FD
        rows = [{**{k: f.get(k) for k in ("id", "date", "status", "superseded_by", "title", "decision", "replaces")},
                 **{k: ",".join(f[k]) for k in FD.LIST_FIELDS}, "file": f"notebook/findings/{f['_file']}",
                 "bytes": f["_bytes"]} for f in FD.Notebook(self.root).findings.values()]
        self._register("findings", pd.DataFrame(rows, columns=[c for c, _ in TABLES["findings"]]))

    def _t_finding_links(self) -> None:
        from cuneiform.notebook import findings as FD
        rows = []
        for fid, f in FD.Notebook(self.root).findings.items():
            rows += [(fid, k[:-1] if k != "sources" else "source", x) for k in FD.LIST_FIELDS
                     for x in f[k]]
            rows += [(fid, k, f[k]) for k in ("replaces", "superseded_by") if f.get(k)]
        self._register("finding_links", pd.DataFrame(rows, columns=["finding", "kind", "target"]))

    def _t_record_recipe(self) -> None:
        """Each read of record against the current recipe, from the records table and the runs table's config.json
        and gold_parse (a record whose run has no runs row reads as settings unknown)."""
        from cuneiform import recipe as RP
        cfgs = {r: (json.loads(c) if isinstance(c, str) else None, g) for r, c, g in self.rows(
            "SELECT run, config, gold_parse FROM runs WHERE run IN (SELECT run FROM records WHERE role = 'record')")}
        self._register("record_recipe", pd.DataFrame(RP.record_rows(RP.load(), configs=cfgs),
                                                     columns=[c for c, _ in TABLES["record_recipe"]]))

    def _t_labels(self) -> None:
        self._register("labels", pd.DataFrame(labels(self.root), columns=["pid", "key", "value", "source"]))

    def _t_issues(self) -> None:
        tabs = self.df("SELECT pid, n_lines FROM tablets")
        texts = sorted((self.data / "ext").glob("ebl_photos*/texts.jsonl"))
        rows = issues(self.root, self.data) + no_text_issues(tabs, self.data / "gold", texts)
        self._register("issues", pd.DataFrame(rows, columns=["pid", "kind", "note", "source"]))

    def _t_copies(self) -> None:
        def B(name: str) -> Path:
            return AR.benchmark_path(name, self.root, must_exist=False)
        rows = []
        for v, name in [("v0", "lm_near_copies_v0.json"), *E.NEAR_COPY_VERSIONS.items()]:
            if not B(name).exists():
                raise FileNotFoundError(f"near-copy list missing: {B(name)}")
            d = json.loads(B(name).read_text(encoding="utf-8"))
            d = d.get("copies", d)
            rows += [(f"near_copies_{v}", e, c, f"benchmark/{name}") for e, cs in d.items() for c in sorted(cs)]
        tw = json.loads(AR.benchmark_path(E.MUSEUM_TWINS, self.root).read_text(encoding="utf-8"))["twins"]
        rows += [("museum_twins", e, c, f"benchmark/{E.MUSEUM_TWINS}") for e, cs in tw.items() for c in sorted(cs)]
        for name in (*E.TWIN_LISTS, "ur3_test2_twins_v0.txt", "ob_letters_test_twins_v0.txt",
                     "mb_kassite_val_twins_v0.txt", "ob_val_twins_v0.txt", "mb_test2v2_twins_v0.txt"):   # I-230
            rows += [(name.removesuffix(".txt"), None, c, f"benchmark/{name}") for c in E.id_list(B(name))]
        self._register("copies", pd.DataFrame(rows, columns=["list", "eval_id", "copy_id", "source"]))

    def _t_pool(self) -> None:
        bl = []
        for f in sorted(self.data.glob("backlog_*/ids.txt")):
            bl += [(p, "backlog", f"data/{f.parent.name}/ids.txt") for p in E.id_list(f)]
        self.con.register("_bl", pd.DataFrame(bl, columns=["pid", "kind", "source"]))
        self.con.execute("CREATE OR REPLACE TABLE pool AS "
                         "SELECT pid, CASE WHEN role = 'train_face' THEN 'train' ELSE 'eval' END AS kind, "
                         "set_code AS source FROM sets UNION ALL SELECT pid, kind, source FROM _bl")
        self.con.unregister("_bl")

    # ---- cached tables ----------------------------------------------------------------------------------------------
    def _t_faces(self) -> None:
        self._per_set("faces", "faces_*/index.jsonl", lambda f, name: self.cached(
            ("faces",), name, [f], lambda: ({"faces": face_rows(f, name)}, []))["faces"])

    def _per_set(self, table: str, pattern: str, part: Callable[[Path, str], Path]) -> None:
        """TABLE from one cached part per data dir holding PATTERN: part(file, dir name), the part's Parquet file."""
        keep = {f.parent.name for f in self.data.glob(pattern)}
        files = [part(f, f.parent.name) for f in sorted(self.data.glob(pattern))]
        self._prune(table, keep)
        self._view_parts(table, files)

    def _t_tablets(self) -> None:
        sets = E.frozen_sets()
        ev = sorted({p for _c, _r, ids, _s in sets for p in ids})
        set_files = sorted({self._abs(s) for *_x, s in sets})
        gold = [self.data / "gold" / f"{p}.atf" for p in ev]
        texts = sorted((self.data / "ext").glob("ebl_photos*/texts.jsonl"))

        def build() -> tuple[dict, list]:
            rows = [r for r in (tablet_row(p, self.data / "gold", texts) for p in ev) if r]
            return {"tablets": pd.DataFrame(rows, columns=[c for c, _ in TABLES["tablets"]])}, []
        f = self.cached(("tablets",), "all", [*set_files, AR.benchmark_path("multicol_splits_v1.json", self.root, must_exist=False), *gold, *texts,
                                             self._ogsl_file()], build)
        self._view_parts("tablets", [f["tablets"]])

    def _score_parts(self, names: list[str]) -> list[Path]:
        """The cached scores part of each run in NAMES (runs/<run>: its score cache through scorecache.cached_tablet_scores,
        never re-scored here). A run whose part cannot be built (no summary.json; a tablet its summary scored with no
        cached score: the cache is derived and not in git) has none, and its reason goes to score_errors (per_run: the
        unscored and unbuildable tables) instead of stopping every other run's scores (IDEAS I-368); a run built again
        leaves it."""
        runs_dir = AR.runs_root(self.root)
        files = []
        for name in names:
            d, kind = AR.run_dir(name, self.root), run_kind(name)
            sj = d / "summary.json"

            def build(d: Path = d, kind: str = kind) -> tuple[dict, list]:
                from cuneiform import scorecache as SC
                sc = SC.cached_tablet_scores(d.name, "sign", runs_dir=runs_dir)
                df = pd.DataFrame([(d.name, s["pid"], s["pred_signs"], s["matched_pred"], s["gold_visible"],
                                    s["matched_visible"], kind) for s in sc.values()],
                                  columns=[c for c, _ in TABLES["scores"]])
                return {"scores": df}, PRED.score_files(d, "sign", sc)

            def part(name: str = name, sj: Path = sj, build: Callable[[], tuple[dict, list]] = build) -> Path:
                if not sj.is_file():
                    raise MissingInputError(subject=str(name), reason=f"no {self.rel(sj)} (not a scored run)",
                                            path=str(sj))
                return self.cached(("scores",), name, [sj], build)["scores"]
            f = self.per_run(("scores",), [name], part)
            if f is not None:
                files.append(f)
        return files

    def _t_scores(self) -> None:
        names = [d.name for d in AR.live_run_dirs(self.root) if run_kind(d.name) != "input"
                 and (d / "summary.json").exists()]
        files = self._score_parts(names)
        self._prune("scores", set(names))
        self._view_parts("scores", files)

    def _t_unscored(self) -> None:
        """Every run of scores (and of record_scores) whose per-tablet scores could not be read, with the reason."""
        self._register("unscored", pd.DataFrame([(r, k, why) for r, (k, why) in sorted(self.score_errors.items())],
                                                columns=[c for c, _ in TABLES["unscored"]]))

    def _t_record_scores(self) -> None:
        """The scores of the reads of record only (the records table's runs that are scored runs, as scores counts
        them: a summary.json; an external read scored by its own scorer has none), from the same cached parts."""
        runs = sorted({r for (r,) in self.con.execute("SELECT DISTINCT run FROM records WHERE run IS NOT NULL")
                       .fetchall() if run_kind(r) != "input" and (AR.run_dir(r, self.root) / "summary.json").exists()})
        self._view_parts("record_scores", self._score_parts(runs))

    def _t_runs(self) -> None:
        """One cached part per run (I-382: one half-written or unreadable summary.json or config.json stopped the whole
        table), so a run that cannot be read is left out and listed (per_run)."""
        ds = [d for d in AR.live_run_dirs(self.root) if (d / "summary.json").exists() or (d / "config.json").exists()]
        sets = E.frozen_sets()          # the set codes are inferred against them: a new or changed list rebuilds
        fp = hashlib.sha1(json.dumps(sorted((c, sorted(ids)) for c, _r, ids, _s in sets)).encode()).hexdigest()
        files = []
        for d in ds:
            prim = [f for f in (d / "summary.json", d / "config.json", d / "ser.json") if f.exists()]

            def part(d: Path = d, prim: list[Path] = prim) -> Path:
                return self.cached(("runs",), d.name, prim, lambda: ({"runs": pd.DataFrame(
                    [run_row(d, sets)], columns=[c for c, _ in TABLES["runs"]])}, []), extra=f"frozen_sets {fp}")["runs"]
            f = self.per_run(("runs",), [d.name], part)
            if f is not None:
                files.append(f)
        self._prune("runs", {d.name for d in ds})
        self._view_parts("runs", files)

    def _t_catalogue(self) -> None:
        from cuneiform import corpus as C
        files = []
        for snap, d in sorted(C.SNAPSHOTS.items()):
            d = self.data / d.name                 # the snapshot directory under this data root
            csvf = d / C.CAT_FILE
            if not csvf.exists():
                raise FileNotFoundError(f"CDLI snapshot {snap!r}: {csvf} missing (corpus.SNAPSHOTS)")

            def build(snap: str = snap, csvf: Path = csvf) -> tuple[dict, list]:
                cat = C._read_catalogue(csvf)
                cols = [c for c, _ in TABLES["catalogue"]][2:]
                return {"catalogue": pd.DataFrame([(snap, p, *[r.get(c, "") for c in cols]) for p, r in cat.items()],
                                                  columns=[c for c, _ in TABLES["catalogue"]])}, []
            files.append(self.cached(("catalogue",), snap, [csvf], build)["catalogue"])
        self._view_parts("catalogue", files)

    def _t_traces(self) -> None:
        files, keep = [], set()
        for f in AR.log_files(self.root):           # logs/ and logs/archive/<yyyy-mm>/ (cuneiform.paths.repo_files)
            if f.name.startswith("train_"):
                continue
            keep.add(f.stem)
            # trace_rows reads the job script: an old job's at a fixed commit (repo_files.JOB_SCRIPTS_AT), an early
            # chain's file (its edit is seen); which script it is (one created later) is extra
            job = job_of_log(f, self.root)
            js = AR.resolve(job, self.root)
            files.append(self.cached(("traces",), f.stem, [f], lambda f=f, js=js: (
                {"traces": pd.DataFrame(trace_rows(f, self.root), columns=[c for c, _ in TABLES["traces"]])},
                [js] if js.suffix == ".sh" and js.exists() else []), extra=f"{job} {AR.JOB_SCRIPTS_AT}")["traces"])
        self._prune("traces", keep)
        self._view_parts("traces", files)

    def _t_comparisons(self) -> None:
        files, keep = [], set()
        for f in AR.log_files(self.root):           # logs/ and logs/archive/<yyyy-mm>/ (cuneiform.paths.repo_files)
            if f.name.startswith("train_"):
                continue
            keep.add(f.stem)
            files.append(self.cached(("comparisons",), f.stem, [f], lambda f=f: (
                {"comparisons": pd.DataFrame(comparison_rows(f, self.root), columns=_cols("comparisons"))}, []),
                extra=job_of_log(f, self.root))["comparisons"])
        self._prune("comparisons", keep)
        self._view_parts("comparisons", files)

    def _t_models(self) -> None:
        mdir = self.data / "models"
        tr = self.con.execute("SELECT model, log, line, script, env, argv, job, env_why FROM traces "
                              "ORDER BY log, line").fetchall()
        by: dict[str, tuple] = {}
        for r in tr:
            by[r[0]] = r                                 # the last traced command wins (a retry repeats it)
        jobtext = {j: t for j, (_at, t) in AR.job_scripts(self.root).items()}   # the old job scripts (I-525)
        files = {t: [] for t in ("models", "epochs", "vocab", "lineage")}
        keep = set()
        bfp = E._backfill_path() if E.LINEAGE_BACKFILL else mdir / "lineage_backfill.json"
        bf = json.loads(bfp.read_text(encoding="utf-8")).get("models", {}) if bfp.exists() else {}
        ren = self.root / RENAMES
        # the old names find the training logs of ob-face-00..03, ur3-face-00..02, mb-face-01..03: needed wherever
        # training logs are read (a checkout without logs/train_*.log, e.g. a worktree, reads none)
        if not ren.exists() and AR.log_files(self.root, "train_*.log"):
            raise FileNotFoundError(f"{ren} missing: the 2026-11-23 renaming (old -> new model names) finds the "
                                    "training logs of the models trained before it")
        old = {v: k for k, v in json.loads(ren.read_text(encoding="utf-8"))["models"].items()} if ren.exists() else {}
        for md in sorted(p for p in mdir.iterdir() if p.is_dir()) if mdir.exists() else []:
            if not any((md / f).exists() for f in ("meta.json", "face.pt", "crnn.pt", "vocab.json")):
                continue
            keep.add(md.name)
            trace = by.get(md.name)
            grep = grep_jobs(md.name, jobtext)
            log = train_log(self.root, md.name, bf.get(md.name), old.get(md.name))
            prim = [md / f for f in ("meta.json", "vocab.json", "arch.json", "state.pt")] + [log, bfp]

            def build(md: Path = md, trace: tuple | None = trace, grep: list[str] = grep, log: Path = log,
                      bfp: Path = bfp) -> tuple[dict, list]:
                return model_tables(md, trace, grep, log, bfp, cast("Registry", self))   # Registry derives from it
            got = self.cached(("models", "epochs", "vocab", "lineage"), md.name, prim, build,
                              extra=json.dumps([trace, grep]))
            for t in files:
                files[t].append(got[t])
        for t in files:
            self._prune(t, keep)
        self._view_parts("models", files["models"])
        for t in ("epochs", "vocab", "lineage"):
            self._view_parts(t, files[t])
            self.ready.add(t)

    def _t_epochs(self) -> None:
        self.ensure("models")

    _t_vocab = _t_epochs
    _t_lineage = _t_epochs

    # ---- line-level and photo tables (IDEAS I-224) ------------------------------------------------------------------
    def _ogsl_file(self) -> Path:
        from cuneiform import atf as A
        return Path(A.REF) / OGSL
