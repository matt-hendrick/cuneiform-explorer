"""The registry's line-level, photo, job and corpus tables (IDEAS I-224, I-225, I-238): the
_t_<table> builders Registry.ensure calls, as methods of a base class of Registry."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from cuneiform.errors import MissingInputError
from cuneiform.paths import repo_files as AR
from cuneiform import predstore as PRED
from cuneiform import tabletdrops as TD
from cuneiform import ondisk_files as ODF
from cuneiform import ondisk_sources as ODS

from cuneiform.registry.coverage import corpus_view, line_set_rows, object_key_rows
from cuneiform.registry.rows import (
    ATF_BUCKETS, EBL_DELTA, EBL_EXPORT, PHOTO_BUCKETS, PHOTO_SNAPSHOT, face_scale_rows, gold_tables, job_rows,
    line_tables, photo_rows_many, run_kind
)
from cuneiform.registry.schema import _cols, under
from cuneiform.registry.tables import RegistryTables

if TYPE_CHECKING:
    from collections.abc import Callable

    from cuneiform.registry.database import Registry


class RegistryLineTables(RegistryTables):
    """The line-level, photo, job and corpus tables (a base class of Registry)."""

    def _t_gold_lines(self) -> None:
        golds = sorted((self.data / "gold").glob("*.atf"))
        f = self.cached(("gold_lines", "gold_faces"), "all", [*golds, self._ogsl_file()],
                        lambda: gold_tables(golds))
        self._view_parts("gold_lines", [f["gold_lines"]])
        self._view_parts("gold_faces", [f["gold_faces"]])
        self.ready.add("gold_faces")

    def _t_gold_faces(self) -> None:
        self.ensure("gold_lines")

    def _t_line_align(self) -> None:
        runs_dir = AR.runs_root(self.root)
        items, keep = [], set()
        for d in AR.live_run_dirs(self.root):
            sj = d / "summary.json"
            if run_kind(d.name) == "input" or not sj.exists():
                continue
            keep.add(d.name)

            def item(d: Path = d, sj: Path = sj) -> tuple[str, list[Path], str, Callable, tuple]:
                pt = ODF.RunSummary.read(sj).as_dict().get("sign", {}).get("per_tablet")
                if pt is None:
                    raise MissingInputError(subject=d.name, reason="summary.json has no sign-level per-tablet scores; "
                                                                   "score the run (cuneiform.runs.score_run)", path=str(sj))
                pids = sorted(pt)
                prim = [sj, *[x for x in (d / "config.json",) if x.exists()], self._ogsl_file(),
                        *PRED.source_files(d, pids), *[self.data / "gold" / f"{p}.atf" for p in pids]]
                return d.name, prim, "", line_tables, (str(runs_dir), d.name, str(self.data), pids)
            it = self.per_run(("line_align", "pred_lines"), [d.name], item)
            if it is not None:
                items.append(it)
        # a run whose part cannot be computed (a scored tablet's gold or prediction gone) is left out and listed
        got = self.cached_many(("line_align", "pred_lines"), items, runs=[[it[0]] for it in items])
        for t in ("line_align", "pred_lines"):
            self._prune(t, keep)
            self._view_parts(t, [g[t] for g in got if g is not None])
        self.ready.add("pred_lines")

    def _t_pred_lines(self) -> None:
        self.ensure("line_align")

    def _detr_reads(self) -> list[tuple[str, str | None, str, float, list[str], list[str]]]:
        """(part, FACES_DIR or None, DETR_DIR, DETR_K, the tablets scored by those runs, the runs) of every scored run
        read at NSCALE=detr."""
        out: dict[tuple, set] = {}
        for run, cfg in self.con.execute("SELECT run, config FROM runs WHERE config IS NOT NULL").fetchall():
            env = (json.loads(cfg).get("env") or {})
            if env.get("NSCALE") == "detr" and env.get("DETR_DIR"):
                key = (env.get("FACES_DIR") or None, env["DETR_DIR"], float(env.get("DETR_K", "1.0")))
                out.setdefault(key, set()).add(run)
        pids = {}
        for run, pid in self.con.execute("SELECT run, pid FROM scores").fetchall():
            pids.setdefault(run, set()).add(pid)
        return [(f"{dd}@{fd or 'photo'}@k{k}", fd, dd, k, sorted(set().union(*(pids.get(r, set()) for r in runs))),
                 sorted(runs)) for (fd, dd, k), runs in sorted(out.items(), key=lambda kv: str(kv[0]))]

    def _t_face_scale(self) -> None:
        """Cached per (FACES_DIR, DETR_DIR, DETR_K): the faces of the tablets the runs read that way scored (a photo
        read decodes and segments each photo, so only those). A part that cannot be built (its DETR_DIR or crops gone)
        leaves its runs out, listed (per_run); so is a detr read whose scores could not be read (its tablets are not
        known) and a scored run whose runs row could not be built (whether it read at NSCALE=detr is not known)."""
        from cuneiform import facecrops as FC
        items, keep, runs_of = [], set(), []
        reads = self._detr_reads()
        for part, fd, dd, k, pids, runs in reads:
            keep.add(re.sub(r"[^\w.+-]", "_", part))

            def item(part: str = part, fd: str | None = fd, dd: str = dd, k: float = k,
                     pids: list[str] = pids) -> tuple[str, list[Path], str, Callable, tuple]:
                ddir = under(self.data, dd)
                if not ddir.is_dir():
                    raise FileNotFoundError(f"DETR_DIR {dd} of a scored run resolves to {ddir}, which does not exist")
                jsons = [j for p in pids for j in (ddir / f"{p}_o.json", ddir / f"{p}_r.json")]
                if fd not in (None, ""):
                    prim = [under(self.data, fd) / FC.MANIFEST, *jsons]
                else:
                    prim = [*jsons, *[self.data / "img" / f"{p}.jpg" for p in pids]]
                return (part, prim, hashlib.sha1("\n".join(pids).encode()).hexdigest(), face_scale_rows,
                        (fd, dd, k, str(self.data), pids))
            it = self.per_run(("face_scale",), runs, item)
            if it is not None:
                items.append(it)
                runs_of.append(runs)
        got = self.cached_many(("face_scale",), items, runs=runs_of)
        self._prune("face_scale", keep)
        self._view_parts("face_scale", [g["face_scale"] for g in got if g is not None])
        detr = {r for *_x, runs in reads for r in runs}
        for r, (_kind, why) in sorted(self.unbuilt.get("scores", {}).items()):
            if r in detr:
                self.cannot_build(("face_scale",), [r], f"its scores could not be read, so its tablets are not known "
                                                         f"(scores: {why})")
        for r, (kind, why) in sorted(self.unbuilt.get("runs", {}).items()):
            if kind != "input" and (AR.run_dir(r, self.root) / "summary.json").exists():       # a scored run
                self.cannot_build(("face_scale",), [r], f"its runs row could not be built, so whether it read at "
                                                         f"NSCALE=detr is not known (runs: {why})")

    def _t_scale(self) -> None:
        """Live: every NSCALE=detr run's scored tablets x the faces of its crops (face_scale), with the run's
        DETR_FALLBACK (est: the heuristic's n; else NULL, the line model is not replayed) and NSCALE_MULT. A run left
        out of face_scale is left out here too, listed with face_scale's reason."""
        runs = self.con.execute("SELECT run, config FROM runs WHERE config IS NOT NULL").fetchall()
        rows = []
        for run, cfg in runs:
            env = json.loads(cfg).get("env") or {}
            if env.get("NSCALE") != "detr" or not env.get("DETR_DIR"):
                continue
            rows.append((run, env.get("FACES_DIR") or None, env["DETR_DIR"], float(env.get("DETR_K", "1.0")),
                         env.get("DETR_FALLBACK", "est"), float(env.get("NSCALE_MULT", "1"))))
        rc = pd.DataFrame(rows, columns=["run", "faces_dir", "detr_dir", "detr_k", "fallback", "mult"])
        self.con.register("_rc", rc)
        df = self.con.execute("""
            SELECT s.run, s.pid, f.face, f.detr_n, f.est_n, f.n_boxes, f.crop_h, f.crop_oy, rc.fallback, rc.mult,
                   g.gold_lines, g.rows AS gold_rows, g.cols AS gold_cols, g.space AS gold_space
            FROM scores s JOIN _rc rc ON rc.run = s.run
            JOIN face_scale f ON f.detr_dir = rc.detr_dir AND f.detr_k = rc.detr_k AND f.pid = s.pid
                 AND f.faces_dir IS NOT DISTINCT FROM rc.faces_dir
            LEFT JOIN gold_faces g ON g.pid = s.pid AND g.face = f.face
            ORDER BY s.run, s.pid, f.face""").df()
        self.con.unregister("_rc")

        def n_used(r: dict[str, Any]) -> int | None:
            n = r["detr_n"] if pd.notna(r["detr_n"]) else (
                r["est_n"] if r["fallback"] == "est" and pd.notna(r["est_n"]) else None)
            if n is None:
                return None
            return int(n) if r["mult"] == 1 else max(1, round(int(n) * r["mult"]))      # face_infer.n_for
        df["n_used"] = [n_used(r) for r in df.to_dict("records")] if len(df) else []
        df["scale_kind"] = [("detr" if pd.notna(d) else "heuristic" if fb == "est" else f"fallback {fb}")
                            for d, fb in zip(df["detr_n"], df["fallback"])] if len(df) else []
        df = df.rename(columns={"detr_n": "detr_line_estimate", "mult": "nscale_mult"})
        self._register("scale", df)
        for r, (_kind, why) in sorted(self.unbuilt.get("face_scale", {}).items()):     # their faces are not known
            self.cannot_build(("scale",), [r], f"face_scale: {why}")

    def _t_photos(self) -> None:
        from cuneiform.registry import photo_measures as PS
        # cached per bucket of photos (PHOTO_BUCKETS, by a hash of the pid): one part per photo made a warm query read
        # ~4,000 key files and Parquet files (16 s); a changed photo recomputes its bucket (~60 photos, seconds). A
        # gold or .prov.json file that appears later changes the recorded state (missing -> present), so it is seen.
        buckets: dict[int, list] = {}
        for ph in sorted((self.data / "img").glob("*.jpg")):
            if ph.stem.endswith(("_lineart", "_thumb")):
                continue
            b = int(hashlib.sha1(ph.stem.encode()).hexdigest()[:8], 16) % PHOTO_BUCKETS
            buckets.setdefault(b, []).append(ph)
        items, keep = [], set()
        for b, phs in sorted(buckets.items()):
            args = [(str(ph), str(ph.with_name(ph.name + ".prov.json")), str(self.data / "gold" / f"{ph.stem}.atf"),
                     self.rel(ph)) for ph in phs]
            prim = [*(Path(x) for a in args for x in a[:3]), self._ogsl_file()]   # the gold parse names signs
            keep.add(f"b{b:03d}")
            items.append((f"b{b:03d}", prim, "", photo_rows_many, (args,)))
        got = self.cached_many(("photos",), items)
        self._prune("photos", keep)
        if not got:
            return self._register("photos", pd.DataFrame())
        lst = ", ".join("'" + g["photos"].as_posix().replace("'", "''") + "'" for g in got)
        # the collection: the museum number's prefix (photostats.collection_of, I-222's rule) from the CDLI catalogue
        # snapshot PHOTO_SNAPSHOT; an eBL photo is named by its museum number ("BM.47185")
        df = self.con.execute(f"""SELECT p.* EXCLUDE (museum_no, collection), c.museum_no AS cat_no
            FROM read_parquet([{lst}]) p LEFT JOIN catalogue c ON c.snapshot = ? AND c.pid = p.pid""",
                              [PHOTO_SNAPSHOT]).df()
        cid = df["pid"].str.fullmatch(r"P\d{6}")
        df["museum_no"] = [c if isinstance(c, str) else (None if is_p else p)
                           for c, p, is_p in zip(df["cat_no"], df["pid"], cid)]
        df["collection"] = [PS.collection_of(m) if isinstance(m, str) else None for m in df["museum_no"]]
        self._register("photos", df.drop(columns=["cat_no"]))

    # ---- the runner's jobs (IDEAS I-225) ----------------------------------------------------------------------------
    def _t_jobs(self) -> None:
        from cuneiform.notebook import work_queue as WQ
        exits = sorted((self.root / WQ.RUNS_DIR).glob("*.exit")) + sorted((self.root / WQ.RUNS_DIR).glob("*.log"))
        prim = [self.root / WQ.STATE_FILE, self.root / WQ.QUEUE_FILE, *exits]
        f = self.cached(("jobs",), "all", prim, lambda: ({"jobs": job_rows(self.root)}, []))
        self._view_parts("jobs", [f["jobs"]])

    # ---- the corpus coverage view (IDEAS I-238) ---------------------------------------------------------------------
    def _t_corpus_atf(self) -> None:
        """Every text of each CDLI snapshot's ATF file through atf.parse and the language count (corpusview), cached per
        snapshot in ATF_BUCKETS parts (by a hash of the pid) computed in WORKERS processes: the expensive part of the
        corpus view (a cold build of both snapshots: about a minute in 6 workers)."""
        from cuneiform import corpus as C
        from cuneiform.registry import corpus_texts as CV
        items, keep = [], set()
        for snap, d in sorted(C.SNAPSHOTS.items()):
            f = self.data / d.name / C.ATF_FILE
            if not f.exists():
                raise FileNotFoundError(f"CDLI snapshot {snap!r}: {f} missing (corpus.SNAPSHOTS)")
            for b in range(ATF_BUCKETS):
                part = f"{snap}_b{b:02d}"
                keep.add(part)
                items.append((part, [f, self._ogsl_file()], "", CV.atf_rows, (snap, str(f), b, ATF_BUCKETS)))
        got = self.cached_many(("corpus_atf",), items)
        self._prune("corpus_atf", keep)
        self._view_parts("corpus_atf", [g["corpus_atf"] for g in got])

    def _t_ebl_fragments(self) -> None:
        """Every fragment of the eBL export (EBL_EXPORT pages) and of the fragments fetched since (EBL_DELTA), cached per
        file: id, CDLI number, script period, genre, photo flag, and its ATF through atf.ebl_to_cdli and atf.parse."""
        from cuneiform.registry import corpus_texts as CV
        exp = sorted((self.data / EBL_EXPORT).glob("retrieve_all_*.json"))
        if not exp:
            raise FileNotFoundError(f"{self.data / EBL_EXPORT}/retrieve_all_*.json missing (scripts/data/"
                                    "ebl_retrieve_all.py)")
        delta = self.data / EBL_DELTA
        if not (delta / "SOURCE.json").exists():
            raise FileNotFoundError(f"{delta / 'SOURCE.json'} missing (scripts/studies/mb_gold_census.py fetch-ebl)")
        listed = ODS.EblDeltaSource.read(delta / "SOURCE.json").not_in_export
        files = [*exp, *[delta / f"{i}.json" for i in listed]]
        items, keep = [], set()
        for f in files:
            part = re.sub(r"[^\w.+-]", "_", self.rel(f).removeprefix("data/ext/"))
            keep.add(part)
            items.append((part, [f, self._ogsl_file()], "", CV.ebl_rows, (str(f), self.rel(f))))
        got = self.cached_many(("ebl_fragments",), items)
        self._prune("ebl_fragments", keep)
        self._view_parts("ebl_fragments", [g["ebl_fragments"] for g in got])

    def _t_photo_evidence(self) -> None:
        """One cached part per photoevidence.PHOTO_SOURCES entry; a photo folder's own state (its mtime: a photo added
        or removed) is a source, and so is every .prov.json a prov reader read."""
        from cuneiform.registry import photo_evidence as PE
        files, keep = [], set()
        for name, path, reader, kind, _why in PE.PHOTO_SOURCES:
            p = self.data / path
            if not p.exists():
                raise FileNotFoundError(f"photo source {name}: {p} missing (photoevidence.PHOTO_SOURCES)")
            keep.add(name)
            files.append(self.cached(("photo_evidence",), name, [p], lambda name=name, p=p, reader=reader, kind=kind:
                                     PE.photo_rows(name, str(p), reader, kind))["photo_evidence"])
        self._prune("photo_evidence", keep)
        self._view_parts("photo_evidence", files)

    def _t_line_sets(self) -> None:
        self._per_set("line_sets", "lines_*/index.jsonl", lambda f, name: self.cached(
            ("line_sets",), name, [f], lambda: ({"line_sets": line_set_rows(f, name)}, []))["line_sets"])

    def _t_face_drops(self) -> None:
        """One part per face set's tablet_drops.jsonl (IDEAS I-402), with its backfill meta file when it has one, and
        per merged photo list's merge.json (I-412: the tablets merge_ur3_sources.py refuses, data/train_ur3_d):
        tabletdrops.frame_rows (reasons joined with " | "; source builder | backfill | merge)."""
        found = sorted([*self.data.glob(f"faces_*/{TD.FILE}"), *self.data.glob(f"train_*/{TD.MERGE}")])
        self._prune("face_drops", {f.parent.name for f in found})
        self._view_parts("face_drops", [self.cached(("face_drops",), f.parent.name, [f, *[m for m in (
            f.parent / TD.META,) if m.exists()]], lambda f=f: ({"face_drops": pd.DataFrame(TD.frame_rows(
                f, f.parent.name), columns=_cols("face_drops"))}, []))["face_drops"] for f in found])

    def _t_object_keys(self) -> None:
        """The same-object keys of every record (IDEAS I-297; record_keys): one cached part per CDLI snapshot (its
        catalogue's museum numbers and designations) and one for the eBL fragments (id and museum number), computed
        from the catalogue and ebl_fragments tables; their sources are those tables' files."""
        from cuneiform import corpus as C
        files, keep = [], set()
        for snap, d in sorted(C.SNAPSHOTS.items()):
            csvf = self.data / d.name / C.CAT_FILE
            keep.add(snap)
            files.append(self.cached(("object_keys",), snap, [csvf], lambda snap=snap: ({"object_keys": object_key_rows(
                snap, self.con.execute("SELECT pid, museum_no, designation FROM catalogue WHERE snapshot = ?",
                                       [snap]).df())}, []))["object_keys"])
        exp = sorted((self.data / EBL_EXPORT).glob("retrieve_all_*.json"))
        delta = self.data / EBL_DELTA
        listed = ODS.EblDeltaSource.read(delta / "SOURCE.json").not_in_export
        keep.add("ebl")
        files.append(self.cached(("object_keys",), "ebl", [*exp, delta / "SOURCE.json", *[delta / f"{i}.json" for i in
                                                                                         listed]],
                                 lambda: ({"object_keys": object_key_rows("ebl", self.con.execute(
                                     "SELECT DISTINCT ebl_id AS pid, museum_no, NULL AS designation "
                                     "FROM ebl_fragments").df())}, []))["object_keys"])
        self._prune("object_keys", keep)
        self._view_parts("object_keys", files)

    def _t_corpus(self) -> None:
        """Live: one row per text (corpus_view)."""
        self._register("corpus", corpus_view(cast("Registry", self)))   # Registry derives from this class
