"""Write a read as ATF editions (IDEAS I-239; cuneiform.edition): for every tablet of runs/<RUN>, <OUT>/<id>.atf (C-ATF
a specialist opens in CDLI, Oracc or eBL tools: readings, '?' on doubtful signs, the edition's line numbering, unread
surfaces and rows marked '$ (... not read)' (IDEAS I-240: object types and seals from the CDLI catalogue, or
from OBJECT_TYPES' file in a portable read), a provenance header), <OUT>/signs.tsv (one row per sign: confidence, calibrated P(right), '?' or not), and
<OUT>/atf.json (what was written, from what, and the doubt rule). Every file is read back with cuneiform.atf before
it is kept: one that does not read back as written stops the run.
The words are the run's words.json (python -m cuneiform.word_layer); a run without them, or whose words no longer cover
its lines' signs, stops with the command that adds them.
The doubt rule ('?' on the lowest 20% of signs by confidence, FINDINGS §65), one of:
  --doubt-from RUN2   fitted on RUN2, a scored read by the same reader model (other tablets; the reads of record of
                      the period's val set are the usual choice); a read by another model stops
  --doubt FILE        a doubt rule written before (an atf.json's "doubt", or a file holding it)
  --no-doubt REASON   no '?' at all, the reason in every header
OUT: default runs/<RUN>/atf/.
--portable-release VERSION MODEL labels a portable read's header with its release and reader; --public (a public model
version's release, I-753) also leaves out the commits, this script's path and the finding the doubt rule cites (in the
header and in atf.json's rule), and writes every '#' line in plain words (cuneiform.edition_public, as the release
does, I-710): a line that still names a research term stops the run. The lines read are untouched. Its atf.json
names the run by the header's public label, and a string in it naming a research term stops the run before it is
written. The '$' lines of unread sides quote the catalogue's object types and seals as they are.
usage: python -m cuneiform.edition_write RUN (--doubt-from RUN2 | --doubt FILE | --no-doubt REASON) [--runs DIR] [--out DIR]"""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any, NamedTuple

from cuneiform.errors import CheckFailedError, ConfigError, CuneiformError, MissingInputError, StaleArtifactError
from cuneiform import edition as ED, predstore as PS, provenance as PROV, runs as RU, runwords as RW
from cuneiform import atf as A, edition_public as EP, recipebehaviour as RB, unread as UR
from cuneiform import ondisk as OD, ondisk_portable as OP, ondisk_reads as ORD
from cuneiform.paths import code_state as CS, data_root as DR, repo_files as AR
from cuneiform.paths.data_root import REPO as HERE
from cuneiform.rootswitch import use_data_root

SIDECAR_FIELDS = ("id", "surface", "column", "line", "sign", "name", "reading", "conf", "p_right", "doubt")
SCRIPT = "src/cuneiform/edition_write.py"


def photo_line(pid: str) -> str:
    """The header's photo line: the photo's source, URL, SHA-1 and credit from its provenance record (cuneiform.
    provenance), or that no record of it is on this machine."""
    p = DR.data_dir() / "img" / f"{pid}.jpg"
    rec = PROV.get(p) if p.exists() else None
    if rec is None:
        return f"no record of the photo on this machine (data/img/{pid}.jpg)"
    url = rec.get("image_url") or rec.get("page_url") or f"data/img/{pid}.jpg"
    sha = f", SHA-1 {rec['sha1'][:10]}" if rec.get("sha1") else ""
    return f"{url}{sha}; {PROV.credit_line(rec)}"


def doubt_from_run(run: str, model_sha1: str, runs: Path | None) -> ED.Doubt:
    """The doubt rule fitted on every scored sign of RUN, a read by the reader whose SHA-1 is MODEL_SHA1."""
    cfg = OD.RunConfig.read(RU.run_dir(run, runs) / "config.json").as_dict()
    if cfg.get("model_sha1") != model_sha1:
        raise StaleArtifactError(reason=f"{run} was read by {cfg.get('model')} ({str(cfg.get('model_sha1'))[:10]}), "
                                        f"not the reader of this run ({model_sha1[:10]}): its confidences mean "
                                        "something else", ids=(run,))
    return ED.run_doubt(run, runs)


def doubt_from_file(path: Path, model_sha1: str) -> ED.Doubt:
    """The doubt rule in PATH (an atf.json, or a file holding its "doubt"); one fitted on another reader's read stops,
    as does a file with no rule (an edition that marked no doubt)."""
    x = OP.DoubtFile.read(path).doubt
    if x is None:
        raise ConfigError(subject=str(path), reason="no doubt rule (its edition marked no doubt): give --no-doubt "
                                                    "REASON instead", setting="--doubt")
    d = ED.Doubt.from_dict(x)
    if d.reader_sha1 != model_sha1:
        raise StaleArtifactError(subject=str(path), reason="its doubt rule was fitted on a read by reader "
                                                           f"{d.reader_sha1[:10]}, not this run's ({model_sha1[:10]}): "
                                                           "its confidences mean something else", path=str(path))
    return d


class PortableRelease(NamedTuple):
    """A portable read's release (--portable-release VERSION MODEL): PUBLIC, a public model version's (--public)."""
    version: str
    model: str
    public: bool = False


def portable_header(cfg: dict[str, Any], words: dict[str, Any], written: str, doubt: ED.Doubt | None,
                    release: PortableRelease | None) -> ED.Header:
    """Shareable labels for a portable ATF. Keep the original paths and calibration records in the run.

    The verified manifest supplies the release and model names before portable.json exists. Older
    portable runs can also be exported without those labels, using the recorded reader hashes.
    """
    version, model, public = release or PortableRelease("", "portable reader")
    period = (cfg.get("env") or {}).get("READ_PERIOD")
    run = f"portable release {PureWindowsPath(version).name}" if version else "portable read"
    if period:
        run += f" ({period})"
    reader = PureWindowsPath(model).name
    shown: dict[str, Any] = dict(cfg, model=reader if cfg.get("model") else None)
    if lm := cfg.get("lm"):
        shown["lm"] = dict(lm, path=PureWindowsPath(lm.get("path") or "unrecorded").name)
    labels = dict(words, model=PureWindowsPath(words["model"]).name)
    rule = replace(doubt, fitted_on="the calibration sample") if doubt is not None else None
    note = ED.doubt_text(rule, "no verified calibration supplied for this read", cite=not public)
    header = ED.run_header(shown, f"OCR transcription, {run}", labels, written, note)
    if public:                  # named by the reader and its release; no commit of the code that read or wrote it
        header = replace(header, run=f"{reader}, {run}, read {cfg.get('written') or 'at a time not recorded'}")
    # A versioned header carries its own parser line. Keep the original wording on historical reads.
    parser = f"; ATF parser {A.GOLD_PARSE}" if header.gold_parse is None else ""
    witness = f"{header.decode}; decode_witness {RB.decode_witness_of(cfg)}"
    header = replace(header, decode=(public_decode(shown) if public else witness) + parser)
    if digest := cfg.get("weights_vocab_sha1"):
        header = replace(header, reader=f"{header.reader}, weights and vocabulary SHA-1 {digest}")
    return header


def public_decode(cfg: dict[str, Any]) -> str:
    """A public model version's decode line: CFG's decoding and scale in plain words (edition_public.decode), the sign
    model (its file name, SHA-1 and weights) and the decoder's version."""
    out = [EP.decode(cfg)]
    if isinstance(lm := cfg.get("lm"), dict) and lm:
        out.append(f"sign sequence model {lm.get('path')} (SHA-1 {str(lm.get('sha1'))[:10]}), weight "
                   f"{lm.get('alpha')}, sign bonus {lm.get('beta')}, blank penalty {lm.get('blank')}")
    return "; ".join([*out, f"decoder version {RB.decode_witness_of(cfg)}"])


def plain_edition(w: ED.Written, where: str) -> ED.Written:
    """A public model version's edition W with its '#' lines in plain words (edition_public.atf, as the release's,
    I-710): a line that still names a research term stops, naming WHERE. The lines read are unchanged."""
    return replace(w, atf=EP.atf(w.atf, where, ()))


def _display_input(pred: dict[str, Any], raw: list[dict[str, Any]], parse: tuple[str | None, str | None],
                   source_info: tuple[str, str | None], *, portable: bool) -> tuple[str, list[dict[str, Any]]]:
    """PARSE: (the word parser, the read's period; word_abstention.numeral_rule uses the period)."""
    parser, period = parse
    catalogue, kind = source_info
    if not portable:
        return catalogue, raw
    source = ("the CDLI object type (seals unknown)" if kind is not None else
              "available evidence only (object type and seals unknown)")
    if parser == "v7":
        from cuneiform.word_abstention import display_tablet
        return source, display_tablet(pred, raw, period)
    return source, raw


def write_run(run_dir: Path, out: Path, doubt: ED.Doubt | None, why_none: str | None,
              *, portable_release: PortableRelease | None = None) -> dict[str, Any]:
    """RUN_DIR's editions into OUT (the module doc); returns atf.json's record."""
    cfg = OD.RunConfig.read(run_dir / "config.json").as_dict()
    words = RW.words_file(run_dir)
    if words is None:
        raise MissingInputError(reason=f"{run_dir.name} has no words.json: add the words first (python -m "
                                       "cuneiform.word_layer)", path=str(run_dir / "words.json"), ids=(run_dir.name,))
    pids = sorted(PS.pids(run_dir))
    preds = PS.preds(run_dir, only=pids)
    commit = CS.commit(HERE)
    record = words.get("record", {})
    version = ED.writer_version(ED.word_parser(record))
    release = portable_release.version if portable_release is not None and portable_release.public else None
    public = release is not None                 # a public model version's read: no script path or commit (I-753)
    written = (f"{time.strftime('%Y-%m-%d')}, writer {version}" if public else
               f"{time.strftime('%Y-%m-%d')}, {SCRIPT} at commit {commit}, writer {version}")
    facts, catalogue = UR.from_catalogue(pids)
    try:
        note = ED.doubt_text(doubt, why_none)
        portable = bool(cfg.get("portable_read"))
        if portable_release is not None and not portable:
            raise ValueError("--portable-release requires a recorded portable read")
        if portable:
            header = portable_header(cfg, words, written, doubt, portable_release)
        else:
            header = ED.run_header(cfg, run_dir.name, words, written, note)
    except ValueError as e:
        raise CuneiformError(reason=str(e)) from None
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    n_lines = n_doubt = n_marks = 0
    for pid in pids:
        if pid not in words["tablets"]:
            raise StaleArtifactError(subject=run_dir.name, reason=f"words.json has no words for {pid}: add the words "
                                                                 "again", path=str(run_dir / "words.json"), ids=(pid,))
        try:
            source, lines = _display_input(preds[pid], words["tablets"][pid],
                                           (header.gold_parse, RW.config_period(cfg)),
                                           (catalogue, facts[pid][0]), portable=portable)
            w = ED.tablet_atf(pid, preds[pid], lines,
                              replace(header, photo=photo_line(pid),
                                      unread=EP.UNREAD.format(catalogue=source) if public else ED.unread_text(source),
                                      catalogue=UR.surfaces(preds[pid], *facts[pid])), doubt)
        except ValueError as e:
            raise CuneiformError(subject=run_dir.name, reason=str(e)) from None
        w = plain_edition(w, f"{run_dir.name} {pid}") if public else w
        bad = ED.round_trip(w.atf, preds[pid], lines, gold_parse=header.gold_parse)
        if bad:
            raise CheckFailedError(subject=f"{run_dir.name} {pid}", reason=f"the edition does not read back as "
                                                                        f"written: {bad[:3]}", check="read-back",
                                   ids=(pid,))
        (out / f"{pid}.atf").write_text(w.atf, encoding="utf-8", newline="\n")
        rows += w.signs
        n_lines += w.lines
        n_doubt += w.doubtful
        n_marks += w.markers
    with open(out / "signs.tsv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, SIDECAR_FIELDS, delimiter="\t", lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    rec = {"writer": "cuneiform.edition", "version": version, "run": header.run if public else run_dir.name,
           "tablets": len(pids),
           "lines": n_lines, "signs": len(rows), "doubtful": n_doubt, "rows_not_read": n_marks,
           "catalogue": public_catalogue(catalogue) if public else catalogue,
           "doubt": public_rule(doubt) if public else (doubt.as_dict() if doubt else None), "no_doubt": why_none,
           "words": {"model": PureWindowsPath(words["model"]).name if public else words["model"],
                     "model_sha1": words["model_sha1"]},
           **({"reader_parse": record["reader_parse"]} if header.gold_parse is not None else {}),
           **({"release": release} if release is not None else
              {"script": SCRIPT, "commit": commit}),
           "written": time.strftime("%Y-%m-%d %H:%M")}
    ORD.EditionRecord.write(out / "atf.json", public_record(rec, run_dir.name) if public else rec)
    return rec


def public_record(rec: dict[str, Any], where: str) -> dict[str, Any]:
    """A public model version's atf.json record REC, every string in it checked (edition_public.record, I-710): one
    naming a research term stops before the record is written. Its run is the header's public label."""
    EP.record(rec, where)
    return rec


def public_catalogue(catalogue: str) -> str:
    """A public model version's atf.json record of where the object types came from: an object-types file by its
    name only (an edition is shared; the reader's local folders stay with them)."""
    import os

    from cuneiform import objecttypes as OT
    f = os.environ.get(OT.TYPES_ENV)
    return catalogue.replace(Path(f).as_posix(), Path(f).name) if f is not None and f != "" else catalogue


def public_rule(doubt: ED.Doubt | None) -> dict[str, Any] | None:
    """A public model version's atf.json record of the doubt rule: fitted on "the calibration sample" (as its header
    says), without the finding it comes from."""
    if doubt is None:
        return None
    return {k: v for k, v in replace(doubt, fitted_on="the calibration sample").as_dict().items() if k != "finding"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--doubt-from", metavar="RUN2")
    g.add_argument("--doubt", type=Path, metavar="FILE")
    g.add_argument("--no-doubt", metavar="REASON")
    ap.add_argument("--runs", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--portable-release", nargs=2, metavar=("VERSION", "MODEL"),
                    help="public release and reader labels from the portable manifest")
    ap.add_argument("--public", action="store_true",
                    help="a public model version's release: no commits, script path or finding in the header")
    a = ap.parse_args()
    if a.public and a.portable_release is None:
        ap.error("--public labels a portable release's read: it needs --portable-release")
    use_data_root()
    runs = a.runs or AR.runs_root(HERE)
    run_dir = AR.run_dir(a.run, runs=runs)
    if PS.layout(run_dir) is None:
        raise MissingInputError(reason=f"{run_dir} has no prediction", path=str(run_dir))
    sha = OD.RunConfig.read(run_dir / "config.json").as_dict().get("model_sha1") or ""
    if a.doubt_from:
        doubt = doubt_from_run(a.doubt_from, sha, runs)
    else:
        doubt = doubt_from_file(a.doubt, sha) if a.doubt else None
    out = a.out or run_dir / "atf"
    release = PortableRelease(*a.portable_release, public=a.public) if a.portable_release else None
    rec = write_run(run_dir, out, doubt, a.no_doubt, portable_release=release)
    print(f"{a.run}: {rec['tablets']} tablets, {rec['lines']} lines, {rec['signs']} signs ({rec['doubtful']} marked "
          f"'?') -> {out}")


if __name__ == "__main__":
    main()
