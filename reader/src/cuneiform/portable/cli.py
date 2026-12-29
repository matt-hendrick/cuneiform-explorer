"""The `cuneiform` command (IDEAS I-335; [project.scripts] in pyproject.toml). Run it from a clone: `uv run cuneiform ...`.

  cuneiform setup  [--from URL] [--period P ...]
  cuneiform setup  --verify
        download a model release (release.json and each period's manifest and files) into the home and check every
        file's SHA-256. URL: --from, else $CUNEIFORM_RELEASE_URL, else the URL the last setup used (the home's
        config.json); none stops. http(s)://, file:// or a local folder. $CUNEIFORM_RELEASE_TOKEN is sent as a bearer
        token to an http(s) host (a private repository). --verify checks the installed files again, downloads nothing.
        A folder holding a release's optional PyTorch pack (pack.json, IDEAS I-586) installs onto the installed
        release it was built with, checked the same way (for --engine torch).
  cuneiform setup  --provisional MODEL_DIR|face_epN.pt --period P --label L
        read P with a provisional checkpoint: a finished epoch of a model still training (a model folder: its latest
        face_ep<N>.pt; never face.pt) in place of the installed release's reader, the release's LM, words, detector
        and settings kept. The install, every run read with it (portable.json) and the viewer say PROVISIONAL, and
        the compare and decide tools refuse its runs (an explicit rule-4 exception, IDEAS I-518). A plain
        `cuneiform setup --period P` puts the release back.
  cuneiform compare RUN_A RUN_B [--runs DIR] [--tablet P ...] [--lines] [--signs]
        two reads of the same tablets compared without gold (cuneiform.portable.compare): signs read alike,
        substituted, read by one only, their confidences and the confident disagreements; aligned by content, never
        by line label. --signs: by sign type and the common differences; --lines: every line side by side.
  cuneiform read   INPUT ... --period P [--name RUN] [--device auto|cpu|cuda] [--threads N] [--no-words]
                   [--engine onnx|torch]
        INPUT: a photo file, a CDLI P-number (P123456) or an eBL museum number (K.7618); the photos are fetched on
        demand into the home's cache. Writes <home>/runs/RUN (default <period>-<date>-<time>): the signs, and the
        words (readings, determinatives, word ends) the period's word model gives them; --no-words: signs only.
        RUN/read.tsv holds every line (tablet, surface, column, line, signs, words, mean and lowest confidence) and
        RUN/read.log what the read printed, with a warning for each face under 200 px. The networks run on the
        release's engine (onnx: onnxruntime on the cpu, no PyTorch; torch), or on --engine's (IDEAS I-546; torch
        needs the release's PyTorch pack installed, I-586). No research guard runs (cuneiform.portable.guards).
  cuneiform export RUN [--runs DIR]
        write RUN/read.tsv (as a read writes it) for a read made before reads wrote it; RUN is a run in the home's
        runs, or DIR's.
  cuneiform viewer [--runs DIR] [--port 8765] [--host 127.0.0.1]
        the lite viewer (Explorer, Review; tools/viewer/server.py --lite) over the home's runs, or DIR's; each face
        is drawn from the source photo (CDLI, eBL) where the run recorded where it cut it. Needs a release installed
        (the sign list).
  cuneiform info   what is installed, the home, and the runs.

Every command takes --home DIR (else $CUNEIFORM_HOME, else ~/.cuneiform) and prints the home it uses."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from cuneiform import ondisk_base as OB, ondisk_portable as OP, runlines as RLN
from cuneiform.processes import timings as TIM

from . import checkpoint as CK, compare as CMP, home as HM, photos as PH, read as RD, release as RL, viewer as VW


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cuneiform", description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", help=f"the home folder (else ${HM.ENV}, else ~/.cuneiform)")
    s = sub.add_parser("setup", parents=[common], help="download and verify a model release")
    s.add_argument("--from", dest="url", help=f"the release URL or folder (else ${RL.URL_ENV}, else the last one)")
    s.add_argument("--period", action="append", help="install only this period (repeatable); default: all")
    s.add_argument("--verify", action="store_true", help="check all installed periods offline, without --from or --period")
    s.add_argument("--provisional", metavar="MODEL_DIR|face_epN.pt", help="read with a finished epoch of a model in "
                   "training (information only; needs --period P and --label)")
    s.add_argument("--label", help="with --provisional: the install's name")
    c = sub.add_parser("compare", parents=[common], help="two reads compared without gold")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--runs", help="a runs folder (default: the home's runs)")
    c.add_argument("--tablet", action="append", help="only this tablet (repeatable)")
    c.add_argument("--lines", action="store_true", help="every line, aligned by content, side by side")
    c.add_argument("--signs", action="store_true", help="by sign type, the common differences, the confident ones")
    r = sub.add_parser("read", parents=[common], help="read photos or CDLI / eBL ids into a run")
    r.add_argument("inputs", nargs="+", help="photo files, CDLI P-numbers or eBL museum numbers")
    r.add_argument("--envelope", metavar="PHOTO", help="local envelope photo for a single --local-only tablet")
    r.add_argument("--local-only", action="store_true", help="require existing photo files and skip catalogue requests")
    r.add_argument("--period", required=True, help="the period's release to read with (ur3, ob, mb, nb, ...)")
    r.add_argument("--name", help="the run's name (default <period>-<date>-<time>)")
    r.add_argument("--device", default="auto", help="auto (cuda when a GPU is there, else cpu), cpu or cuda")
    r.add_argument("--threads", type=int, default=4, help="CPU threads of each step (the detector, the reader)")
    r.add_argument("--engine", choices=[RL.ONNX_ENGINE, RL.TORCH_ENGINE],
                   help="the networks' engine (default: the release's; onnx runs on the cpu without PyTorch)")
    r.add_argument("--no-words", dest="words", action="store_false",
                   help="signs only: skip the word step (readings, determinatives, word ends)")
    x = sub.add_parser("export", parents=[common], help="write a read's read.tsv (one row per line)")
    x.add_argument("run", help="the read's name (a folder in the runs)")
    x.add_argument("--runs", help="a runs folder (default: the home's runs)")
    v = sub.add_parser("viewer", parents=[common], help="the viewer over the runs")
    v.add_argument("--runs", help="a runs folder (default: the home's runs)")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8765)
    sub.add_parser("info", parents=[common], help="what is installed, and the runs")
    return p


def _config(h: HM.Home) -> dict[str, Any]:
    try:
        c = OP.HomeConfig.read_if(h.config)
    except (OB.RecordError, OSError) as exc:
        raise RL.ReleaseError(f"{exc}. Restore {h.config} or use a separate --home folder.") from exc
    return c.as_dict() if c is not None else {}


def _verify(a: argparse.Namespace, h: HM.Home) -> int:
    if a.url is not None or a.period:
        print("Run setup --verify separately. It checks all installed periods and takes no --from or --period.",
              file=sys.stderr)
        return 2
    bad = RL.verify(h.data)
    print("every installed file checks out" if not bad else "\n".join(bad))
    return 0 if not bad else 1


def cmd_setup(a: argparse.Namespace, h: HM.Home) -> int:
    if a.provisional or a.label:
        if not (a.provisional and a.label and a.period and len(a.period) == 1) or a.verify or a.url:
            print("--provisional takes a model folder or face_epN.pt, one --period P and --label L (and nothing to "
                  "download)", file=sys.stderr)
            return 2
        CK.install_provisional(h.make().data, a.period[0], Path(a.provisional), a.label)
        return 0
    if a.verify:
        return _verify(a, h)
    url, how = a.url, "--from"
    if url in (None, "") and os.environ.get(RL.URL_ENV):
        url, how = os.environ[RL.URL_ENV], f"${RL.URL_ENV}"
    config = _config(h)
    if not url and config.get("release_url"):
        url, how = config["release_url"], f"the last setup ({h.config})"
        if "://" not in url and not Path(url).is_absolute():
            raise RL.ReleaseError(f"The saved folder {url} is relative. Give --from again to confirm the release folder.")
    if not url:
        print(f"no release URL: give --from URL (or set ${RL.URL_ENV}); ask the owner for the release's address",
              file=sys.stderr)
        return 2
    if "://" not in url:
        url = str(Path(url).resolve())
    if RL.kind_of(url) == RL.TORCH_PACK:              # the optional PyTorch pack, onto the installed release (I-586)
        print(f"PyTorch pack {url} ({how})")
        RL.install_pack(url, h.make().data, a.period)
        return 0                                       # not remembered: a later plain setup updates the release
    print(f"release {url} ({how})")
    RL.install(url, h.make().data, a.period)
    OP.HomeConfig.write(h.config, {**config, "release_url": url})
    return 0


def cmd_info(a: argparse.Namespace, h: HM.Home) -> int:
    inst = RL.installed_of(h.data)
    print("installed:" if inst["periods"] else "installed: nothing (run `cuneiform setup`)")
    for p, r in inst["periods"].items():
        mf = h.data.joinpath(*r["manifest"].split("/"))
        try:
            manifest = OP.ReleaseManifest.read(mf).as_dict()
            eng = manifest.get("engine", RL.TORCH_ENGINE)
            if (manifest.get("words") or {}).get("sign_only") is True:
                eng += f", {RL.SIGN_ONLY}"
        except (OSError, OB.RecordError) as e:               # info reports; `setup --verify` says what to do
            eng = f"unknown ({type(e).__name__}: run `cuneiform setup --verify`)"
        print(f"  {p}: release {r['version']} from {r['from']} ({r['installed']}), engine {eng}"
              + (", experimental, low coverage" if p == "ed3" else "")
              + (", PyTorch pack installed (--engine torch)" if RL.TORCH_PACK in (r.get("packs") or {}) else "")
              + (f"  PROVISIONAL {r['provisional']['label']}: {r['provisional']['model']} epoch "
                 f"{r['provisional']['epoch']}" if r.get("provisional") else ""))
    runs = sorted(d.name for d in h.runs.iterdir() if d.is_dir() and not d.name.startswith("_")) if h.runs.exists() else []
    print(f"runs in {h.runs}: {', '.join(runs) or 'none'}")
    return 0


def cmd_export(a: argparse.Namespace, h: HM.Home) -> int:
    run = (Path(a.runs) if a.runs else h.runs) / a.run
    if not run.is_dir():
        raise FileNotFoundError(f"no read {a.run} in {run.parent}")
    print(f"wrote {RLN.write_tsv(run, ref=h.data / 'ref')}")
    return 0


def cmd_viewer(a: argparse.Namespace, h: HM.Home) -> int:
    if not (h.data / RL.SIGN_LIST).is_file():       # the viewer compares signs through the sign list a release installs
        raise FileNotFoundError(f"{h.data / RL.SIGN_LIST} missing: the viewer needs the sign list a release installs; "
                                "run `cuneiform setup` first")
    return VW.serve(h.make(), a.runs, a.host, a.port)


def cmd_compare(a: argparse.Namespace, h: HM.Home) -> int:
    runs = Path(a.runs) if a.runs else h.runs
    print(CMP.report(CMP.find_run(a.run_a, runs), CMP.find_run(a.run_b, runs), a.tablet, a.lines, a.signs))
    return 0


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    # a command over 1 s, into logs/timings.jsonl (IDEAS I-526); a download, a reading and a server take long by design
    TIM.time_command("cuneiform", [a.cmd or ""], long=("setup", "read", "viewer"))
    try:
        h = HM.resolve(a.home)
    except ValueError as e:                            # a home inside the research checkout
        print(f"stopped: {e}", file=sys.stderr)
        return 1
    print(f"home {h.root} ({h.how})")
    try:
        if a.cmd == "setup":
            return cmd_setup(a, h)
        if a.cmd == "read":
            if a.period == "ed3":
                print("Experimental Early Dynastic III reader. Even a long draft can miss most lines. "
                      "Check the photograph before drawing conclusions about missing text.", file=sys.stderr)
            RD.read(h.make(), a.inputs, a.period, a.name,
                    RD.ReadOptions(a.device, a.threads, a.words, a.engine, local_only=a.local_only, envelope=a.envelope))
            return 0
        return {"viewer": cmd_viewer, "export": cmd_export, "compare": cmd_compare}.get(a.cmd, cmd_info)(a, h)
    except (RL.ReleaseError, PH.FetchError, RD.ReadError, RLN.LinesError, CMP.CompareError, FileNotFoundError) as e:
        print(f"stopped: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
