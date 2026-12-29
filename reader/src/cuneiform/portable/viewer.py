"""`cuneiform viewer`: the lite viewer (tools/viewer/server.py --lite, IDEAS I-333) over the portable home (I-335).

The viewer reads its data root, runs and corrections from the environment (tools/viewer/viewer_core.py: the data
root, CUNEIFORM_RUNS, CUNEIFORM_CORRECTIONS), so the portable viewer is the research viewer's lite path with the home's
folders: runs from <home>/runs or --runs, Review corrections into <home>/corrections, gold where the home holds it.
Lite: the Explorer and Review only; no registry is built or read, so it starts at once.

Images: a portable read cuts each face live from the photo (cuneiform.portable.read, LIVE_CROP=v1), and face_infer
records in every prediction where it cut each face ("crops": the photo's size and each face's region). The lite viewer
draws that region of the source photo itself (CDLI /dl/photo/<P>.jpg, eBL's fragment photo: the URL in the photo's
provenance record, or the URL rule of cuneiform.provenance for an id), so runs shared without their photos still show
their faces and sign positions; a photo the collaborator read from a file has no source URL and is shown from the
home's photo cache (data/img)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cuneiform import atf as A

from .home import Home


def run_details(folder: Path, *, installed: bool, home_runs: bool) -> dict[str, object]:
    """Read the completion record on each listing. A read can finish after its predictions first appear."""
    from cuneiform import ondisk_portable as OP, predstore, provisional
    from cuneiform.runlines import FILE

    marker = folder / "portable.json"
    if not installed:
        return {"portable": marker.is_file(), "provisional": provisional.label(folder)}
    details: dict[str, object] = {"portable": marker.is_file(), "provisional": None}
    try:
        record = OP.PortableRead.read_if(marker)
    except (OSError, ValueError):
        return dict(details, read_issue="Cannot read portable.json.")
    if record is None:
        # An explicit --runs directory may hold ordinary prediction folders.
        if home_runs:
            details["read_issue"] = "No completion record. This read may still be running or have stopped."
        return details
    if record.provisional is not None:
        details["provisional"] = provisional.describe(record.provisional)
    ids = [item.get("id") for item in record.inputs]
    if record.run != folder.name or not ids or not all(isinstance(i, str) and i.strip() for i in ids):
        details["read_issue"] = "Check the run name and input IDs in portable.json."
    elif len(ids) != len(set(ids)) or set(ids) != set(predstore.pids(folder)):
        details["read_issue"] = "The saved predictions and input IDs do not match."
    model, version = record.release.get("model"), record.release.get("version")
    if not all(isinstance(s, str) and s.strip() for s in (record.period, model, version)):
        return dict(details, read_issue="The period, model or release is missing from portable.json.")
    details.update(period=record.period, model=model, release=version)
    if "read_issue" not in details and not (folder / FILE).is_file():
        details["read_issue"] = f"No {FILE} export found."
    return details


def unrecorded_words(folder: Path) -> dict[str, object]:
    """Without portable.json only a saved words file establishes whether words are available."""
    has = (folder / "words.json").is_file()
    return {"has": has, "model": None, "period": None, "how": None, "record_model": None, "current": None,
            "command": None, "why": None if has else "No words saved for this run"}


def server_path() -> Path:
    from cuneiform.paths import data_root as dataroot
    p = dataroot.REPO / "tools" / "viewer" / "server.py"
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing: run `uv run cuneiform viewer` inside a clone of the repository")
    return p


def viewer_env(home: Home, runs: Path | None = None) -> dict[str, str]:
    env: dict[str, str] = {**os.environ, **home.env(), "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": "-1"}
    # The server's checkout default writes beside its code, invalidating the verified source ZIP.
    env["VIEWER_CACHE"] = env.get("VIEWER_CACHE") or str(home.root / "viewer-cache")
    if runs is not None:
        if not Path(runs).is_dir():
            raise FileNotFoundError(f"--runs {runs}: not a directory")
        env["CUNEIFORM_RUNS"] = str(Path(runs).resolve())
    return env


def viewer_args(host: str, port: int) -> list[str]:
    """server.py's command line: the lite viewer (Explorer and Review, remote crops)."""
    return ["--host", host, "--port", str(port), "--lite"]


def serve(home: Home, runs: Path | None, host: str, port: int) -> int:
    """Run the viewer in this process (so stopping `cuneiform viewer` stops the server too): the environment first,
    since viewer_core reads it at import, then server.main with its own command line."""
    os.environ.update(viewer_env(home, runs))
    from cuneiform import rootswitch
    rootswitch.use_data_root()          # a module that took the data root at import now takes the home's
    srv = server_path()
    sys.path.insert(0, str(srv.parent))
    import server  # noqa: PLC0415  (tools/viewer/server.py, importable only once its folder is on the path)
    sys.argv = [str(srv), *viewer_args(host, port)]
    return server.main() or 0


def parser_of(words: dict[str, Any] | None) -> str | None:
    if words is None:
        return None
    binding = words["record"].get("reader_parse")
    return str(binding["version"]) if binding is not None else None


def word_display(words: dict[str, Any] | None, run_dir: Path) -> tuple[str | None, str | None]:
    """Return (the word parser, the read's period) for displaying a run's recorded words. The period is read only
    for v7 words, where word_abstention.numeral_rule uses it."""
    from cuneiform.runwords import read_period
    parser = parser_of(words)
    return parser, read_period(run_dir) if parser == "v7" else None


def recorded_line_words(lines: list[dict[str, Any]] | None, idx: int, signs: list[A.Sign],
                        parser: str | None = None, period: str | None = None) -> list[dict[str, Any]] | None:
    """Line IDX's recorded words in line_words' form, or None (no record, or a record that does not cover the line's
    signs: a pred.json rewritten after add_words)."""
    from cuneiform import atf as A
    if lines is None or idx >= len(lines):
        return None
    ws = lines[idx]["words"]
    if sum(len(w["k"]) for w in ws) != len(signs):
        return None
    marked: frozenset[int] = frozenset()
    if parser is not None and signs:
        from cuneiform.runlines import display_words
        from cuneiform.word_abstention import NumeralDisplayError
        try:
            texts, tokens, marked = display_words([s.sign for s in signs], ws, parser, period)
        except NumeralDisplayError:
            raise
        except ValueError:
            # Incomplete reads can have a word record before the edition has passed readback.
            return None
    else:
        texts, tokens = [w["w"] for w in ws], []
    out = []
    for w, text in zip(ws, texts, strict=True):
        ps = []
        for sep, raw, det, k in w["parts"]:
            v = raw
            if tokens:
                v = tokens[k][1:-1] if det else tokens[k]  # modelWord renders determinatives itself
                if k in marked:
                    v += "?"
            ps.append({"sep": sep, "t": v, "tu": A.to_unicode(v), "det": det, "k": k})
        out.append({"w": text, "k": w["k"], "parts": ps, "ok": None})
    return out
