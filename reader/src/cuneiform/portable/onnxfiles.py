"""The ONNX files a portable release ships (IDEAS I-546), split from cuneiform.portable.release by purpose: each
export checked against the weights the release carries (onnx_file), and against the export folder's gate (1) record
(onnx_gate.py raw's gate.json: onnx_gate, gated), which ships beside them; onnx_entries assembles one period's.
release.build calls onnx_entries when given an export folder."""
from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path


class ReleaseError(Exception):
    """An ONNX file the release must not ship; cuneiform.portable.release.build raises it as its own ReleaseError."""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def onnx_file(path: Path, network: str, sha1: str) -> dict[str, Any]:
    """The export record a manifest keeps of the ONNX file PATH (network, its SHA-1, the source weights' name and
    SHA-1, the exporter versions), after checking it holds NETWORK exported from weights of SHA-1 SHA1 (else
    ReleaseError: the release would read with other weights than it names) and that each input's last dimension is
    dynamic (an exporter that fixed the example's size, F-0217, would read every other size wrongly or not at all)."""
    from cuneiform import engines as EN
    try:
        EN.check_export_traces(path)
        sess = EN.session(path, EN.CPU())
        m = EN.check_source(sess, path, network, sha1)
    except EN.EngineError as e:
        raise ReleaseError(f"ONNX file of the release: {e}") from None
    fixed = [f"{i.name} {i.shape}" for i in sess.get_inputs() if not isinstance(i.shape[-1], str)]
    if fixed:
        raise ReleaseError(f"ONNX file of the release: {path} has a fixed input size ({', '.join(fixed)}): export "
                           "it with dynamic sizes (onnx_gate.py export)")
    return {"network": network, "file": path.name, "sha1": EN.sha1_file(path), "source": m[EN.SOURCE_KEY],
            "source_sha1": m[EN.SOURCE_SHA1_KEY], "exporter": m.get(EN.EXPORTER_KEY)}


GATE = "gate.json"           # onnx_gate.py raw's record in the export folder (gate (1), IDEAS I-546)
GATED = ("detector", "reader", "words")          # the networks gate (1) compares (onnx_gate.py raw's verdict keys)


def onnx_gate(onnx: Path) -> dict[str, Any]:
    """The export folder ONNX's gate record (onnx_gate.py raw: "files" {path under ONNX: {"network", "sha1"}} and
    "verdict" {network: {"pass", ...}}); a folder with none stops: a release ships no ONNX file the gate did not
    compare with PyTorch."""
    import json
    f = onnx / GATE
    if not f.is_file():
        raise ReleaseError(f"{f} missing: run `scripts/release/onnx_gate.py raw --out {onnx}` on these exports first "
                           "(gate (1): each ONNX file against PyTorch)")
    g = json.loads(f.read_text(encoding="utf-8"))
    if not all(isinstance(g.get(k), dict) for k in ("files", "verdict", "tolerance")) or not g.get("commit"):
        raise ReleaseError(f"{f}: no files, verdict, tolerance or commit: run onnx_gate.py raw again")
    import subprocess
    from cuneiform.paths import data_root as DR
    if subprocess.run(["git", "merge-base", "--is-ancestor", str(g["commit"]), "HEAD"], cwd=DR.REPO,
                      capture_output=True, check=False).returncode != 0:
        raise ReleaseError(f"{f}: gate (1) ran at commit {g['commit']}, not in this checkout's history: run "
                           "onnx_gate.py raw again from this checkout")
    return g


def gated(gate: dict[str, Any], onnx: Path, path: Path, net: str, sha1: str) -> None:
    """Stops unless GATE (onnx_gate) compared the file PATH (under ONNX, of SHA-1 SHA1) as network NET and NET
    passed."""
    rel = path.relative_to(onnx).as_posix()
    e = gate["files"].get(rel)
    if e is None or e.get("sha1") != sha1 or e.get("network") != net:
        got = "not named" if e is None else f"named as {e.get('network')} SHA-1 {str(e.get('sha1'))[:10]}"
        raise ReleaseError(f"{path} ({net}, SHA-1 {sha1[:10]}): {got} in {onnx / GATE}: run onnx_gate.py raw on "
                           "these exports again")
    if (gate["verdict"].get(net) or {}).get("pass") is not True:
        raise ReleaseError(f"{onnx / GATE}: the {net} failed gate (1) ({gate['verdict'].get(net)}): no release "
                           "ships it")


def onnx_entries(onnx: Path, base: str, model: Path, words: Path | None, stage: Path
                 ) -> tuple[list[tuple[Path, str]], dict[str, str], dict[str, Any]]:
    """The ONNX files of one period (BASE: releases/<version>/<period>) from ONNX (onnx_gate.py export's folder:
    detector/detr173.onnx, reader/<model>.onnx, words/<period>/<stem>.onnx) as ((file, install path) pairs, the
    manifest's paths, its "onnx" record):
    each checked against the weights the release carries (MODEL's face.pt, WORDS the staged slim word model, the
    pinned detector checkpoint) and against the folder's gate record (onnx_gate, gated), which ships beside them.
    A backoff word model (not a .pt) has no network, so no ONNX file."""
    from cuneiform import detr_hf as H, detr_inputs as DI, engines as EN, reading as Rd, unread
    from cuneiform.reader import face_onnx as FO
    release, period = base.rsplit("/", 1)
    det, rd = onnx / "detector" / "detr173.onnx", onnx / "reader" / f"{model.name}.onnx"
    rec = {"detector": onnx_file(det, H.NETWORK, DI.CKPT_SHA1),
           "reader": onnx_file(rd, FO.NETWORK, EN.sha1_file(model / "face.pt"))}
    rec["reader"]["weights_vocab_sha1"] = unread.reader_sha1(model)
    paths = {"onnx_detector": f"{release}/common/onnx/{det.name}", "onnx_reader": f"{base}/onnx/{rd.name}"}
    srcs = {"onnx_detector": det, "onnx_reader": rd}
    if words is not None and words.suffix == ".pt":                          # a tagger (a backoff model, .pkl, is no network)
        srcs["onnx_words"] = wd = onnx / "words" / period / f"{words.stem}.onnx"
        rec["words"] = onnx_file(wd, Rd.TAGGER_NETWORK, EN.sha1_file(words))
        paths["onnx_words"] = f"{base}/words/{wd.name}"
    gate = onnx_gate(onnx)
    for net in GATED:
        if net in rec:
            gated(gate, onnx, srcs[f"onnx_{net}"], net, str(rec[net]["sha1"]))
    # The raw gate also contains per-input results naming validation crops.
    import json
    gf = stage / GATE
    summary = {k: gate[k] for k in ("files", "verdict", "commit", "tolerance")}
    gf.write_bytes(json.dumps(summary, sort_keys=True, allow_nan=False).encode())
    rec["gate"] = {"file": GATE, "sha256": sha256_file(gf), "commit": gate["commit"],
                   "pass": {n: True for n in GATED if n in rec}}
    return [(f, paths[k]) for k, f in srcs.items()] + [(gf, f"{release}/common/onnx/{GATE}")], paths, rec
