"""What a model took from its init, where an unfinished model stands, and what a job compared it with: the parts of
the registry's models and comparisons tables (cuneiform.registry.database) added on 2026-12-02 for I-081's mp-face-20, a
ConvNeXt trunk that took only the heads of ur3-face-00, still training between its gates, whose job compared it with
mp-face-00 at an epoch gate (the viewer's Training page had drawn it as ur3-face-00's heir, with ur3-face-00 as its
control and a recipe diff full of "unknown").

  init_carries / carried_label   what an init gave a model: all, heads, widened or trunk (models "init_carries")
  model_state                    a model with no meta.json yet: its state.pt's records (cuneiform.statept) and what
                                 its training log says of its init and of how it stopped ("unfinished")
  comparison                     one job-log line as a comparison: a traced reg.py diff, a traced epoch gate, or the
                                 job library's curve_vs plan line (the comparisons table's kinds)
  diff_unfinished / late_field / diff_result   reg.py diff's provisional form when a model is unfinished
"""
from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Protocol

import pandas as pd

from cuneiform import evalsets as E
from cuneiform import ondisk_files as ODF
from cuneiform import statept as SP

if TYPE_CHECKING:
    from pathlib import Path

# train_face.py's lines on what an init gave the model and how a run stopped or resumed (the last of each wins; a
# resume clears a stop)
LOG_EVENTS = {"heads_from": re.compile(r"^encoder \S+: heads from (\S+), trunk not loaded from it"),
              "trunk_from": re.compile(r"^encoder \S+: trunk from (\S+?)(?: \(SHA-256 checked\))?; left at init"),
              "widened": re.compile(r"^FACE_INIT_WIDEN: (\S+)"),
              "stopped": re.compile(r"^STOP_AFTER=\d+: stopped after epoch (\d+) of (\d+)"),
              "resumed": re.compile(r"^resumed after epoch (\d+)")}
# a traced reg.py diff: `+ uv run python scripts/docs/reg.py diff CONTROL ARM --allow a,b` (I-305); only the
# interpreter before it (a traced `echo '... reg.py diff A B'` is no comparison)
_PRE = r"^\++ (?:env (?:(?:-u \S+|[A-Z_][A-Z0-9_]*=\S*) )*)?(?:uv run )?(?:python3? )?(?:-u )?"
DIFF_TRACE = re.compile(_PRE + r"(?:scripts/docs/)?reg\.py diff '?([^\s'-][^\s']*)'? '?([^\s'-][^\s']*)'?(.*)$")
# a traced epoch gate: `+ uv run python -m cuneiform.epoch_gate data/models/CONTROL data/models/ARM ... --json F`
# (the job library's Gate, cuneiform.jobs.trunk), or before I-665 its script `scripts/recog/epoch_gate.py ...`
GATE_TRACE = re.compile(_PRE + r"(?:(?:scripts/recog/)?epoch_gate\.py|-m cuneiform\.epoch_gate) "
                        r"'?(?:\S*/)?([^\s'/]+)'? '?(?:\S*/)?([^\s'/]+)'?(.*)$")
# the job library's plan line for a model's curve_vs (cuneiform.jobs.trunk preflight: "MODEL: compared with CONTROL
# (curve_vs: ...)"), said before training starts
CURVE_VS = re.compile(r"^([\w.-]+): compared with ([\w.-]+) \(curve_vs\b")


def comparison(line: str) -> tuple | None:
    """(control, arm, allow, kind, detail) of a job-log line that compares two models, else None. kind diff: a traced
    `reg.py diff CONTROL ARM` (xtrace prints the expanded arguments), allow its --allow list (None: none); gate: a
    traced `epoch_gate.py CONTROL ARM`, detail its --json verdict file; curve_vs: the job library's plan line."""
    if m := DIFF_TRACE.match(line):
        a = re.search(r"--allow[= ]'?([^\s']+)", m.group(3))
        return m.group(1), m.group(2), a.group(1) if a else None, "diff", None
    if m := GATE_TRACE.match(line):
        j = re.search(r"--json[= ]'?([^\s']+)", m.group(3))
        return m.group(1), m.group(2), None, "gate", j.group(1) if j else None
    if m := CURVE_VS.match(line):
        return m.group(2), m.group(1), None, "curve_vs", None
    return None


def log_events(log: Path) -> dict:
    """The last of each LOG_EVENTS line of a training log: heads_from (the face init a new trunk took only the heads
    of), trunk_from (that trunk's weights), widened, stopped ((epoch, of) of a STOP_AFTER stop not followed by a
    resume), resumed (the epoch)."""
    ev: dict = {}
    if not log.exists():
        return ev
    with open(log, encoding="utf-8", errors="replace") as f:
        for ln in f:
            for k, rx in LOG_EVENTS.items():
                if m := rx.match(ln):
                    ev[k] = m.groups() if k == "stopped" else m.group(1)
                    if k == "resumed":
                        ev.pop("stopped", None)
    return ev


def init_carries(kind: str, init_kind: str | None, encs: tuple[str | None, str | None], widened: bool,
                 heads_logged: bool) -> str | None:
    """What a model's init gave it (models "init_carries"):
      all      the whole model: a face model fine-tuned from a face model of its encoder, a line CRNN from a line CRNN
      heads    the heads (BiLSTMs, fc) and vocabulary only: a face init of another encoder (train_face.py: "new trunk:
               continue the heads only", logged "heads from ..., trunk not loaded from it"); the trunk starts from
               encoder_init (a pretrained file, or random)
      widened  the whole model widened into a wider architecture (FACE_INIT_WIDEN=1, I-085): the init's function,
               the new channels zeroed
      trunk    the CNN trunk only: a face model from a line CRNN (crnn_init); its heads start fresh
    None: no init (from scratch), or a merge. encs: (the model's encoder, the init's); one not recorded is the
    default cnn (arch.json is written since I-081; a model without one has the cnn trunk: facectc.model_encoder)."""
    if init_kind == "crnn_init":
        return "trunk" if kind == "face" else "all"
    if init_kind != "face_init":
        return None
    if heads_logged or (encs[0] or "cnn") != (encs[1] or "cnn"):
        return "heads"
    return "widened" if widened else "all"


def _missing(v: object) -> bool:
    return v is None or v == "" or (not isinstance(v, str) and bool(pd.isna(v)))


def encoder_label(enc_init: object) -> str | None:
    """A trunk's starting weights in words: a listed external weight file's own description up to its first
    parenthesis (evalsets.EXTERNAL_WEIGHTS: "ConvNeXt-T pretrained on ImageNet-22k classification"), "random
    initialisation" for ENCODER_INIT=none, else the path as recorded; None when not recorded."""
    if _missing(enc_init):
        return None
    if enc_init == "none":
        return "random initialisation"
    k = E.external_weight(str(enc_init))
    return f"{E.EXTERNAL_WEIGHTS[k].split(' (', 1)[0]} ({k})" if k else str(enc_init)


def carried_label(carries: object, init: object, encoder_init: object) -> str | None:
    """What an init gave a model, in words (models init_carries; the Training page and reg.py lineage)."""
    if _missing(carries):
        return None
    src = str(init).removeprefix("data/models/")
    return {"all": f"the whole model of {src}",
            "heads": f"the heads (BiLSTMs, fc) and vocabulary of {src} only; its encoder from "
                     f"{encoder_label(encoder_init) or 'an unrecorded start'}",
            "widened": f"the whole model of {src}, widened into a wider architecture (FACE_INIT_WIDEN)",
            "trunk": f"the CNN trunk of the line model {src} only; fresh heads"}[str(carries)]


def model_state(md: Path, meta: dict, log: Path) -> dict:
    """What the registry reads beyond meta.json for a model dir: "st", its state.pt's records when it has no meta.json
    yet (cuneiform.statept; empty otherwise), "err" when that state.pt cannot be read, and "events", its training
    log's LOG_EVENTS."""
    st, err = {}, None
    if not meta and (md / "state.pt").exists():
        try:
            st = SP.read(md / "state.pt")
        except SP.StateError as e:                     # said in "unfinished", never guessed
            err = str(e)
    return {"st": st, "err": err, "events": log_events(log)}


class _Rows(Protocol):          # a Registry, or the viewer's reader of one
    def rows(self, query: str, params: list | None = None) -> list[tuple]: ...


def gave_of(reg: _Rows, model: str) -> str | None:
    """What MODEL's init gave it, in words (carried_label of its models row), from a registry (rows())."""
    r = reg.rows("SELECT init_carries, init, encoder_init FROM models WHERE model = ?", [model])
    return carried_label(*r[0]) if r else None


def state_lineage(ms: dict, name: str) -> dict | None:
    """An unfinished model's lineage: its state.pt's record (source "state.pt"), else None (meta.json's is read)."""
    lin = ms["st"].get("lineage")
    return {**lin, "model": name, "source": "state.pt"} if lin else None


def state_blank_init(ms: dict) -> str | None:
    """An unfinished model's blank_init rule as its state.pt records it (meta.json copies it at the end), else None."""
    b = ms["st"].get("blank_init")
    return b.get("rule") if isinstance(b, dict) else None


def unfinished_note(md: Path, meta: dict, ms: dict, epochs: int | None) -> str | None:
    """None for a finished model (meta.json); else where it stands: its state.pt's epoch and best val SER, a STOP_AFTER
    stop at a gate (its training log: the last stop not followed by a resume), or why neither is known."""
    st, stop = ms["st"], ms["events"].get("stopped")
    if meta:
        return None
    if ms["err"]:
        return f"no meta.json yet; state.pt unreadable ({ms['err']})"
    if not st:
        return "no meta.json and no state.pt: not trained, or stopped before its first epoch ended"
    best = f", best val SER so far {st['best']:.4f}" if isinstance(st.get("best"), float) else ""
    how = (f"stopped after epoch {stop[0]} of {stop[1]} by STOP_AFTER (a gate's stop): a rerun resumes it"
           if stop else "no STOP_AFTER stop in its training log: still training, or killed (a rerun resumes it)")
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime((md / "state.pt").stat().st_mtime))
    return (f"no meta.json yet: state.pt after epoch {st.get('ep')}{f' of {epochs}' if epochs else ''} "
            f"(written {when}){best}; {how}")


def init_encoder(md: Path, init: object, init_kind: str | None) -> tuple[Path | None, str | None]:
    """(the face init's arch.json, its encoder: "cnn" when it has none) for a face_init, else (None, None)."""
    if init_kind != "face_init" or " | " in str(init):
        return None, None
    f = md.parent / str(init).removeprefix("data/models/") / "arch.json"
    return f, ODF.ModelArch.of(f.parent).get("encoder", "cnn")


def diff_unfinished(models: dict[str, dict]) -> dict[str, str]:
    """{model: its "unfinished" note} of the models of a reg.py diff that have no meta.json yet."""
    return {m: u for m, r in models.items() if isinstance(u := r.get("unfinished"), str)}


def diff_notes(unf: dict[str, str]) -> list[str]:
    return [f"  !  {m} is unfinished: {u}. What train_face.py records at the end (n_train, the kept epoch, meta.json's "
            "recipe) is not recorded yet" for m, u in unf.items()]


def one_side(f: str, a: tuple[str, object], b: tuple[str, object], unf: dict[str, str]) -> str:
    """reg.py diff's line for a field recorded on one side only ((model, value) each): "not recorded yet" when the
    other model is unfinished (it records the field at its end), else the side whose record is unknown."""
    (ma, va), (mb, vb) = a, b
    late = next((m for m, v in ((ma, va), (mb, vb)) if v is None and m in unf), None)
    if late:
        return (f"  .. {f}: {va if va is not None else 'not recorded yet'} -> "
                f"{vb if vb is not None else 'not recorded yet'}   ({late} unfinished: not compared)")
    return (f"  ?  {f}: {va if va is not None else 'unknown'} -> {vb if vb is not None else 'unknown'}"
            "   (recorded on one side only: not failed)")


def diff_result(fail: bool, unf: dict[str, str]) -> tuple[str, int]:
    """reg.py diff's RESULT line and status: PROVISIONAL (status 1 whatever else holds) when a model is unfinished."""
    res = "DIFFERENT beyond the allowed fields" if fail else "same recipe up to the allowed fields"
    if unf:
        return f"RESULT: PROVISIONAL ({', '.join(unf)} unfinished): " + (res if fail else res + " so far"), 1
    return "RESULT: " + res, int(fail)
