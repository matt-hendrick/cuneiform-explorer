"""The research guards in a portable read: off, by one switch (IDEAS I-586, owner 2026-12-12).

A research read stops when the model's lineage trained on a frozen tablet or is not known (evalsets.lineage_problem)
and when the sign LM holds a tablet's text (evalsets.lm_read_problem); it records the frozen set it reads
(records.config_set_code), takes the edge read's period from that set (edges.read_period) and records the set-apart
pairs (setapart.config). All of it protects the scores. Nothing a portable read writes is scored, so there it protects
nothing, and it stopped a collaborator reading a frozen val or test tablet with "the model's lineage is not fully
known". A release no longer ships the frozen lists these read.

The switch: `cuneiform read` (cuneiform.portable.read) sets PORTABLE_READ=1 in the environment of every step it starts,
and face_infer.py asks research_guards() whether to run them. It honours the switch only in a portable home, a data
root that holds a release's installed.json (no research data root does): anywhere else PORTABLE_READ stops the read, so
a research read never loses a guard to a stray variable. Unset, every guard runs (the research default). A run read
with the switch records it in config.json ("portable_read"), and the tools that pair, pool or score tablets refuse it
(refused)."""
from __future__ import annotations

from pathlib import Path

from cuneiform import ondisk as OD
from cuneiform.errors import ConfigError, GuardError

ENV = "PORTABLE_READ"
REASON = ("a portable read (cuneiform read, IDEAS I-586): nothing it writes is scored, so the research guards (lineage, "
          "LM, frozen set code, set-apart record) are off")
CONFIG_KEY = "portable_read"            # config.json: the reason, in a run read without the guards


def research_guards(flag: bool | None, data_root: Path | None = None) -> bool:
    """Whether a read runs the research guards: True unless FLAG (PORTABLE_READ, read through feature_flags.get) is
    set, and then only in a portable home (is_portable_home of DATA_ROOT, the data root's resolver's when None); set
    anywhere else it stops."""
    if flag is not True:
        return True
    from cuneiform.paths import data_root as DR
    if data_root is None:
        data_root = DR.data_dir()
    if not DR.is_portable_home(data_root):
        raise ConfigError(reason=f"{ENV}=1 turns the research guards off, and only `cuneiform read` sets it, in a "
                                 f"portable home; {data_root} holds no releases/installed.json, so this is a research "
                                 f"read: unset {ENV}", setting=ENV)   # outside a portable home: a research read keeps its guards
    return False


def refused(run_dir: Path, what: str) -> Path:
    """RUN_DIR, or a stop when its config.json records a read without the research guards (CONFIG_KEY): WHAT (a tool
    that pairs, pools or scores tablets) never takes one."""
    cfg = Path(run_dir) / "config.json"              # a portable read writes portable.json: a research run costs a stat
    if (Path(run_dir) / "portable.json").is_file() and cfg.is_file() and \
            OD.RunConfig.read(cfg).as_dict().get(CONFIG_KEY):
        raise GuardError(reason=f"{Path(run_dir).name} is a portable read, made without the research guards: {what} "
                                "refuses it (nothing a portable read writes is scored)", guard="portable")
    return Path(run_dir)
