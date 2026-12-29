"""The run context of a job (IDEAS I-285): the checkout every command runs in, the mode, the environment, the log,
and the record of what was (or would be) run.

Modes:
  run       the job: every command runs (cwd = the checkout), a failed check stops it (Stop, rule 4)
  rehearse  no training, no read, nothing written into runs/, data/models/ or the records: the checks run against
            stand-ins (the base model for each model to train, each set's read of record for each new read) and every
            check that would stop is collected (`stops`); differences a stand-in has by being a stand-in are listed
            apart (`standins`) and never counted
  plan      nothing runs: the commands the job would issue, in order, assuming every step succeeds (the plan diff
            against a bash job, scripts/jobs/plan_diff.py)
Commands are written to the log as bash xtrace lines (`+ env A=1 uv run python scripts/...`), as the bash jobs' logs
hold them, so the registry's traces table (registry.trace_rows) reads a library job's training commands too."""
from __future__ import annotations

import copy
import os
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING, TextIO
from dataclasses import dataclass, field
from pathlib import Path

from cuneiform.processes.bash import require_git_bash
from cuneiform.paths.data_root import REPO

MODES = ("run", "rehearse", "plan")
# variables the scripts read that a job never inherits from the shell it was started from (rule 4: no setting
# arrives silently): every recipe variable (a retired one is left to reach feature_flags.check_retired), every job switch of the bash jobs' `unset` lines, face_infer's inputs.
CLEARED = ("LINEAGE_UNKNOWN_OK", "LM_UNRECORDED", "SIGMA_SEED", "EXCLUDE", "ALLOW_SUBSET", "ALLOW_DETR_DIFF",
           "ALLOW_GOLD_PARSE_DIFF", "GOLD_PARSE", "COLUMNS", "EDGES", "NEAR_COPIES", "LM_SAME_OBJECT", "SAME_OBJECT",
           "EXCLUDE_PIDS",
           "EXCLUDE_FACES", "TRAIN_FRAC", "VAL_FROM", "KEEP_EPOCHS", "FACE_ARCH", "ENCODER", "PERIODS", "LR_SCALE",
           "BLANK_INIT", "KEEP", "TRAIN_SEED", "CHANNELS_LAST", "LONG_BANDS", "PIN_MEMORY", "CACHE_RELEASE",
           "ONE_SYNC", "FUSED_ADAMW", "LM_PATH", "LM_ALPHA", "LM_BETA", "LM_BLANK", "NSCALE", "DETR_K", "FACES_DIR",
           "DETR_DIR", "LIVE_CROP", "RESUME", "EQUIV", "VAL_SPLIT_FROM", "MAX_CELLS", "SWAP_CHECK", "LINEAGE_APART",
           "PERIOD_REPLAY", "PERIOD_BALANCE", "INPUTS_ONLY", "RECIPE_REDETECT_DEVICE", "MASKING", "AUGMENT", "LINE_CUT", "FACE_BANDS", "TRAIN_STRICT", "CR_CTC", "BATCH_SHAPE",
           "ENCODER_INIT", "PRE_TEST2", "PRE_CARVE", "PRE_SEAL", "PRODUCTION", "STOP_AFTER", "PROFILE_STEPS", "COLLAPSE_GUARD", "CTC_PRIOR", "DCTC",
           "SCALE_BLANK", "CUDNN_BENCHMARK", "PIPELINE_LEGACY", "VIEW_FILTER", "ENVELOPE", "ENVELOPE_DIR",
           "ENVELOPE_DETR_DIR", "EDGES_DIR", "EDGE_SCALE", "READ_PERIOD", "INPUT", "CTC_SHORTCUT", "OBJECT_TYPES",
           "WILDCARD_CTC", "INTERMEDIATE_CTC", "MOMENTUM_PL", "FACE_INIT_WIDEN", "CNN_CKPT", "ENCODER_SIZE",
           "LOGP_CACHE", "LOGP_CACHE_DEVICE")   # every train_face.py RECIPE_ENV variable among them (tests/recog/test_masking.py)
# shell bookkeeping a bash stub sees change (plan_diff ignores it on both sides)
SHELL_NOISE = frozenset({"SHLVL", "_", "PWD", "OLDPWD", "SHELLOPTS", "BASHOPTS", "PATH", "PS4", "BASH_ENV",
                         "BASH_XTRACEFD", "VIRTUAL_ENV"})

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Any


class Stop(Exception):
    """A check failed or an input is missing: the job stops here (rule 4)."""


@dataclass
class _Done:
    """A finished stand-in for a background process (Ctx.spawn under a test runner)."""
    rc: int

    def wait(self) -> int:
        return self.rc

    def poll(self) -> int:
        return self.rc


@dataclass
class Cmd:
    """One command as issued: the argv after `uv run python` (or bash), and its environment against the parent's."""
    argv: tuple[str, ...]
    env: tuple[str, ...]        # sorted "VAR=value" / "-u VAR" against the process that started the job
    ran: bool

    def key(self) -> str:
        return " ".join(self.argv) + ("   || " + " ".join(self.env) if self.env else "")


@dataclass
class Ctx:
    root: Path                  # the checkout: cwd of every command, its runs/, logs/ and data/
    job: str                    # the job's name (jobs/<job>.sh, logs/<job>.log)
    mode: str
    exports: dict[str, str] = field(default_factory=dict)   # job-level exports (PYTHONIOENCODING, CDLI_SNAPSHOT ...)
    out: TextIO | None = None    # None: sys.stdout (__post_init__)
    stops: list[str] = field(default_factory=list)
    standins: list[str] = field(default_factory=list)
    cmds: list[Cmd] = field(default_factory=list)
    python: tuple[str, ...] = ("uv", "run", "python")
    runner: Callable[[list[str], dict[str, str], Path, bool], tuple[int, str]] | None = None   # tests: (argv, env,
    #                             cwd, capture) -> (returncode, stdout)
    slow: bool = True           # rehearse: run the slow diagnostics (the wrong-tablet control) on the stand-ins
    preflight_only: bool = False   # rehearse up to the first GPU step only (the trunk flow's --preflight)
    role_epochs: dict[str, int] = field(default_factory=dict)   # Train.match_steps (I-355): {role: epochs} computed
    #                                                             by the job
    pinned_recipe: dict[str, Any] | None = field(default=None, repr=False)   # recipe(): a finished job's, read once

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode {self.mode!r}: {', '.join(MODES)}")
        self.root = Path(self.root)
        self.out = self.out or sys.stdout
        # VIRTUAL_ENV: `uv run` in the checkout finds its own .venv (another checkout's would only be warned about)
        base = {k: v for k, v in os.environ.items() if k not in CLEARED and k != "VIRTUAL_ENV"}
        base.update(self.exports)
        self.base_env = base

    # ---- output ---------------------------------------------------------------------------------------------------
    def say(self, msg: str = "") -> None:
        print(msg, file=self.out, flush=True)

    def recipe(self) -> dict[str, Any]:
        """The recipe this job plans against: the code's (it travels with the code, so a worktree plans on its own;
        since I-506 every flow reads it here, three read --checkout's file before). A finished job's plan (its
        verdict logs/<job>.verdict.json records the commit it ran at) keeps the settings it ran with: the recipe of
        that commit (recipefile.at_commit, IDEAS I-506), so its plan does not stop when the recipe moves. A rehearsal
        or a run is of today's recipe; a verdict without its commit (written before the field) plans with today's,
        and says so."""
        from cuneiform import recipefile as RF
        from cuneiform.ondisk import JobVerdict
        v = JobVerdict.read_if(self.root / "logs" / f"{self.job}.verdict.json") if self.mode == "plan" else None
        if v is None:
            return RF.load(REPO)
        commit = v.commit or (v.code_state or {}).get("commit")
        if not commit:
            self.say(f"{self.job} has finished, but its verdict records no commit: planned with today's recipe")
            return RF.load(REPO)
        if self.pinned_recipe is None:
            self.say(f"{self.job} has finished: planned with the recipe it ran with (commit {commit[:10]}, its verdict)")
            self.pinned_recipe = RF.at_commit(commit, REPO)
        return copy.deepcopy(self.pinned_recipe)

    def head(self, msg: str) -> None:
        self.say(f"\n---- {msg} " + "-" * max(4, 110 - len(msg)))

    @property
    def live(self) -> bool:
        return self.mode == "run"

    def stop(self, msg: str) -> None:
        """A failed check: run mode stops (Stop); rehearse and plan collect it and go on."""
        if self.live:
            raise Stop(msg)
        self.stops.append(msg)
        self.say(f"WOULD STOP: {msg}")

    def bench_file(self, rel: str, why: str) -> bool:
        """REL exists in the checkout. A benchmark file the code's own checkout adds (a branch's new list, rehearsed or
        planned against the main checkout before the merge: I-404's exclusion lists, I-421's pool) is a stand-in
        there: listed, not counted; a run stops (trunkchecks.exclude_file's rule, for any required file)."""
        from cuneiform.paths import repo_files as AR
        if self.path(rel).exists():
            return True
        lib = REPO
        own = AR.resolve(lib / rel, lib)
        if self.mode == "run" or not str(rel).replace("\\", "/").startswith("benchmark/") or not own.is_file():
            self.check(False, f"{rel} missing: {why}")
            return False
        self.standin(f"{rel} is not in {self.root} yet (this code's checkout adds it: {own}): {why}")
        return True

    def bench_read(self, rel: str) -> Path:
        """Where to read a benchmark file bench_file accepted: the checkout's, else (a rehearsal or plan against a
        checkout that lacks it) the code's own checkout's stand-in; a run reads the checkout's only."""
        from cuneiform.paths import repo_files as AR
        p = self.path(rel)
        if p.exists() or self.mode == "run":
            return p
        return AR.resolve(REPO / rel, REPO)

    def code_grep(self, rel: str, pat: str, why: str) -> bool:
        """The checkout's file REL matches the regex PAT (a Requirement's grep); a match only in the code's own
        checkout (a branch's code, rehearsed or planned against the main checkout before the merge) is a stand-in."""
        import re

        def hit(p: Path) -> bool:
            return p.is_file() and re.search(pat, p.read_text(encoding="utf-8", errors="replace"), re.M) is not None
        if hit(self.path(rel)):
            return True
        if self.mode != "run" and hit(REPO / rel):
            self.standin(f"{rel} does not match {pat!r} in {self.root} yet (this code's checkout does): {why}")
            return True
        return self.check(False, f"{rel} does not match {pat!r}: {why}")

    def standin(self, msg: str) -> None:
        """A difference a stand-in has by being one (rehearse): listed, never counted."""
        self.standins.append(msg)
        self.say(f"  ~ stand-in: {msg}")

    def check(self, ok: bool, msg: str) -> bool:  # noqa: FBT001 (an assertion: the condition is its subject)
        if not ok:
            self.stop(msg)
        return ok

    # ---- paths ----------------------------------------------------------------------------------------------------
    def path(self, rel: str | Path) -> Path:
        """A repo path by its stable name, where it sits now (cuneiform.paths.repo_files.resolve: a benchmark file in its
        folder, IDEAS I-287; a run in runs/record/, runs/active/ or runs/archive/<yyyy-mm>/, IDEAS I-369; a job's data
        file in jobs/data/, I-525)."""
        from cuneiform.paths import repo_files as AR
        return AR.resolve(self.root / rel, self.root)

    def runs(self) -> Path:
        """The checkout's runs root (to pass as runs_dir: the callee finds each run below it by name)."""
        from cuneiform.paths import repo_files as AR
        return AR.runs_root(self.root)

    def run_dir(self, name: str) -> Path:
        """A run of the checkout by its name, wherever it sits; a new run's folder is runs/active/<name>."""
        from cuneiform.paths import repo_files as AR
        return AR.run_dir(name, self.root)

    def models(self) -> Path:
        return self.root / "data" / "models"

    # ---- commands -------------------------------------------------------------------------------------------------
    def child_env(self, env: Mapping[str, object] | None = None, unset: tuple[str, ...] = ()) -> dict[str, str]:
        e = dict(self.base_env)
        for k in unset:
            e.pop(k, None)
        e.update({k: str(v) for k, v in (env or {}).items()})
        return e

    def env_delta(self, child: dict[str, str]) -> tuple[str, ...]:
        """The child's environment against this process's (what a bash stub sees changed): sorted."""
        out = []
        for k in sorted(set(child) | set(os.environ)):
            if k in SHELL_NOISE:
                continue
            a, b = os.environ.get(k), child.get(k)
            if a != b:
                out.append(f"-u {k}" if b is None else f"{k}={b}")
        return tuple(out)

    def run(self, argv: list[str], env: Mapping[str, object] | None = None, unset: tuple[str, ...] = (), *,
            writes: str | None = None, capture: bool = False, log: Path | None = None, check: bool = True,
            bash: bool = False, what: str | None = None) -> tuple[int | None, str]:
        """Issue one command (`uv run python ARGV`, or `bash ARGV` with bash=True) with cwd = the checkout.
        ENV / UNSET: the step's own settings on top of the job's. Plan mode records it only; rehearse mode records a
        command that WRITES (training, a read, a report into runs/) without running it, and runs the rest. Returns
        (exit code or None when not run, captured stdout). A non-zero exit stops (check) unless the caller asked."""
        child = self.child_env(env, unset)
        exe = (require_git_bash(),) if bash else self.python
        shown = (["env", *[x for k in unset for x in ("-u", k)], *[f"{k}={v}" for k, v in (env or {}).items()]]
                 if env or unset else []) + list(exe) + list(argv)
        will_run = self.mode == "run" or (self.mode == "rehearse" and writes is None)
        self.cmds.append(Cmd(tuple(argv) if not bash else ("bash", *argv), self.env_delta(child), will_run))
        self.say("+ " + " ".join(shlex.quote(x) if " " in x or not x else x for x in shown))   # xtrace form
        if log:
            self.say(f"  (output appended to {log.relative_to(self.root).as_posix() if log.is_relative_to(self.root) else log})")
        if not will_run:
            if self.mode == "rehearse":
                self.say(f"  (rehearsal: not run: {writes})")
            return None, ""
        if self.runner is not None:
            rc, text = self.runner(list(exe) + list(argv), child, self.root, capture)
        else:
            self.stream().flush()
            if log is not None:
                log.parent.mkdir(parents=True, exist_ok=True)
                with open(log, "a", encoding="utf-8") as f:
                    rc = subprocess.run(list(exe) + list(argv), cwd=self.root, env=child, stdout=f,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
                text = ""
            elif capture:
                r = subprocess.run(list(exe) + list(argv), cwd=self.root, env=child, capture_output=True,
                                   stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace", check=False)
                rc, text = r.returncode, r.stdout + (r.stderr or "")
            else:
                rc = subprocess.run(list(exe) + list(argv), cwd=self.root, env=child, stdout=self._fd(),
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
                text = ""
        if capture and text:
            self.say(text.rstrip("\n"))
        if rc and check:
            self.stop(f"{what or ' '.join(argv[:2])} exited {rc}")
        return rc, text

    def spawn(self, argv: list[str], out: Path, env: Mapping[str, object] | None = None, *,
              what: str | None = None) -> subprocess.Popen[bytes] | _Done | None:  # noqa: ARG002 (I-736: the label is dropped; fix after v1 selection)
        """Issue one command in the background (`uv run python ARGV`, cwd = the checkout, stdout and stderr to OUT):
        recorded as run() records it; only run mode starts it (returns the Popen, else None). The trunk flow's
        wrong-tablet controls run so beside the next reads, as the bash jobs' pj_mm did."""
        child = self.child_env(env)
        shown = (["env", *[f"{k}={v}" for k, v in (env or {}).items()]] if env else []) + list(self.python) + list(argv)
        self.cmds.append(Cmd(tuple(argv), self.env_delta(child), self.mode == "run"))
        self.say("+ " + " ".join(shlex.quote(x) if " " in x or not x else x for x in shown) + " &")
        if self.mode != "run":
            return None
        out.parent.mkdir(parents=True, exist_ok=True)
        if self.runner is not None:                       # tests: run now, hand back its exit status
            rc, text = self.runner(list(self.python) + list(argv), child, self.root, True)
            out.write_text(text, encoding="utf-8")
            return _Done(rc)
        with open(out, "w", encoding="utf-8") as f:
            return subprocess.Popen(list(self.python) + list(argv), cwd=self.root, env=child, stdout=f,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def stream(self) -> TextIO:
        """Where the job's output goes: OUT, or sys.stdout as __post_init__ set it."""
        if self.out is None:
            raise RuntimeError("Ctx.out is unset: __post_init__ sets it")
        return self.out

    def _fd(self) -> TextIO | None:
        try:
            self.stream().fileno()
            return self.stream()
        except (AttributeError, OSError, ValueError):
            return None
