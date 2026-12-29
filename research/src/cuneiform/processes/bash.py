"""The bash that job scripts run under: the one rule for finding it (IDEAS I-449 merged the job library's own finder
into this one).

On Windows that is Git Bash. `shutil.which("bash")` can return WSL's launcher instead
(`%windir%\\System32\\bash.exe`, or a WindowsApps stub), depending on how the shell that started Python set PATH, and
a bare "bash" under subprocess (CreateProcess) finds System32's before PATH; WSL's bash runs commands inside Linux,
where the Windows `python` and `uv` do not exist (exit 127; 2026-12-01 it also started WSL, and the WSL route's release step stopped the
I-079 test reads). Every script, job and test that starts bash asks this module, so none of them picks WSL's bash
silently. What a miss does is the caller's choice, explicit in which function it calls:
  git_bash()          None on a miss: the caller skips or reports (tests, run_tests.py, runner.py)
  require_git_bash()  a miss stops (rule 4), naming WSL's bash when that is what PATH has (a job's bash steps)
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from cuneiform.errors import MissingInputError


def is_wsl_launcher(path: str) -> bool:
    """True for WSL's bash launchers on Windows (System32 or a WindowsApps alias)."""
    low = path.replace("/", "\\").lower()
    return os.name == "nt" and ("\\windows\\system32\\" in low or "\\windowsapps\\" in low)


def git_bash() -> str | None:
    """Git Bash's bash.exe on Windows (found beside git.exe, then on PATH if it is not WSL's launcher); elsewhere the
    PATH's bash. None when there is none: the caller decides whether that stops or skips."""
    if os.name == "nt":
        git = shutil.which("git")
        if git:
            for up in Path(git).resolve().parents:        # git.exe sits in Git\cmd or Git\mingw64\bin
                cand = up / "bin" / "bash.exe"
                if cand.is_file() and (up / "usr" / "bin").is_dir():   # the Git for Windows root
                    return str(cand)
        b = shutil.which("bash")
        return b if b and not is_wsl_launcher(b) else None
    return shutil.which("bash")


def require_git_bash() -> str:
    """git_bash(), and a miss stops (rule 4): for a job's bash steps, which cannot run without it."""
    b = git_bash()
    if b is not None:
        return b
    on_path = shutil.which("bash")
    if on_path and is_wsl_launcher(on_path):
        raise MissingInputError(reason=f"bash on PATH is WSL's ({on_path}) and no Git Bash beside git: install Git for "
                                       "Windows or put Git Bash's usr/bin first on PATH")
    raise MissingInputError(reason="no bash (Git Bash) beside git or on PATH: a job's bash steps cannot run")
