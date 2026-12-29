"""Code cited at a pinned commit (IDEAS I-493): a finding, card, report or run's about.json that cites code which no
longer runs names the commit it existed at, `<commit>:scripts/x/y.py`, and the code is deleted (the owner, 2026-12-05:
code is not kept solely so docs can cite it). `git show <commit>:<path>` prints it. An unpinned citation names live
code: tests/repo/test_docs.py fails on one of a file the reachability check (cuneiform.reachability) calls dead
or the index no longer holds, and on a pin git does not hold."""
from __future__ import annotations

import re

# the job scripts written before IDEAS I-525 count as code too: deleted, they are cited at
# cuneiform.paths.repo_files.JOB_SCRIPTS_AT; studies/ holds the leaf studies (IDEAS I-719)
CODE = r"(?:(?:scripts|studies|src|tools|jobs/specs)/[\w./-]*\w\.(?:py|sh)|jobs/[\w./+-]*\w\.sh)"
# a citation of code, pinned or not; a path after any other `word:` (a URL, a drive) is not one
CITE = re.compile(rf"(?<![\w/.:-])(?:(?P<pin>[0-9a-f]{{7,40}}):)?(?P<path>{CODE})\b")
PINNED = re.compile(r"(?P<pin>[0-9a-f]{7,40}):(?P<path>[\w./-]+)")      # a finding's source at a pinned commit
