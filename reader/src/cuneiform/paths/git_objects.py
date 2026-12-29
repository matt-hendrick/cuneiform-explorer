"""Objects of a git repository read in one process (IDEAS I-618): objects(names) runs one `git cat-file --batch` for
any number of `<commit>` / `<commit>:<path>` names (the work queue's job check ran ~8 git processes per nb.py command
before); blob(o) is the text of one when it is a file. Stdlib only."""
from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def objects(root: Path, names: list[str], git_dir: str = "") -> list[tuple[str, str] | None]:
    """(type, content) of each object NAME in ROOT's git (GIT_DIR, when given, instead), None for one it lacks or when
    git itself fails; content as text with LF line ends."""
    where = ["--git-dir", git_dir] if git_dir else ["-C", str(root)]
    r = subprocess.run(["git", *where, "cat-file", "--batch"], input="".join(f"{n}\n" for n in names).encode("utf-8"),
                       capture_output=True, timeout=60, check=False)
    out: list[tuple[str, str] | None] = []
    data, pos = (b"", 0) if r.returncode else (r.stdout, 0)
    for _ in names:
        nl = data.find(b"\n", pos)
        head = data[pos:nl].split(b" ") if nl >= 0 else []
        pos = nl + 1
        if len(head) == 3 and head[2].isdigit():
            size = int(head[2])
            out.append((head[1].decode(), data[pos:pos + size].decode("utf-8", "replace").replace("\r\n", "\n")))
            pos += size + 1
        else:                                       # "<name> missing" / "ambiguous", or git itself failed
            out.append(None)
    return out


def blob(o: tuple[str, str] | None) -> str | None:
    """The text of object O (objects) when it is a file, else None."""
    return o[1] if o is not None and o[0] == "blob" else None
