"""`python -m cuneiform.portable.torchless SCRIPT [ARG ...]` (or `-m MODULE [ARG ...]`): run a pipeline script as
`python SCRIPT ARG ...` would (a module as `python -m MODULE ARG ...` would), with PyTorch made unimportable (IDEAS
I-546).

The portable read on the ONNX engine runs every step through this (cuneiform.portable.read), so a step that imports
torch (torch itself or any module under it), directly or through a library, stops with ModuleNotFoundError naming it,
even where PyTorch is installed: the ONNX read never falls back to PyTorch unseen, and what runs on a machine with
PyTorch is what runs on a slim install without it, but for a library that probes for torch with
importlib.util.find_spec: here the probe stops too (the finder raises), where a slim install answers "absent" (the
read's steps probe nothing; transformers does on import, which no step makes). A step that spawned a Python child
process would run the child without the block (no step does). The script runs as __main__ with its own folder in place of the
working folder at the head of sys.path and sys.argv [SCRIPT, ARG ...], as Python runs a script."""
from __future__ import annotations

import runpy
import sys
from importlib.abc import MetaPathFinder
from pathlib import Path
from cuneiform.errors import ConfigError, CuneiformError, MissingInputError

BLOCKED = "torch"


class NoTorch(MetaPathFinder):
    """The finder first on sys.meta_path: torch and its submodules are not found."""
    def find_spec(self, name: str, *_: object) -> None:      # (name, path, target): only the name matters
        if name == BLOCKED or name.startswith(BLOCKED + "."):
            raise ModuleNotFoundError(f"No module named {name!r}: the ONNX engine runs without PyTorch (IDEAS I-546; "
                                      "cuneiform.portable.torchless), and this step imported it", name=name)


def block() -> None:
    """Make torch unimportable in this process; one already imported stops (it would be used unseen)."""
    if BLOCKED in sys.modules:
        raise CuneiformError(reason=f"{BLOCKED} is imported already: the ONNX engine's steps run without it")
    if not any(isinstance(f, NoTorch) for f in sys.meta_path):
        sys.meta_path.insert(0, NoTorch())


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if not args or (args[0] == "-m" and len(args) < 2):
        raise ConfigError(reason="usage: python -m cuneiform.portable.torchless SCRIPT [ARG ...] | -m MODULE [ARG ...]")
    if args[0] == "-m":                              # a module of the package, as `python -m MODULE ARG ...` runs it
        block()
        sys.argv = [args[1], *args[2:]]              # run_module puts the module's file in sys.argv[0]
        runpy.run_module(args[1], run_name="__main__", alter_sys=True)
        return
    script = Path(args[0])
    if not script.is_file():
        raise MissingInputError(subject=str(script), reason="no such script", path=str(script))
    block()
    sys.argv = [str(script), *args[1:]]
    sys.path[0] = str(script.resolve().parent)       # -m put the working folder there; a script's own comes first
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
