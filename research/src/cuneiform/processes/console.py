"""The console's text streams (IDEAS I-416): what a command-line script sets before it prints.

A Windows console's code page (cp1252) cannot encode tablet text (Š, ḫ), σ, × or arrows: a script that prints them
writes UTF-8 instead. One helper for every script: `sys.stdout.reconfigure` is typed on io.TextIOWrapper, not on the
TextIO that sys.stdout is declared as, so each script's own call was a type error (40 of them)."""
from __future__ import annotations

import io
import sys


def utf8(*, stderr: bool = False) -> None:
    """sys.stdout (and sys.stderr with STDERR) reconfigured to write UTF-8. A stream that is not a text wrapper (a
    replacement without reconfigure) stops with TypeError (rule 4: never print in the console's code page instead)."""
    for s in (sys.stdout, sys.stderr) if stderr else (sys.stdout,):
        if not isinstance(s, io.TextIOWrapper):
            raise TypeError(f"{s!r}: not a text stream that can be reconfigured to UTF-8")
        s.reconfigure(encoding="utf-8")
