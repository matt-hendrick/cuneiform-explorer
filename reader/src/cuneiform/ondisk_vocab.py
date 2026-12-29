"""A model's vocab.json as a typed record (IDEAS I-418, round 9): VocabFile, its one reader and one writer (a JSON
list of the class tokens; cuneiform.reader.vocab.Vocab reads and writes it through them). A missing file stops with
MissingInputError, one that is not JSON or not a list of strings with ConfigError (errors.py, IDEAS I-588). Checked
against every vocab.json on disk when written (202: they read equal and rewrite byte for byte). Its own module: the
registry's models table reads it (registry.schema CODE_OF), so only a change here rebuilds that table."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import TypeAdapter, ValidationError

from .errors import ConfigError, MissingInputError
from .ondisk_base import RecordError
from .paths import job_output as JO

if TYPE_CHECKING:
    from collections.abc import Iterable


# ---- vocab.json ------------------------------------------------------------------------------------------------------
_TOKENS = TypeAdapter(list[str])


class VocabFile:
    """A model's vocab.json: its class tokens in order, a JSON list of strings (without <blank> and <unk>, which the
    reader puts first: cuneiform.reader.vocab.Vocab). Written as json.dump wrote it: one line, ASCII, no newline."""
    NAME: ClassVar[str] = "vocab.json"

    @classmethod
    def check(cls, data: Any, where: str = "") -> list[str]:
        """DATA as the tokens (a list of strings), else RecordError naming WHERE."""
        try:
            return _TOKENS.validate_python(data, strict=True)
        except ValidationError as e:
            errs = "\n".join(f"  {'.'.join(str(x) for x in err['loc']) or '(top)'}: {err['msg']} "
                             f"(got {err['input']!r:.80})" for err in e.errors())
            raise RecordError(f"{where or cls.NAME}: not a valid {cls.NAME} record:\n{errs}") from None

    @classmethod
    def read(cls, path: Path | str) -> list[str]:
        """The tokens in PATH, checked: no file stops (MissingInputError), nor does bad JSON or a bad shape
        (ConfigError)."""
        p = Path(path)
        if not p.is_file():
            raise MissingInputError(reason=f"{p}: no {cls.NAME}", path=str(p))
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ConfigError(reason=f"{p}: not JSON ({e})") from None
        try:
            return cls.check(data, str(p))
        except RecordError as e:
            raise ConfigError(reason=str(e)) from None

    @classmethod
    def dumps(cls, tokens: Iterable[str]) -> str:
        return json.dumps(cls.check(list(tokens), f"{cls.NAME} (being written)"))

    @classmethod
    def write(cls, path: Path | str, tokens: Iterable[str]) -> Path:
        """Check TOKENS and write them to PATH (through a temporary file beside it). Returns PATH."""
        p = JO.guard_output(path)
        text = cls.dumps(tokens)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        tmp.replace(p)
        return p
