"""The base of every typed on-disk record (IDEAS I-370, I-418): Record (strict, frozen, unknown fields kept), its one
reader and one writer, the numpy-to-Python conversion and the error a bad shape raises. The models are in
cuneiform.ondisk (the run and model records) and cuneiform.ondisk_files (the others); this module imports neither, so
a module that reads a record does not reach what they import (cuneiform.notebook.findings reads the recipe through
ondisk_files without the import cycle ondisk -> edges -> recipe -> findings)."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError, model_validator
from cuneiform.paths import code_state as CS
from cuneiform.paths import job_output as JO

Num = int | float        # a JSON number: the smart union keeps 1 an int and 0.5 a float (no rewrite on the way back)


class RecordError(ValueError):
    """A record whose shape is not its model's: the file (or the writer) and every field that is wrong."""


def plain(x: Any) -> Any:
    """X with every numpy value of one element (a scalar: bool_, integer, floating; or an array of size 1, as the job
    library's verdict writer took them) replaced by its Python value, through dicts, lists and tuples (tuples become
    lists, as json writes them). Other objects are returned as they are, for the model to refuse."""
    if isinstance(x, Mapping):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [plain(v) for v in x]
    if type(x).__module__ == "numpy" and callable(getattr(x, "item", None)) and getattr(x, "size", None) == 1:
        return x.item()
    return x


def _keepable(x: Any) -> Any:
    """X as json can always write it: keys json cannot take (a tuple) as their repr; values by default=repr."""
    if isinstance(x, Mapping):
        return {(k if isinstance(k, str | int | float | bool) or k is None else repr(k)): _keepable(v)
                for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_keepable(v) for v in x]
    return x


class Record(BaseModel):
    """The base of every record: strict, frozen, unknown fields kept as they are."""
    model_config = ConfigDict(strict=True, extra="allow", frozen=True)

    NAME: ClassVar[str] = "record"                     # the file's name, for messages
    INDENT: ClassVar[int | None] = 1                   # the writer's layout (json.dumps indent)
    TRAILING_NEWLINE: ClassVar[bool] = True
    ENSURE_ASCII: ClassVar[bool] = False               # True: non-ASCII written as escapes (json.dumps' default)
    STAMP_CODE: ClassVar[bool] = False                 # write() adds codestate.state() when DATA has no code_state
    # the line ending written: "\n", or None for the platform's (CRLF on Windows): the layout of the writers that never
    # named one (write_text's default), kept so that their files are written byte for byte as before (IDEAS I-418)
    NEWLINE: ClassVar[str | None] = "\n"
    _raw: dict = PrivateAttr(default_factory=dict)

    @model_validator(mode="wrap")
    @classmethod
    def _plain_and_raw(cls, data: Any, handler: Any) -> Any:
        """Numpy scalars to Python values before the check; the record keeps the data it was made from (as_dict)."""
        data = plain(data)
        rec = handler(data)
        if isinstance(data, Mapping) and isinstance(rec, Record):
            rec.__pydantic_private__["_raw"] = dict(data)     # the record's own private field (as_dict)
        return rec

    @classmethod
    def from_dict(cls, data: Any, where: str = "") -> Self:
        """DATA checked as this record; WHERE (a path or a writer) goes into the message of a record that fails."""
        if not isinstance(data, Mapping):
            raise RecordError(f"{where or cls.NAME}: a {cls.NAME} record is a JSON object, not {type(data).__name__}")
        try:
            return cls.model_validate(data)
        except ValidationError as e:
            raise RecordError(f"{where or cls.NAME}: not a valid {cls.NAME} record:\n{_errors(e)}") from None

    @classmethod
    def read(cls, path: Path | str) -> Self:
        """The record in PATH, checked; a missing file stops (FileNotFoundError), as does bad JSON or a bad shape."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"{p}: no {cls.NAME}")
        return cls.loads(p.read_text(encoding="utf-8"), str(p))

    @classmethod
    def loads(cls, text: str | bytes, where: str = "") -> Self:
        """The record in TEXT (a file's content: read, or fetched as bytes), checked; WHERE names it in a message."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise RecordError(f"{where or cls.NAME}: not JSON ({e})") from None
        return cls.from_dict(data, where)

    @classmethod
    def read_if(cls, path: Path | str) -> Self | None:
        """The record in PATH, or None when there is no such file (a record that exists is checked as by read)."""
        return cls.read(path) if Path(path).is_file() else None

    @classmethod
    def dumps(cls, data: Mapping) -> str:
        """DATA laid out as its writer writes it, checked as the file will hold it: what json makes of it (an int key
        becomes a string, a tuple a list) is what is checked, and what is read back."""
        where = f"{cls.NAME} (being written)"
        try:
            wire = json.loads(json.dumps(plain(data)))
        except (TypeError, ValueError) as e:
            raise RecordError(f"{where}: {e}") from None
        cls.from_dict(wire, where)
        return (json.dumps(wire, indent=cls.INDENT, ensure_ascii=cls.ENSURE_ASCII)
                + ("\n" if cls.TRAILING_NEWLINE else ""))

    @classmethod
    def write(cls, path: Path | str, data: Mapping, code_state: Mapping | None = None) -> Path:
        """Check DATA and write it to PATH (through a temporary file in the same folder, so a reader never sees half
        a record); the folder must exist. Returns PATH. DATA that fails its check is not written to PATH: it is
        kept beside it as <name>.rejected.json (what json can make of it, anything else as its repr), so the result
        of a long job is not lost with the error, which is raised. Inside a GPU job a path in its worktree outside
        data/ runs/ logs/ is refused first (job_output.guard_output, IDEAS I-488)."""
        p = JO.guard_output(path)
        keep = p.with_name(p.name.removesuffix(".json") + ".rejected.json")
        if cls.STAMP_CODE:
            data = CS.stamped(data, code_state)
        elif code_state is not None:
            raise RecordError(f"{cls.NAME} records no code state")
        try:
            text = cls.dumps(data)
        except RecordError as e:
            keep.write_text(json.dumps({"error": str(e), "data": _keepable(plain(data))}, indent=1,
                                       ensure_ascii=False, default=repr) + "\n", encoding="utf-8", newline="\n")
            raise RecordError(f"{e}\n(the data is kept in {keep})") from None
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text, encoding="utf-8", newline=cls.NEWLINE)
        tmp.replace(p)
        keep.unlink(missing_ok=True)                    # an earlier rejected copy is superseded by the record written
        return p

    def as_dict(self) -> dict[str, Any]:
        """The record as its file holds it (a copy: the record itself stays frozen)."""
        return json.loads(json.dumps(self._raw))


def _errors(e: ValidationError) -> str:
    return "\n".join(f"  {'.'.join(str(x) for x in err['loc']) or '(top)'}: {err['msg']} (got {err['input']!r:.80})"
                     for err in e.errors())
