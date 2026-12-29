"""The base of the typed records that stop with the typed refusals (IDEAS I-418, I-588): DataRecord, a Record
(ondisk_base) whose reader raises MissingInputError for a missing file and ConfigError for one that is not JSON or not
the record's shape (the message as RecordError's: the file and every field that is wrong), and whose writer can take a
json default (a set written as its sorted list). Its own module so that the records built on it (ondisk_data,
ondisk_sources) are hashed apart by the registry tables that read them (registry.schema CODE_OF)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

from .errors import ConfigError, MissingInputError
from .ondisk_base import Record, RecordError, plain

if TYPE_CHECKING:
    from collections.abc import Mapping


class DataRecord(Record):
    """A Record whose reader stops with the typed refusals: MissingInputError (no file), ConfigError (not JSON, or not
    the record's shape; the message as RecordError's). DEFAULT: the writer's json default for values JSON has no form
    for (sorted: a set written as its sorted list, as the writers of the pools did)."""
    DEFAULT: ClassVar[Any] = None

    @classmethod
    def read(cls, path: Path | str) -> Self:
        p = Path(path)
        if not p.is_file():
            raise MissingInputError(reason=f"{p}: no {cls.NAME}", path=str(p))
        return cls.loads(p.read_text(encoding="utf-8"), str(p))

    @classmethod
    def loads(cls, text: str | bytes, where: str = "") -> Self:
        try:
            return super().loads(text, where)
        except RecordError as e:
            raise ConfigError(reason=str(e)) from None

    @classmethod
    def dumps(cls, data: Mapping[Any, Any]) -> str:
        if cls.DEFAULT is not None:
            try:
                data = json.loads(json.dumps(plain(data), default=cls.DEFAULT))
            except (TypeError, ValueError) as e:      # as Record.dumps: the writer keeps the data beside the file
                raise RecordError(f"{cls.NAME} (being written): {e}") from None
        return super().dumps(data)
