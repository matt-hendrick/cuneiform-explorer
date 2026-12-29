"""Write a validated release table without duplicating all its rows in memory."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ValidationError

from cuneiform.ondisk_base import RecordError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from .rows import Strict

_ROW_GROUP_SIZE = 50_000


def write(p: Path, model: type[Strict], rows: Iterable[Mapping[str, Any] | Strict], schema: pa.Schema) -> int:
    tmp = p.with_name(p.name + ".tmp")
    group: list[dict[str, Any]] = []
    count = 0
    try:
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            for i, r in enumerate(rows):
                data = r.model_dump() if isinstance(r, BaseModel) else r
                try:
                    group.append(model.model_validate(data).model_dump())
                except ValidationError as e:
                    raise RecordError(f"{p} row {i}: not a valid {model.__name__}:\n{e}") from None
                count += 1
                if len(group) == _ROW_GROUP_SIZE:
                    writer.write_table(pa.Table.from_pylist(group, schema=schema))
                    group.clear()
            if group or not count:  # Preserve the single empty row group of a zero-row table.
                writer.write_table(pa.Table.from_pylist(group, schema=schema))
        tmp.replace(p)
    except BaseException as error:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as cleanup:
            error.add_note(f"Could not remove incomplete table {tmp}: {cleanup}")
        raise
    return count
