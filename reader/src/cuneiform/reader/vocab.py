"""A reader's sign vocabulary (vocab.json): blank, unknown, then the model's classes. No PyTorch, so the portable
reader's ONNX engine reads it too (IDEAS I-546); cuneiform.reader.line_crnn re-exports it for its callers."""
from __future__ import annotations

from typing import TYPE_CHECKING

from cuneiform.errors import ConfigError
from cuneiform.ondisk_vocab import VocabFile
from cuneiform.settings.removed_options import LEDGER

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

# IDEAS I-537's class for an unread x (UNREAD_TARGET, retired: F-0205, nothing adopted): its read-time fold into blank
# was removed, so a vocabulary holding it (mp-face-51n, mp-face-51nr1) stops at Vocab.load; its two experiment sets stop
# in face_ctc.train_vocab (cuneiform.facetarget.UNREAD, the same token)
UNREAD = "<x>"


class Vocab:
    def __init__(self, tokens: list[str]) -> None:
        self.itos = ["<blank>", "<unk>"] + tokens
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, seq: Iterable[str]) -> list[int]:
        return [self.stoi.get(t, 1) for t in seq]

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.itos[i] for i in ids]

    def __len__(self) -> int:
        return len(self.itos)

    def save(self, path: str | Path) -> None:
        VocabFile.write(path, self.itos[2:])

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        """A model's vocab.json (ondisk_data.VocabFile: a missing or malformed one stops); one holding UNREAD (an
        IDEAS I-537 experiment model) stops."""
        toks = VocabFile.read(path)
        if UNREAD in toks:
            raise ConfigError(subject=str(path), reason=f"an IDEAS I-537 experiment model (its vocabulary holds the "
                                                        f"unread-x class {UNREAD}, UNREAD_TARGET): its read-time fold "
                                                        "into blank was removed with the flag, so it cannot be read or "
                                                        f"trained from; {LEDGER} names the last commit that reads it",
                              setting="UNREAD_TARGET")
        return cls(toks)
