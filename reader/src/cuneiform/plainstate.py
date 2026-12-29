"""Plain-data files of the objects the pipeline saves whole: sign LMs (decode.SignLM, SignLMKN, MixLM) and corpus
statistics (corpus.Stats); IDEAS I-417, cut C6.

Until 2026-12-04 these were pickled whole (`pickle.dump(self)`), so every file named its class by module path
(`cuneiform.reader.decode.SignLM`), and moving the class would have stranded every file, including those that job worktrees
pinned at older commits read from the shared data/. Now a file holds only builtin data: a pickle of a dict
{"format": FORMAT, "version": VERSION, "class": <class name>, "state": <the object's attributes>}, in which a
Counter is written as {MARK: "Counter", "items": dict} and a nested saved object (a mixture's components) as its own
{MARK: "object", "class": ..., "state": ...}; the values of a dict are written as they are (the n-gram tables:
numbers), so a Counter or an object inside a dict's values is refused when saving (no silent change of type).
Reading uses an unpickler that refuses any class at all, so a plain file cannot run code or name a module.

load() also reads the files written before (old pickles, read as they are, their bytes and SHA-1s untouched: specs pin
them): their class references are looked up by class name in the caller's CLASSES, never by module path, so a class
that moves still reads every old file. Callers pass the classes (decode passes its LMs, corpus its Stats): this module
imports nothing of the package, so the lowest layers can use it.

Every read of a saved LM or Stats goes through decode.load_lm / corpus.load_stats, which call load() here
(tests/repo/test_plainstate.py holds src, scripts and tools to that)."""
from __future__ import annotations

import io
import pickle
from collections import Counter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

FORMAT = "cuneiform-object"
VERSION = 1
MARK = "__plainstate__"
OLD_MODULES = ("cuneiform.decode", "cuneiform.corpus")   # where the classes of the old pickles were defined
SCALARS = (str, int, float, bool, type(None), bytes)
OLD_STDLIB = {("collections", "Counter")}                 # the only other class the old files name (all 45 checked)


def _encode(v: Any, classes: Mapping[str, type], where: str) -> Any:
    if isinstance(v, Counter):
        return {MARK: "Counter", "items": dict(v)}
    if type(v).__name__ in classes and isinstance(v, classes[type(v).__name__]):
        return {MARK: "object", **to_plain(v, classes)}
    if isinstance(v, (list, tuple)):
        return type(v)(_encode(x, classes, f"{where}[]") for x in v)
    if isinstance(v, dict):
        for x in v.values():
            if not isinstance(x, (*SCALARS, tuple, frozenset)):
                raise TypeError(f"{where}: a dict value of type {type(x).__name__} is not plain data")
            break                                              # one value checked: the tables are uniform
        return dict(v)
    if isinstance(v, (*SCALARS, set, frozenset)):
        return v
    raise TypeError(f"{where}: {type(v).__name__} is not plain data (builtin containers, numbers, strings)")


def _decode(v: Any, classes: Mapping[str, type]) -> Any:
    if isinstance(v, dict) and MARK in v:
        if v[MARK] == "Counter":
            return Counter(v["items"])
        if v[MARK] == "object":
            return from_plain(v, classes)
        raise ValueError(f"unknown plain-data mark {v[MARK]!r}")
    if isinstance(v, (list, tuple)):
        return type(v)(_decode(x, classes) for x in v)
    return v


def to_plain(obj: object, classes: Mapping[str, type]) -> dict[str, Any]:
    """{"class", "state"} of OBJ: its attributes as plain data (see the module docstring)."""
    name = type(obj).__name__
    if classes.get(name) is not type(obj):
        raise TypeError(f"{name} is not one of the saved classes {sorted(classes)}")
    return {"class": name, "state": {k: _encode(v, classes, f"{name}.{k}") for k, v in vars(obj).items()}}


def from_plain(d: Mapping[str, Any], classes: Mapping[str, type]) -> Any:
    """The object of class d["class"] (looked up in CLASSES) with d["state"] as its attributes; __init__ is not run,
    as unpickling does not run it."""
    cls = classes.get(d["class"])
    if cls is None:
        raise ValueError(f"a saved {d['class']}, not one of {sorted(classes)}")
    obj = object.__new__(cls)
    vars(obj).update({k: _decode(v, classes) for k, v in d["state"].items()})
    return obj


def dumps(obj: object, classes: Mapping[str, type]) -> bytes:
    return pickle.dumps({"format": FORMAT, "version": VERSION, **to_plain(obj, classes)},
                        protocol=pickle.HIGHEST_PROTOCOL)


def save(obj: object, path: str | Path, classes: Mapping[str, type]) -> None:
    """Write OBJ to PATH as plain data."""
    data = dumps(obj, classes)
    with open(path, "wb") as f:
        f.write(data)


class _Plain(pickle.Unpickler):
    """Reads builtin data only: any class reference stops the read."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"a plain-data file names {module}.{name}: not plain data")


class _Old(pickle.Unpickler):
    """Reads a pickle written before the plain format: a class of the old modules is looked up by its name in
    CLASSES (wherever it lives now); Counter as pickle finds it; anything else stops the read."""

    def __init__(self, f: io.BufferedIOBase, classes: Mapping[str, type]) -> None:
        super().__init__(f)
        self.classes = classes

    def find_class(self, module: str, name: str) -> Any:
        if module in OLD_MODULES:
            if name not in self.classes:
                raise pickle.UnpicklingError(f"an old pickle names {module}.{name}, not one of {sorted(self.classes)}")
            return self.classes[name]
        if (module, name) in OLD_STDLIB:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"an old pickle names {module}.{name}: not a class it may hold")


def loads(data: bytes, classes: Mapping[str, type]) -> Any:
    try:
        d = _Plain(io.BytesIO(data)).load()
    except pickle.UnpicklingError:              # names a class: a file written before the plain format
        return _Old(io.BytesIO(data), classes).load()
    if not (isinstance(d, dict) and d.get("format") == FORMAT):
        raise ValueError(f"not a {FORMAT} file (a pickle of {type(d).__name__})")
    if d.get("version") != VERSION:
        raise ValueError(f"{FORMAT} version {d.get('version')}: this code reads version {VERSION}")
    return from_plain(d, classes)


def load(path: str | Path, classes: Mapping[str, type]) -> Any:
    """The object saved at PATH: a plain-data file, or an old pickle of one of CLASSES (see the module docstring)."""
    with open(path, "rb") as f:
        return loads(f.read(), classes)
