"""The code keys of the registry's cached parts (IDEAS I-241): a part is rebuilt when the code that
computes it changes, not on any edit of the registry. The registry's code (UNIT: the modules
registry.py was split into, IDEAS I-417) is read as one namespace, so a definition keeps its key
in whichever of them it lives."""
from __future__ import annotations

import ast
import hashlib
import json
import sys

from cuneiform.registry.schema import CACHE_VERSION, CODE_DEPS, CODE_OF, COMMON_CODE, PART_TABLES, ROOT, TABLES

# the registry's code, read as one namespace (the other modules of the package are reached through imports, like any
# module: CODE_OF lists them); tests/registry/test_registry_codekey.py holds every module of the package to one side
UNIT = tuple(f"src/cuneiform/registry/{m}.py" for m in (
    "database", "connection", "schema", "code_keys", "tables", "line_tables", "rows", "model_history", "recipe_diff",
    "coverage"))
# the classes whose methods and class attributes are indexed with the module-level definitions: Registry and its bases
REGISTRY_CLASSES = ("RegistryCore", "RegistryTables", "RegistryLineTables", "Registry")


def unit_sources(src: dict[str, str] | None = None) -> dict[str, str]:
    """{UNIT file: its text}, as on disk except where SRC gives an edited copy (tests)."""
    src = src or {}
    unknown = set(src) - set(UNIT)
    if unknown:
        raise KeyError(f"not a module of the registry's unit: {sorted(unknown)} (UNIT: {UNIT})")
    return {f: src[f] if f in src else (ROOT / f).read_text(encoding="utf-8") for f in UNIT}


def _strip_docstrings[N: ast.AST](node: N) -> N:
    """NODE, the docstrings of its module, classes and functions removed (in place)."""
    for n in ast.walk(node):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body \
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) \
                and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return node


def _type_checking_imports(st: ast.stmt) -> bool:
    """`if TYPE_CHECKING:` holding only imports (the annotations' names; nothing runs)."""
    return isinstance(st, ast.If) and ast.unparse(st.test) == "TYPE_CHECKING" and not st.orelse \
        and all(isinstance(s, (ast.Import, ast.ImportFrom)) for s in st.body)


def code_defs(src: dict[str, str] | None = None) -> dict[str, ast.AST]:
    """The definitions of the registry's unit (unit_sources(SRC)) by name: module functions, classes and assigned
    names, and the methods and class attributes of REGISTRY_CLASSES (one namespace: a name defined twice stops),
    docstrings removed. Any other statement at the top level or in such a class body (an `if` or `try` around a
    definition, a tuple assignment, a top-level mutation of a constant) stops: the code keys could not see what it
    changes. Imports, and an `if TYPE_CHECKING:` of imports only, define nothing at run time and are let through."""
    defs = _Defs()
    for f, text in unit_sources(src).items():
        for st in _strip_docstrings(ast.parse(text)).body:
            if isinstance(st, (ast.FunctionDef, ast.ClassDef)):
                defs.add(st.name, st, f)
                if isinstance(st, ast.ClassDef) and st.name in REGISTRY_CLASSES:
                    defs.members(st, f)
            elif isinstance(st, (ast.Assign, ast.AnnAssign)):
                defs.assign(st, f, "module")
            elif not isinstance(st, (ast.Import, ast.ImportFrom, ast.Pass)) and not _type_checking_imports(st):
                raise ValueError(f"{f} line {st.lineno}: a top-level {type(st).__name__}; the code keys index only "
                                 f"definitions, plain assignments and imports (an `if TYPE_CHECKING:` of imports)")
    return defs.out


class _Defs:
    """The unit's definitions by name, as code_defs collects them (one namespace: a second definition stops)."""

    def __init__(self) -> None:
        self.out: dict[str, ast.AST] = {}
        self.where: dict[str, str] = {}

    def add(self, name: str, node: ast.AST, f: str) -> None:
        if name in self.out:
            raise ValueError(f"{f} defines {name!r}, which {self.where[name]} defines too (the registry's modules and "
                             f"classes are one namespace): code keys need one meaning")
        self.out[name], self.where[name] = node, f

    def assign(self, st: ast.Assign | ast.AnnAssign, f: str, within: str) -> None:
        targets = [t for t in (st.targets if isinstance(st, ast.Assign) else [st.target]) if isinstance(t, ast.Name)]
        if len(targets) != (len(st.targets) if isinstance(st, ast.Assign) else 1):
            raise ValueError(f"{f} line {st.lineno} ({within}): assign to plain names only, so the code keys see "
                             f"each definition")
        for t in targets:
            self.add(t.id, st, f)

    def members(self, cl: ast.ClassDef, f: str) -> None:
        """The methods and class attributes of CL (a class of REGISTRY_CLASSES)."""
        for m in cl.body:
            if isinstance(m, ast.FunctionDef):
                self.add(m.name, m, f)
            elif isinstance(m, (ast.Assign, ast.AnnAssign)):
                self.assign(m, f, cl.name)
            elif not isinstance(m, ast.Pass):
                raise ValueError(f"{f} line {m.lineno}: a {type(m).__name__} in the {cl.name} body; the code keys "
                                 f"index only methods and plain assignments")


def code_keys(src: dict[str, str] | None = None, files: dict[str, str] | None = None) -> dict[str, str]:
    """{"<table>[,<table>...]": code key} of every cached part (PART_TABLES): a hash of CACHE_VERSION, the schema of
    its tables, the docstring-free definitions CODE_DEPS and COMMON_CODE list, and CODE_OF's modules (docstring-free
    for .py). src: {UNIT file: text}, files: {CODE_OF path: text} (default: as on disk; tests pass edited copies)."""
    defs = code_defs(src)
    files = files or {}
    dumped: dict[str, str] = {}

    def text_of(rel: str) -> str:
        if rel not in dumped:
            t = files[rel] if rel in files else (ROOT / rel).read_text(encoding="utf-8")
            dumped[rel] = ast.dump(_strip_docstrings(ast.parse(t))) if rel.endswith(".py") else t
        return dumped[rel]
    out = {}
    for first, tables in PART_TABLES.items():
        h = hashlib.sha1(f"v{CACHE_VERSION} py{sys.version_info[0]}.{sys.version_info[1]}\n".encode())
        h.update(json.dumps([TABLES[t] for t in tables]).encode())
        for name in sorted({*CODE_DEPS[first], *COMMON_CODE}):
            if name not in defs:
                raise KeyError(f"CODE_DEPS / COMMON_CODE name {name!r} ({first}) is not defined in the registry's "
                               f"unit")
            h.update(f"\n{name}\n".encode() + ast.dump(defs[name]).encode())
        for rel in CODE_OF.get(first, ()):
            h.update(f"\n{rel}\n".encode() + text_of(rel).encode())
        out[",".join(tables)] = h.hexdigest()
    return out
