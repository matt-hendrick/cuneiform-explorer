"""A regenerated measure's receipt (IDEAS I-692): what scripts/release/measure_regen.py wrote into an isolated runs root
for one read, so the builder can check that the ser.json and scorecard it quotes were computed on the gold it names.

  RECEIPT        <isolated root>/<run's folder>/regen_receipt.json, written by the regen only
  origin         where the read was copied from (its folder) and the SHA-256 of each input copied
  gold           the gold the read was scored on: per tablet scored, the SHA-256 of the actual file bytes (a
                 forward version's corrected file where it corrects that tablet: runs.RunGold.fixed), the gold parse
                 and revision, the parser's digest (parser_digest) and one digest over all of them (gold_digest)
  outputs        the SHA-256 of ser.json, scorecard.parquet and scorecard_lines.parquet as written: the gold digest is
                 bound to both caches (ser.json and the scorecard) by their bytes

check() is the builder's: the receipt's outputs are the files on disk, its gold parse and revision are ser.json's, its
parser digest is this code's, and the gold files hashed now are the receipt's, tablet for tablet. Any difference
stops. Nothing here reads a gold text other than to hash its bytes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.errors import CheckFailedError, MissingInputError

if TYPE_CHECKING:
    from collections.abc import Iterable

VERSION = "regen-receipt-v1"
RECEIPT = "regen_receipt.json"
OUTPUTS = ("ser.json", "scorecard.parquet", "scorecard_lines.parquet")
# the parser's code: a change to any of these may read the same gold file otherwise
PARSER_MODULES = ("atf.py", "tokenoptions.py", "oslentries.py", "eblnumbers.py")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha256(p: Path) -> str:
    return sha256(Path(p).read_bytes())


def parser_digest(parse: str) -> str:
    """The SHA-256 of what reads a gold file under gold parse PARSE: the parse's options, the v7 rules on, the
    parser's modules (PARSER_MODULES) and the OGSL sign list it names signs with."""
    from cuneiform import atf as A, tokenoptions as TO
    src = Path(A.__file__).parent
    ogsl = Path(A.REF) / "ogsl" / "ogsl" / "ogsl-sl.json"
    if not ogsl.is_file():
        raise MissingInputError(reason=f"no OGSL sign list at {ogsl}: the parser names signs with it", path=str(ogsl))
    doc = {"parse": parse, "options": A.gold_parse_options(parse), "rules": sorted(TO.active_rules()),
           "modules": {m: file_sha256(src / m) for m in PARSER_MODULES}, "ogsl": file_sha256(ogsl)}
    return sha256(json.dumps(doc, sort_keys=True).encode())


def gold_files(run: str, runs_root: Path, pids: Iterable[str], gold_dir: Path) -> dict[str, str]:
    """{pid: SHA-256 of the gold bytes RUN (under RUNS_ROOT) was scored on} for PIDS: GOLD_DIR's <pid>.atf, or the
    corrected file of the version the run was scored on (runs.RunGold.fixed: checked against its base there). A
    missing file stops."""
    from cuneiform import runs as RU
    G = RU.RunGold(run, runs_root, gold_dir=gold_dir)
    out = {}
    for pid in sorted(pids):
        f = G.fixed.get(pid) or Path(gold_dir) / f"{pid}.atf"
        if not f.is_file():
            raise MissingInputError(subject=run, reason=f"no gold file {f} for scored tablet {pid}", path=str(f))
        out[pid] = file_sha256(f)
    return out


def gold_digest(parse: str, revision: str, parser: str, files: dict[str, str]) -> str:
    """One SHA-256 over the gold parse, revision, parser digest and the per-tablet gold hashes."""
    doc = {"parse": parse, "revision": revision, "parser": parser, "files": dict(sorted(files.items()))}
    return sha256(json.dumps(doc, sort_keys=True).encode())


def make(run: str, folder: Path, read: dict[str, Any], gold: dict[str, Any], files: dict[str, str]) -> dict[str, Any]:
    """The receipt of RUN (its isolated FOLDER): READ ({"set", "origin": {"dir", "inputs": {name: sha256}}}), GOLD
    ({"source", "manifest_sha256"?, "parse", "revision"}) with the per-tablet FILES, the parser and gold digests, and
    the outputs' SHA-256 (each must exist)."""
    parser = parser_digest(gold["parse"])
    missing = [n for n in OUTPUTS if not (folder / n).is_file()]
    if missing:
        raise MissingInputError(subject=run, reason=f"no {', '.join(missing)} under {folder} to bind the gold to",
                                path=str(folder))
    return {"version": VERSION, "run": run, "set": read["set"], "origin": read["origin"],
            "gold": {**gold, "parser": parser, "files": dict(sorted(files.items())),
                     "digest": gold_digest(gold["parse"], gold["revision"], parser, files)},
            "outputs": {n: file_sha256(folder / n) for n in OUTPUTS}}


def bound(want: dict[str, Any], use: str, runs_root: Path, ser: dict[str, Any], gold_dir: Path
          ) -> tuple[dict[str, str], str, dict[str, str] | None]:
    """(the SHA-256 of each scored tablet's actual gold bytes, their digest, the receipt's {"sha256", "origin"} or
    None) of a measure's read USE under RUNS_ROOT (its ser.json SER) on GOLD_DIR: a forward version's corrected file
    where it corrects a tablet (gold_files). A read regenerated by scripts/release/measure_regen.py carries a receipt
    binding these hashes, its gold parse, revision and parser to its ser.json and scorecard bytes; a validation figure
    (WANT["status"]) needs one, and any receipt must agree with the read and with WANT's set, gold source and manifest
    SHA-256 (check), else it stops."""
    from cuneiform.paths import repo_files as AR
    d = AR.run_dir(use, runs=runs_root)
    files = gold_files(use, runs_root, ser["ser"]["per_tablet"], gold_dir)
    inputs = ser["inputs"]
    digest = gold_digest(str(inputs["gold_parse"]), str(inputs["gold_revision"]),
                         parser_digest(str(inputs["gold_parse"])), files)
    if read(d) is None and want["status"] != "validation":
        return files, digest, None
    sha, rec = check(use, d, inputs, files, want)
    return files, digest, {"sha256": sha, "origin": str((rec.get("origin") or {}).get("dir"))}


def write(folder: Path, receipt: dict[str, Any]) -> str:
    """Write RECEIPT into FOLDER; its SHA-256."""
    b = (json.dumps(receipt, indent=1, sort_keys=True) + "\n").encode("utf-8")
    (folder / RECEIPT).write_bytes(b)
    return sha256(b)


def read(folder: Path) -> tuple[str, dict[str, Any]] | None:
    """(SHA-256, receipt) of FOLDER's receipt, None when it has none."""
    f = Path(folder) / RECEIPT
    if not f.is_file():
        return None
    b = f.read_bytes()
    return sha256(b), json.loads(b.decode("utf-8"))


def check(run: str, folder: Path, ser_inputs: dict[str, Any], files: dict[str, str], want: dict[str, Any]
          ) -> tuple[str, dict[str, Any]]:
    """(SHA-256, receipt) of RUN's receipt in FOLDER, checked against the read now: the outputs' bytes, ser.json's
    gold parse and revision (SER_INPUTS), this code's parser digest, FILES (gold_files now, the scored tablets'),
    tablet for tablet, and the configuration WANT asks for ({"set", "source", "manifest_sha256"}: None for the data
    root's gold). A missing receipt or any difference stops."""
    got = read(folder)
    if got is None:
        raise MissingInputError(subject=run, reason=f"no {RECEIPT} in {folder}: a validation measure is quoted from a "
                                                    "read regenerated into an isolated runs root (scripts/release/"
                                                    "measure_regen.py regen), whose receipt binds its gold",
                                path=str(folder / RECEIPT))
    sha, rec = got
    problems = [*_bound_problems(run, folder, rec), *_gold_problems(rec.get("gold") or {}, ser_inputs, files),
                *_config_problems(rec, want)]
    if problems:
        raise CheckFailedError(subject=run, reason=f"its {RECEIPT} disagrees with the read: {'; '.join(problems)}",
                               check="agreement")
    return sha, rec


def _bound_problems(run: str, folder: Path, rec: dict[str, Any]) -> list[str]:
    """How receipt REC differs from RUN's version, name and output bytes in FOLDER."""
    problems = []
    if rec.get("version") != VERSION:
        problems.append(f"receipt version {rec.get('version')!r}")
    if rec.get("run") != run:
        problems.append(f"receipt of {rec.get('run')!r}")
    for n in OUTPUTS:
        f = folder / n
        if (rec.get("outputs") or {}).get(n) != (file_sha256(f) if f.is_file() else None):
            problems.append(f"{n} is not the file the receipt bound")
    return problems


def _config_problems(rec: dict[str, Any], want: dict[str, Any]) -> list[str]:
    """How receipt REC's set, gold source and manifest SHA-256 differ from those WANT asks for."""
    g = rec.get("gold") or {}
    have = {"set": rec.get("set"), "source": g.get("source"), "manifest_sha256": g.get("manifest_sha256")}
    return [f"receipt {k} {have[k]!r}, the configuration asks {want.get(k)!r}" for k in have if have[k] != want.get(k)]


def _gold_problems(g: dict[str, Any], ser_inputs: dict[str, Any], files: dict[str, str]) -> list[str]:
    """How the receipt's gold block G differs from ser.json's gold parse and revision (SER_INPUTS), this code's parser
    digest and the per-tablet gold hashes now (FILES)."""
    problems = []
    for k, key in (("parse", "gold_parse"), ("revision", "gold_revision")):
        if g.get(k) != ser_inputs.get(key):
            problems.append(f"gold {k} {g.get(k)!r}, ser.json {ser_inputs.get(key)!r}")
    if "parse" in g and g.get("parser") != parser_digest(str(g["parse"])):
        problems.append("the parser changed since the regen")
    want = g.get("files") or {}
    if want != files:
        off = sorted(p for p in want.keys() | files.keys() if want.get(p) != files.get(p))
        problems.append(f"{len(off)} tablets' gold bytes differ from the receipt's ({', '.join(off[:3])})")
    elif g.get("digest") != gold_digest(str(g.get("parse")), str(g.get("revision")), str(g.get("parser")), files):
        problems.append("the gold digest does not match its parts")
    return problems
