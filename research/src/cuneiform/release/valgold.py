"""A validation-only gold folder (IDEAS I-692): the frozen validation gold of the new periods' set files
(latesets.PERIOD_SETS, benchmark/sets/<period>_sets_v1.json), written as <pid>.atf into a folder the caller names,
with manifest.json pinning each set file's SHA-256, the tablets written, the tablets held out and each file's SHA-256.
Their gold is in no other place a read is scored on (data/gold holds none of it: latesets.unprepared), so a release
measure of those sets is scored on this folder (scripts/release/measure_regen.py) and names it by its manifest's
SHA-256 (release.config.GoldConfig, MeasureProvenance.gold).

  texts      each validation tablet's "gold" text, or its declared converter-v2 text ("gold_ebl_v2": the references
             of the I-686 / F-0712 comparison) where the file gives one
  held out   a validation tablet that is, under any of its ids (cuneiform.idaliases), a tablet of a held-out benchmark
             set (cuneiform.sealedsets: P304918, moved to LB from nb-heldout-v1, F-0202) is never written: its gold
             stays in the set file, and the manifest records it as a held-out exclusion with its sets
  test       only the "val" ids' texts are taken; a file whose val and test share a tablet stops

build() writes into an empty or new folder outside the data root's gold (never data/gold); verify() rebuilds the
manifest and the texts from the pinned set files and stops on any difference (another set file, an edited, missing or
extra file), returning the manifest's SHA-256."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.errors import CheckFailedError, ConfigError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import TypedDict, Unpack

    class PlanArgs(TypedDict, total=False):
        """plan()'s keyword arguments, which build and verify pass on."""
        bench: Callable[..., Path] | None
        sealed: dict[str, str] | None
        aliases: dict[str, set[str]] | None

VERSION = "valgold-v1"
MANIFEST = "manifest.json"
HELD_OUT = "held-out"
TEXTS = ('each tablet\'s frozen validation gold: the set file\'s "gold", or its "gold_ebl_v2" text where the file '
         "declares one")


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def held_out() -> dict[str, str]:
    """{tablet id: its held-out benchmark set} of every held-out set (cuneiform.sealedsets, the set catalogue)."""
    from cuneiform import evalsets as E
    from cuneiform import sealedsets as SS
    return {p: code for code, d in SS.docs(E.CATALOGUE, E.bench).items() for p in d["test"]}


def plan(periods: Iterable[str], bench: Callable[..., Path] | None = None,
         sealed: dict[str, str] | None = None, aliases: dict[str, set[str]] | None = None
         ) -> tuple[dict[str, Any], dict[str, bytes]]:
    """(the manifest, {pid: the file's bytes}) of the validation gold of PERIODS (latesets.PERIOD_SETS keys). BENCH:
    evalsets.bench; SEALED: held_out(); ALIASES: cuneiform.idaliases' table (the defaults when None)."""
    from cuneiform import evalsets as E, idaliases as IA, latesets as LS
    bench = bench or E.bench
    sealed = held_out() if sealed is None else sealed
    table = IA.load() if aliases is None else aliases
    sets: dict[str, Any] = {}
    texts: dict[str, bytes] = {}
    for period in sorted(set(periods)):
        if period not in LS.PERIOD_SETS:
            raise ConfigError(reason=f"period {period!r} has no frozen set file ({', '.join(LS.PERIOD_SETS)})")
        f = bench(LS.PERIOD_SETS[period])
        raw = f.read_bytes()
        d = json.loads(raw.decode("utf-8"))
        code = d["codes"]["val"]
        test = IA.close(d["test"], table)
        if shared := sorted(p for p in d["val"] if IA.close([p], table) & test):
            raise CheckFailedError(subject=code, reason=f"{len(shared)} validation tablets are test tablets of the "
                                                        f"same file ({', '.join(shared[:3])}): no validation gold "
                                                        "is written from it", check="invariant")
        alt = d.get("gold_ebl_v2") or {}
        excluded: dict[str, dict[str, Any]] = {}
        written = []
        for pid in d["val"]:
            hit = sorted({sealed[x] for x in IA.close([pid], table) if x in sealed})
            if hit:
                excluded[pid] = {"kind": HELD_OUT, "sets": hit}
                continue
            if pid in texts:
                raise CheckFailedError(subject=code, reason=f"{pid} is in two sets' validation gold", check="invariant")
            texts[pid] = (alt[pid] if pid in alt else d["gold"][pid]).encode("utf-8")
            written.append(pid)
        sets[code] = {"period": period, "file": f"benchmark/sets/{f.name}", "sha256": _sha256(raw),
                      "tablets": sorted(written), "excluded": dict(sorted(excluded.items())),
                      "variants": sorted(p for p in written if p in alt)}
    if not sets:
        raise ConfigError(reason="no period named")
    manifest = {"version": VERSION, "texts": TEXTS, "sets": sets,
                "files": {p: _sha256(b) for p, b in sorted(texts.items())}}
    return manifest, texts


def manifest_bytes(manifest: dict[str, Any]) -> bytes:
    return (json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def build(out: Path, periods: Iterable[str], **kw: Unpack[PlanArgs]) -> str:
    """Write PERIODS' validation gold (plan()) into the new or empty folder OUT, never the data root's gold; the
    manifest's SHA-256."""
    from cuneiform import runs as RU
    out = Path(out)
    if out.resolve() == Path(RU.GOLD).resolve() or Path(RU.GOLD).resolve() in out.resolve().parents:
        raise ConfigError(reason=f"{out} is the data root's gold ({RU.GOLD}): write validation gold elsewhere")
    if out.exists() and any(out.iterdir()):
        raise ConfigError(reason=f"{out} is not empty: name a new folder")
    manifest, texts = plan(periods, **kw)
    out.mkdir(parents=True, exist_ok=True)
    for pid, b in texts.items():
        (out / f"{pid}.atf").write_bytes(b)
    mb = manifest_bytes(manifest)
    (out / MANIFEST).write_bytes(mb)
    return _sha256(mb)


def read(folder: Path) -> tuple[str, dict[str, Any]]:
    """(SHA-256, manifest) of FOLDER's manifest; a folder without one stops."""
    f = Path(folder) / MANIFEST
    if not f.is_file():
        raise ConfigError(reason=f"{folder}: no {MANIFEST}, so not a validation gold folder (measure_regen.py gold)")
    b = f.read_bytes()
    return _sha256(b), json.loads(b.decode("utf-8"))


def verify(folder: Path, **kw: Unpack[PlanArgs]) -> tuple[str, dict[str, Any]]:
    """(SHA-256, manifest) of the validation gold folder FOLDER, checked: its manifest is what plan() makes from the
    set files now (their bytes, the held-out sets, the texts) and its files are exactly the manifest's, byte for byte.
    Any difference stops."""
    folder = Path(folder)
    sha, got = read(folder)
    if got.get("version") != VERSION:
        raise CheckFailedError(subject=str(folder), reason=f"manifest version {got.get('version')!r}, not {VERSION}",
                               check="agreement")
    want, texts = plan([s["period"] for s in got.get("sets", {}).values()], **kw)
    if manifest_bytes(want) != manifest_bytes(got):
        diff = sorted(k for k in want["sets"] if want["sets"][k] != got["sets"].get(k)) or ["files"]
        raise CheckFailedError(subject=str(folder), reason=f"its manifest differs from the pinned set files now "
                                                           f"({', '.join(diff)}): rebuild it", check="agreement")
    on_disk = {p.name for p in folder.iterdir()} - {MANIFEST}
    if on_disk != {f"{p}.atf" for p in texts}:
        extra = sorted(on_disk - {f"{p}.atf" for p in texts})
        raise CheckFailedError(subject=str(folder), reason=f"{len(extra)} files not in its manifest "
                                                           f"({', '.join(extra[:3])}) or files missing", check="agreement")
    bad = sorted(p for p, b in texts.items() if (folder / f"{p}.atf").read_bytes() != b)
    if bad:
        raise CheckFailedError(subject=str(folder), reason=f"{len(bad)} gold files differ from the set files "
                                                           f"({', '.join(bad[:3])})", check="agreement")
    return sha, got
