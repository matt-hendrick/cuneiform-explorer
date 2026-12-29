"""The release measures' exclusion rules (IDEAS I-692), decided from ids alone before any gold file is opened: the
pinned screens a validation measure's exclusions other than held-out tablets are exactly (SCREENS, screen_ids), which
a validation figure of a set they cover names (screen_problem); the
held-out benchmark tablets, from a validation-only gold folder's ids-only manifest where the measure names one
(manifest_held), else valgold.held_out; and a measure's tablet accounting (accounting)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

from cuneiform.errors import CheckFailedError, ConfigError
from cuneiform.paths import repo_files as AR

if TYPE_CHECKING:
    from .config import MeasureConfig


# the pinned screens a validation measure's non-held-out exclusions may be (MeasureConfig.screen): version -> (its
# benchmark file's stable name, the file's SHA-256). F-0702's union of the visual and sign-LM exposure flags.
SCREENS = {"release_lm_exposure_v1": ("release_lm_exposure_v1.json",
                                      "4182605573e56ac6f2e784f00bdf26431bac7c8478ed0c015f8478b7af0a537d")}


def screen_ids(version: str, set_code: str) -> frozenset[str]:
    """The tablets of SET_CODE the pinned screen VERSION (SCREENS) flags; a set the screen does not cover stops."""
    sets = screen_sets(version, set_code)
    if set_code not in sets:
        raise ConfigError(subject=set_code, reason=f"screen {version} covers no such set ({', '.join(sorted(sets))})",
                          setting="measured.screen")
    return frozenset(sets[set_code])


def screen_problem(mc: MeasureConfig) -> str | None:
    """Why MC, a validation figure of a set a pinned screen covers, must name it (even with no exclusions); None
    when it names one, is no validation figure or no screen covers its set."""
    if mc.status != "validation" or mc.screen is not None:
        return None
    covering = [v for v in SCREENS if mc.set in screen_sets(v, mc.set)]
    return (f"the pinned screen {covering[0]} covers {mc.set}: its validation figure names the screen "
            "(MeasureConfig.screen), even with no exclusions") if covering else None


def screen_sets(version: str, subject: str) -> dict[str, list[str]]:
    """{set: the tablets it flags} of the pinned screen VERSION (SCREENS); an unknown version or a file whose bytes
    are not the pinned ones stops (SUBJECT: the set asked about)."""
    if version not in SCREENS:
        raise ConfigError(subject=subject, reason=f"screen {version!r} is not pinned ({', '.join(SCREENS)})",
                          setting="measured.screen")
    name, sha = SCREENS[version]
    b = AR.benchmark_path(name).read_bytes()
    if hashlib.sha256(b).hexdigest() != sha:
        raise CheckFailedError(subject=name, reason=f"its bytes are not the pinned screen {version} (SHA-256 {sha})",
                               check="agreement")
    return cast("dict[str, list[str]]", json.loads(b.decode("utf-8"))["sets"])


def held_out() -> dict[str, str]:
    """{tablet id: its held-out benchmark set} (valgold.held_out)."""
    from . import valgold as VG
    return VG.held_out()


def manifest_held(mc: MeasureConfig) -> set[str] | None:
    """MC's set's held-out tablets from the ids-only manifest of its validation-only gold folder (release.valgold),
    whose SHA-256 MC pins; None for the data root's gold (held_out then). The manifest only: no gold text is read."""
    if mc.gold is None:
        return None
    from . import valgold as VG
    sha, man = VG.read(Path(mc.gold.dir))
    if sha != mc.gold.manifest_sha256:
        raise ConfigError(subject=mc.set, reason=f"{mc.gold.dir}'s manifest SHA-256 is {sha}, the config pins "
                                                 f"{mc.gold.manifest_sha256}", setting="measured.gold")
    if mc.set not in man["sets"]:
        raise ConfigError(subject=mc.set, reason=f"{mc.gold.dir} holds no gold of {mc.set}", setting="measured.gold")
    return set(man["sets"][mc.set]["excluded"])


def accounting(mc: MeasureConfig, ids: frozenset[str], read_pids: set[str],
               aliases: dict[str, set[str]] | None = None, held: set[str] | None = None) -> list[str]:
    """What is wrong with MC's tablet accounting of a read of the frozen set IDS that predicted READ_PIDS, decided
    from the ids alone, before any gold is opened or anything scored (measure_regen's preflight and tablets()): every
    stated exclusion and refusal is a tablet of the set with its reason, none both; no tablet read shares an object
    (cuneiform.idaliases; ALIASES: its table, default the frozen one) with an excluded tablet; every tablet of the set
    sharing an object with a held-out benchmark tablet (HELD: an ids-only manifest's, else valgold.held_out) is
    excluded, whatever the gold; and the
    other exclusions are exactly the tablets of the set the pinned screen MC.screen flags (screen_ids, alias-closed;
    none without a screen). Empty when nothing is wrong."""
    from cuneiform import idaliases as IA
    table = IA.load() if aliases is None else aliases
    out, refused = set(mc.exclusions), set(mc.refusals)
    held = set(held_out()) if held is None else held
    held_in = {i for i in ids if IA.close([i], table) & held}
    flagged = frozenset() if mc.screen is None else screen_ids(mc.screen, mc.set)
    screened = {i for i in ids if IA.close([i], table) & flagged}
    out_objects = IA.close(out, table)
    return [f"{len(x)} {what} ({', '.join(sorted(x)[:3])})" for x, what in (
        (refused - ids, "refused tablets outside the set"),
        (out - ids, "excluded tablets outside the set"),
        (out & refused, "tablets both excluded and refused"),
        ({r for r in read_pids if IA.close([r], table) & out_objects}, "excluded tablets read"),
        (held_in - out, "held-out tablets not excluded"),
        (out - held_in - screened, "excluded tablets neither held out nor flagged by the screen"),
        (screened - held_in - out, "tablets the screen flags not excluded"),
        ({r for r, why in mc.refusals.items() if not why.strip()}, "refusals without a reason"),
        ({r for r, why in mc.exclusions.items() if not why.strip()}, "exclusions without a reason"),
    ) if x]
