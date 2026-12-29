"""What an unset LM guard version meant before its flip, the one place that says it.

NEAR_COPIES (IDEAS I-309's flip, F-0174, 2026-12-02): until the flip, a read that left $NEAR_COPIES unset had its LM
guarded under near-copy list v1 (the old evalsets.DEFAULT_NEAR_COPIES); since, unset means the list in force (v6), and
face_infer records the version it guards under in config.json env. So an LM read whose config env has no NEAR_COPIES
was guarded under v1.
LM_SAME_OBJECT (IDEAS I-506, 2026-12-06): until then an unset $LM_SAME_OBJECT checked nothing ("none"); since, unset
means the check in force (evalsets.DEFAULT_SAME_OBJECT, v6), and face_infer records it in config.json env likewise. So
an LM read whose config env has no LM_SAME_OBJECT was checked under none.
ondisk.RunConfig.canonical compares a config without them as so (a re-read under the now-explicit old version is the
same read). No imports: ondisk reads it, and evalsets leads back to ondisk."""
from __future__ import annotations

ENV = "NEAR_COPIES"
DEFAULT_BEFORE_FLIP = "v1"
SAME_OBJECT_ENV = "LM_SAME_OBJECT"
SAME_OBJECT_BEFORE_FLIP = "none"


def canonical_env(env: dict, has_lm: bool) -> dict:
    """ENV with an LM read's missing NEAR_COPIES and LM_SAME_OBJECT filled in as the versions it was guarded under
    (v1, none)."""
    if not has_lm:
        return env
    return {ENV: DEFAULT_BEFORE_FLIP, SAME_OBJECT_ENV: SAME_OBJECT_BEFORE_FLIP, **env}
