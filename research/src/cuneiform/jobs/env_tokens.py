"""The tokens of a recipe env value (RECIPE_TRAIN_ENV, RECIPE_READ_ENV) as `env` reads them: VAR=value settings and
`-u VAR` unsets, in order."""
from __future__ import annotations


def split_env(toks: list[str]) -> tuple[dict[str, str], list[str]]:
    """({VAR: value}, [the -u VARs]) of TOKS (a later setting of a variable wins)."""
    env: dict[str, str] = {}
    unset: list[str] = []
    i = 0
    while i < len(toks):
        if toks[i] == "-u":
            unset.append(toks[i + 1])
            i += 2
        else:
            k, v = toks[i].split("=", 1)
            env[k] = v
            i += 1
    return env, unset
