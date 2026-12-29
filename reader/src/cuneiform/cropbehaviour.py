"""A crop-set builder's behaviour that a read inherits from its saved crops (IDEAS I-396, F-0169's review), for
`recipe.py check` and the record rows (cuneiform.recipe). The face-size rule (view_face_size, I-353, F-0157) runs in
view_select select, not in face_infer, and view_select stamps it in the crop set's builder ("VIEW_FACE_SIZE=v0"),
which face_infer copies into the read's config crop_route.builder. It applies to a read of view-selected saved crops
only. A read's row, from that stamp:
  stamped                the stamped version (ok when it is today's)
  not view-selected      NOT_APPLIED: crops by the layout rule (build_crops.py), a live crop, or a read that recorded
                         no crop route or builder (before I-269's crop_route: its crops predate the rule, and the view
                         filter's row already flags such a read): printed, not counted
  unstamped              BUILT_BEFORE (status "older"): view_select stamps the rule since its adoption, so the views
                         were chosen before it (or under a declared legacy override that turned it off). The behaviour
                         does not rebuild older sets (their next build uses it), so a job's check prints the row and
                         does not count it (the queued jobs that read nb_ebl_val_seld_vf0 or na_val_seld_vf0, built
                         the morning of its adoption, go on); a read of record on such a set counts as off the recipe
                         (record_rows: reg.py records, adopted-check), so the set's next read of record reads crops
                         built under the rule.
Nothing here imports the package (recipe.py imports it; the structure check refuses a new import cycle)."""
from __future__ import annotations

import re
from typing import Any

READ_CROPS = ("view_face_size",)
NOT_APPLIED = "n/a"
BUILT_BEFORE = "off: views chosen before it"
OLDER_NOTE = ("the behaviour does not rebuild a set built before it; a read of record on it is off the recipe, and the "
              "set's next read of record reads crops built under it")


def observed(cfg: dict[str, Any], flag: str | None) -> tuple[str, str]:
    """(version | NOT_APPLIED | BUILT_BEFORE, how) of the crop-builder behaviour whose retired flag is FLAG (its stamp,
    "<FLAG>=<version>") in the read whose config.json is CFG."""
    cr = cfg.get("crop_route") or {}
    builder = str(cr.get("builder") or "")
    if cr.get("route") != "saved" or "view_select.py" not in builder:
        return (NOT_APPLIED, (f"crops by {builder.split()[0]} (the layout rule)" if builder else
                              f"{cr.get('route') or 'unrecorded'} crops, no builder recorded") +
                ": not view-selected, the rule does not apply")
    m = re.search(rf"\b{flag}=(\w+)", builder)
    if m:
        return (m.group(1), "the crop set's builder stamp (config crop_route builder)")
    return (BUILT_BEFORE, f"no {flag} stamp in the builder of {cr.get('faces_dir')} (config crop_route builder)")


def observed_all(cfg: dict[str, Any], behaviours: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """{behaviour: observed(...)} for each READ_CROPS behaviour (BEHAVIOURS: featureflags.BEHAVIOURS, for its flag)."""
    return {n: observed(cfg, behaviours[n].flag) for n in READ_CROPS}


def status(obs: object) -> tuple[str, str] | None:
    """(row status, note) for an observed value of a READ_CROPS behaviour that is not a version: info for NOT_APPLIED,
    older for BUILT_BEFORE; None otherwise (judged as every behaviour is)."""
    if obs == NOT_APPLIED:
        return ("info", "the rule does not apply to this read")
    if obs == BUILT_BEFORE:
        return ("older", OLDER_NOTE)
    return None
