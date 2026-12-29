"""The registry's questions over its line tables (reg.py lostlines / collections, IDEAS I-221, I-222)
and the corpus coverage view (reg.py coverage, the viewer's corpus page; IDEAS I-238, I-297)."""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from cuneiform.errors import ConfigError, CuneiformError, MissingInputError, StaleArtifactError
from cuneiform import evalsets as E, sealedsets as SS
from cuneiform import sealedguard as SG
from cuneiform import latesets as LS
from cuneiform import periods as _PER
from cuneiform import tabletdrops as TD

from cuneiform.registry.rows import PHOTO_SNAPSHOT
from cuneiform.registry.schema import TABLES, _cols

if TYPE_CHECKING:
    from pathlib import Path
    from collections.abc import Callable, Iterable
    from cuneiform.registry.database import Registry


# ---- the line and photo questions (reg.py lostlines / collections; IDEAS I-224) -------------------------------------------
def face_facts(reg: Registry, run: str, *, frame: str, no_n_ok: bool = False) -> Callable[[str, str], dict[str, Any] | None]:
    """(pid, face) -> the face facts lineloss.attribute needs for RUN (n the read used, gold rows, columns and blank
    space, crop height, the predicted lines on the face and their vertical extent in the crop), from the registry's
    scale and pred_lines tables; None when the face has no scale row (no crop). A face with no scale n stops, unless
    NO_N_OK (a caller that handles n None itself, said by it: a live-crop heuristic fallback records no n).
    FRAME, the caller's choice (I-610): sign_positions.RAW measures the extent of the emissions as written (the
    historical replay: a reader's emissions can sit a sign height off the writing, F-0263); sign_positions.PHOTO
    measures physical photo coordinates (photo_extents), and a face it cannot place carries "unsupported": the
    reason, which attribute reports as c_edge_unsupported rather than reading emissions as the photo."""
    from cuneiform import sign_positions as SP
    if frame not in (SP.RAW, SP.PHOTO):
        raise ValueError(f"frame {frame!r}: ask for {SP.RAW!r} or {SP.PHOTO!r}")
    scale = {(r["pid"], r["face"]): r for r in reg.df("SELECT * FROM scale WHERE run = ?", [run]).to_dict("records")}
    pf = {(r["pid"], r["surface"]): r for r in reg.df(
        "SELECT pid, surface, count(*) AS n, min(y_min) AS y0, max(y_max) AS y1 FROM pred_lines WHERE run = ? "
        "GROUP BY pid, surface", [run]).to_dict("records")}
    photo = photo_extents(reg, run, sorted({p for p, _f in scale})) if frame == SP.PHOTO else {}

    def face(pid: str, nm: str) -> dict[str, Any] | None:
        s = scale.get((pid, nm))
        if s is None:
            return None
        if pd.isna(s["n_used"]) and not no_n_ok:
            raise MissingInputError(subject=f"{run} {pid} {nm}", reason="no scale n in the scale table (face_scale note); "
                                                                        "the read could not have been made this way",
                                    ids=(pid,))
        p = pf.get((pid, nm))
        oy = 0 if pd.isna(s["crop_oy"]) else int(s["crop_oy"])
        y0 = None if p is None or pd.isna(p["y0"]) else p["y0"] - oy
        y1 = None if p is None or pd.isna(p["y1"]) else p["y1"] - oy
        unsupported = None
        if frame == SP.PHOTO:
            got = photo.get((pid, nm), photo.get(None))
            y0 = y1 = None                  # never the raw extent
            if isinstance(got, str):
                unsupported = got
            elif got is not None:
                top, height, ys = got
                if (top, height) != (oy, int(s["crop_h"])):      # the scale table cut another face: no margin
                    unsupported = (f"the read's recorded crop (top {top}, height {height}) is not the scale "
                                   f"table's (top {oy}, height {int(s['crop_h'])})")
                else:
                    y0, y1 = min(ys) - oy, max(ys) - oy
        return {"n": None if pd.isna(s["n_used"]) else int(s["n_used"]), "rows": int(s["gold_rows"] or 0), "gold_cols": int(s["gold_cols"] or 0),
                "space": int(s["gold_space"] or 0), "H": int(s["crop_h"]),
                "pred_lines": int(p["n"]) if p is not None else 0, "y0": y0, "y1": y1, "unsupported": unsupported}
    return face


def photo_extents(reg: Registry, run: str, pids: list[str]) -> dict[tuple[str, str] | None, Any]:
    """{(pid, face): (crop top, crop height, the y of every sign) in photo coordinates, or the reason the face has none}
    of RUN's PIDS, through sign_positions.photo without detector snapping (no edge rests on detector agreement); key
    None: the reason for every face, when no profile fit on the read applies. A face with any line the profile cannot
    place is unsupported as a whole: its extent would be partial."""
    from cuneiform import runs as RU, sign_positions as SP
    from cuneiform.paths import repo_files as AR
    folder = RU.run_dir(run, AR.runs_root(reg.root))
    try:
        conv = SP.photo(folder, reg.data, snap=False)
    except SP.ProfileMismatch as e:
        raise StaleArtifactError(reason=str(e)) from None
    if conv.profile is None:
        return {None: f"raw emissions only: {conv.note}"}
    out: dict[tuple[str, str] | None, Any] = {}
    for pid in pids:
        pred = RU.pred(folder, pid)
        for line in conv.lines(pid, pred):
            if not line.get("sign_xy"):
                continue
            key = (pid, line["surface"])
            frame, xy = SP.points(line)
            if frame != SP.PHOTO or xy is None:
                out[key] = line.get(SP.RAW_REASON) or line.get("position_reason") or "no photo position"
            elif not isinstance(out.get(key), str):
                _x0, y0, _x1, y1 = pred["crops"]["faces"][line["surface"]]
                out.setdefault(key, (y0, y1 - y0, []))[2].extend(y for _x, y in xy)
    return out


def lost_line_tablets(reg: Registry, run: str, *, frame: str) -> list[dict[str, Any]]:
    """I-221's accounting of one read from the tables: per tablet (objects left out, as line_deficit.py: the tablets
    table's object blank or 'tablet') its F1 (scores), gold line count (gold_lines), and one lineloss.attribute cause
    per lost gold line (line_align), with the face facts from scale (n the read used, the gold rows, columns and blank
    space of the face, the crop height and offset) and pred_lines (lines on the face, their vertical extent in the
    crop, in FRAME: face_facts). Stops unless the read is NSCALE=detr with DETR_FALLBACK=est and NSCALE_MULT 1
    (line_deficit.py's case)."""
    from cuneiform import lineloss as LL
    cfg = reg.rows("SELECT config FROM runs WHERE run = ?", [run])
    if not cfg or cfg[0][0] is None:
        raise MissingInputError(subject=str(run), reason="no runs row with a config.json")
    env = json.loads(cfg[0][0]).get("env") or {}
    if env.get("NSCALE") != "detr" or env.get("DETR_FALLBACK", "est") != "est" or env.get("NSCALE_MULT", "1") != "1":
        raise ConfigError(subject=str(run), reason=f"scale settings {env} are not the detr/est case the accounting replays",
                          setting="NSCALE")
    reg.require_scored(run)
    for t in ("line_align", "scale"):        # a run left out of them stops with the reason (line_align: pred_lines too)
        reg.require_built(t, run)
    sc = reg.df("""SELECT s.pid, s.pred_signs, s.matched_pred, s.gold_visible, s.matched_visible
                   FROM scores s LEFT JOIN tablets t ON t.pid = s.pid
                   WHERE s.run = ? AND coalesce(t.object, '') IN ('', 'tablet') ORDER BY s.pid""", [run])
    if sc.empty:
        raise MissingInputError(subject=str(run), reason="no scored tablets")
    ng = dict(reg.rows("SELECT pid, count(*) FROM gold_lines WHERE pid IN (SELECT pid FROM scores WHERE run = ?) "
                       "GROUP BY pid", [run]))
    lost = reg.df("SELECT * FROM line_align WHERE run = ? AND lost ORDER BY pid, gold_idx", [run])
    face = face_facts(reg, run, frame=frame)
    by = {p: [] for p in sc["pid"]}
    for r in lost.to_dict("records"):
        if r["pid"] not in by:
            continue
        line = {"shown": bool(r["shown"]), "merged": not pd.isna(r["merged_into"]),
                "edge": r["edge"] if isinstance(r["edge"], str) else None, "paired": not pd.isna(r["pred_idx"]),
                "pred_signs": int(r["pred_signs"]), "gv": int(r["gold_signs"])}
        f = face(r["pid"], r["face"]) if isinstance(r["face"], str) else None
        by[r["pid"]].append({"line": r["gold_key"], "gv": int(r["gold_signs"]),
                             "lost_signs": int(r["gold_signs"] - r["matched_signs"]), "cause": LL.attribute(line, f)})
    out = []
    for r in sc.to_dict("records"):
        p = r["matched_pred"] / r["pred_signs"] if r["pred_signs"] else 0.0          # score.score's arithmetic
        rc = r["matched_visible"] / r["gold_visible"] if r["gold_visible"] else 0.0
        out.append({"pid": r["pid"], "f1": 2 * p * rc / (p + rc) if p + rc else 0.0, "gold_lines": ng.get(r["pid"], 0),
                    "lost": by[r["pid"]]})
    return out





def lost_lines(reg: Registry, run: str, *, frame: str, boot: int = 1000, seed: int = 2210) -> dict[str, Any]:
    """Lost gold lines per 100 gold lines by cause, bottom quarter by F1 against the rest, with the bootstrap CI of
    the excess: line_deficit.py's summary.json "per100" of one read, from the tables (the same rng seed). FRAME: the
    coordinates the edge causes are measured in (face_facts)."""
    from cuneiform import lineloss as LL
    tabs = lost_line_tablets(reg, run, frame=frame)
    bottom, rest = LL.quarters(tabs)
    return {"run": run, "frame": frame, "tablets": len(tabs), "bottom": len(bottom),
            "bottom_f1_max": round(bottom[-1]["f1"], 3),
            "per100": LL.excess(bottom, rest, boot, np.random.default_rng(seed))}


def collection_table(reg: Registry, run: str, min_n: int = 3) -> pd.DataFrame:
    """F1 by collection (photo_campaigns.py's by_collection, from the tables): the read's tablets grouped by the
    museum number's prefix (CDLI 2022 catalogue, photostats.collection_of), with the mean per-tablet F1, P, R, signs out
    per gold visible sign, and the photo measures of the photos table where the tablet has a photo in data/img
    (px_per_line, megapixels, relief, coherence, exposure). Groups of fewer than min_n tablets are left out."""
    from cuneiform.registry import photo_measures as PS
    reg.require_scored(run)
    df = reg.df(f"""SELECT s.pid, s.pred_signs, s.matched_pred, s.gold_visible, s.matched_visible, c.museum_no AS cat_no,
                          ph.px_per_line, ph.px_w, ph.px_h, ph.relief, ph.coherence, ph.exp_mean, ph.kind
                   FROM scores s LEFT JOIN catalogue c ON c.snapshot = '{PHOTO_SNAPSHOT}' AND c.pid = s.pid
                   LEFT JOIN photos ph ON ph.pid = s.pid WHERE s.run = ? ORDER BY s.pid""", [run])
    if df.empty:
        raise MissingInputError(subject=str(run), reason="no scored tablets")
    miss = df.loc[df["cat_no"].isna(), "pid"].tolist()
    if miss:
        raise MissingInputError(subject=str(run), reason=f"{len(miss)} tablets not in the CDLI {PHOTO_SNAPSHOT} catalogue "
                                                         f"(e.g. {miss[:3]})", ids=tuple(miss))
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in df.to_dict("records"):
        p = r["matched_pred"] / r["pred_signs"] if r["pred_signs"] else 0.0
        rc = r["matched_visible"] / r["gold_visible"] if r["gold_visible"] else 0.0
        groups.setdefault(PS.collection_of(r["cat_no"]), []).append({
            "f1": 2 * p * rc / (p + rc) if p + rc else 0.0, "precision": p, "recall": rc,
            "out_per_gold": r["pred_signs"] / max(1, r["gold_visible"]), "px_per_line": r["px_per_line"],
            "photo_mpix": r["px_w"] * r["px_h"] / 1e6 if pd.notna(r["px_w"]) else np.nan, "relief": r["relief"],
            "coherence": r["coherence"], "exp_mean": r["exp_mean"], "fatcross": float(r["kind"] == "fatcross")
            if isinstance(r["kind"], str) else np.nan})
    rows = []
    for k, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):          # largest first, as group_table
        if len(rs) < min_n:
            continue
        m = {f: round(float(np.nanmean([x[f] for x in rs])), 3) if any(pd.notna(x[f]) for x in rs) else None
             for f in rs[0]}
        rows.append({"run": run, "collection": k, "n": len(rs), **m,
                     "with_photo": sum(1 for x in rs if pd.notna(x["photo_mpix"]))})
    return pd.DataFrame(rows)


# ---- the corpus coverage view (reg.py coverage; IDEAS I-238) --------------------------------------------------------------
def line_set_rows(idx: Path, name: str) -> pd.DataFrame:
    """(line_set, pid, rows) of one line-strip training set (data/lines_*/index.jsonl)."""
    n: dict[str, int] = {}
    with open(idx, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                p = json.loads(ln)["pid"]
                n[p] = n.get(p, 0) + 1
    return pd.DataFrame([(name, p, k) for p, k in sorted(n.items())], columns=_cols("line_sets"))


def held_rows() -> list[tuple[str, str]]:
    """(id, set code) of every frozen-set tablet still held out (evalsets.guarded_ids: a released part is not)."""
    return sorted({(i, c) for c, _r, ids, _s in E.frozen_sets() for i in E.guarded_ids(c, ids)})


def exclusion_rows() -> list[tuple[str, str]]:
    """(id, why) of every training exclusion that is not a frozen-set tablet still held out (those are the view's
    held_out), each list with its own reason: the parts of evalsets.training_exclusions / text_exclusions that are not
    frozen sets, and the museum-number twins of the evaluation tablets. Released tablets (I-230) are not excluded."""
    frozen = {i for i, _c in held_rows()}
    rel = E.released_pids(training=True)     # a withdrawn release (compositions.WITHDRAWN_RELEASES) is excluded
    g = json.loads(E.bench("ob_genres_v0.json").read_text(encoding="utf-8"))
    near = E.near_copies_latest()
    lists = [
        ("in an evaluation list (eval_pids: test_holdout, tier B, the manifests, the split files)", E.eval_pids()),
        ("near-twin of an evaluation text (benchmark/near_twins_v0.txt, near_twins_nb_v0.txt)", E.near_twins()),
        (("near-twin of a carved-out test (ur3-test2, ob-letters-test, mb-kassite-val, mb-test2v2, nb-cdli-val, "
         "na-val, na-test, nb-cdli-test2)"),
         E.ur3_test2_twins() | E.ob_letters_test_twins() | E.mb_kassite_val_twins() | E.mb_test2v2_twins()
         | E.nb_cdli_val_twins() | E.na_sets_twins() | LS.nb_cdli_test2_twins(E.bench)),
        (f"near-copy of an evaluation text ({E.near_copies_rule(E.LATEST_NEAR_COPIES)})",
         set().union(set(), *(c for e, c in near.items() if e not in rel))),
        (f"museum-number twin of an evaluation tablet (benchmark/{E.MUSEUM_TWINS})",
         # a released tablet trains (I-230), so its other records do too (P269150, released mb-test, showed as
         # excluded through its eBL record CBS.14173; I-474)
         set().union(set(), *(c for e, c in E.museum_twins().items() if e not in rel))),
        ((f"possible other record of an evaluation object: a hedged join in an eBL note or CDLI's join information "
         f"(benchmark/{E.MUSEUM_TWINS} 'possible', IDEAS I-252)"),
         set().union(set(), *(c for e, c in E.museum_twins_possible().items() if e not in rel))),
        ("ob-genres tablet left out for a detail-only photo (benchmark/ob_genres_v0.json)",
         set(g.get("dropped_detail_photo_only") or [])),
        ((f"an evaluation tablet's same-object record (another id, museum twin, hedged join) or near-verbatim text "
          f"(frozen_relatives {SS.relatives_version()}, IDEAS I-474, cuneiform.leakguard: benchmark/guards/"
          f"{SS.RELATIVES[SS.relatives_version()]}, every id of it; out of training since 2026-12-05)"),
         SS.frozen_exclusions(E.bench)),
        ("a sealed set's tablet or relative: its other records, near-copies and compositions (cuneiform.sealedsets)",
         SG.exclusions()),
    ]
    return sorted({(i, why) for why, ids in lists for i in ids if i not in frozen and i not in rel})



CORPUS_SNAPSHOTS = ("2022", "2026")      # the corpus table's in_<s> / atf_signs_<s> columns name them
USABLE_KINDS = ("main", "detail", "lineart", "photo")
NO_CDLI = "no CDLI record"     # photo_kind of an eBL row with no CDLI number: no CDLI photo can be checked
# the period key of a group (reg.py coverage --by period, the viewer's period dimension): CDLI's catalogue period (an
# eBL row: eBL's script period); a CDLI record with none, the script period of its linked eBL fragments, marked
# "(eBL: ...)" so it is never read as CDLI's value; else "(none)"
PERIOD_KEY = ("coalesce(nullif(period, ''), CASE WHEN linked_ebl_period IS NOT NULL THEN '(eBL: ' || linked_ebl_period "
              "|| ')' END, '(none)')")


def attach_editions(df: pd.DataFrame) -> None:
    """Join the v1 OCR inventory after computing training eligibility from actual local text.

    ORACC project references alone are candidates. BDTNS numbers alone are catalogue links.
    Only checked readings count toward translit. Keep the CDLI and eBL counts intact.
    """
    from cuneiform.paths import repo_files as RF

    evidence = pd.read_csv(RF.benchmark_path("ocr_editions.tsv"), sep="\t", dtype=str).set_index(
        "id")
    if not evidence.index.is_unique:
        raise ConfigError(reason="duplicate tablet in the OCR edition inventory")
    is_cdli = df["id"].str.fullmatch(r"P[0-9]{6}")
    ids = df["id"].where(is_cdli == df["id_kind"].eq("cdli"))
    df["ocr_period"] = ids.map(evidence["period"])
    df["edition_source"] = ids.map(evidence["source"])
    df["oracc_projects"] = ids.map(evidence["oracc"])
    df["bdtns_id"] = ids.map(evidence["bdtns"])
    df["edition_reference"] = ids.map(evidence["edition_reference"])
    df["translit"] = df["translit"].fillna(df["edition_source"])
    df["edition_status"] = np.select(
        [df["translit"].notna(), df["oracc_projects"].notna() | df["edition_reference"].notna(),
         df["bdtns_id"].notna()],
        ["reading found", "possible edition", "catalogue link only"], default="no reading found")


def corpus_view(reg: Registry) -> pd.DataFrame:
    """The corpus table: one row per text, a CDLI P-number (in either snapshot's catalogue or ATF) or an eBL fragment
    whose CDLI number is in neither (or that has none). An eBL fragment carrying a P-number (the export's cdliNumber or
    the photo selections', evalsets.ebl_cdli_of) is that row's eBL record (ebl_ids: all of them, joined by "; ": an eBL
    id holds commas). A P-number known only from CDLI's asset list (333 on 2026-11-28) is no row; one an eBL fragment
    carries is reached through that fragment's row (ebl_cdli: N.3372 carries P278409, catalogued in neither snapshot).
      catalogue fields: the newest snapshot cataloguing the text (snapshot); an eBL row: eBL's script period and genre
      collection / collection_from: the catalogue's collection field, else the museum number's prefix
        (collection_of_rows, IDEAS I-246); object_type: the catalogue's (NULL on an eBL row)
      atf_*: the newest snapshot's ATF parse (corpus_atf; atf_signs_<s> each snapshot's); the language shares from it,
        else from the largest linked eBL text (lang_from says which): sux_share / akk_share of the tagged words,
        tagged_share the tagged share of all words
      photo_*: from photo_evidence only. main_photo / detail_photo yes | no (checked absent) | NULL (never checked);
        detail rejected (judged by eye); photo_kind the first of main, detail, lineart, photo (one we hold whose URL was
        not recorded), none (main and detail checked absent), NO_CDLI ("no CDLI record": an eBL row carrying no
        CDLI number (neither its own nor a photo selection's), so no CDLI photo to check; its eBL photo is ebl_photo), else unknown (never checked: a CDLI record,
        or the P-number an eBL row carries); photo_asset / lineart_asset: CDLI's 2026 asset records (not checks).
        ebl_photo: downloaded (an eBL photo on disk) | flag (eBL's hasPhoto) | NULL
      linked_ebl_period: a CDLI row's linked eBL fragments' script periods ("; "; eBL's "None" and blanks left out),
        for PERIOD_KEY: never written into period
      translit: cdli | ebl | both, or a confirmed external reading (edition_source); usable_photo: a photo kind of USABLE_KINDS or an eBL photo
      local status, of the text and every id linked to it (its eBL fragments; an eBL row's CDLI number): downloaded and
        local_photos (photo folders holding it), face_sets / line_sets (training sets holding it), held_out (frozen sets
        still holding it out), exclusion (exclusion_rows' reasons), dropped (IDEAS I-402: "dropped by <face set>:
        <reasons>" of every face build that was offered it and left it out, face_drops samples 0; I-412: and of the merged
        photo list train_ur3_d, whose merge refused it); status: held out |
        excluded | trained | dropped | free, the first that applies (a tablet a build left out with a reason is no free
        pair: before I-402 the routing skip of a multi-column tablet in a single-column build was silent and such
        tablets counted as new trainable pairs). status is what training holds: trained counts every face set, the
        pseudo-label ones too, so a trained text need not be transliterated. pseudo_face_sets: the face sets holding it
        whose texts are pseudo-labels (pseudo_sets: sealedsets.pseudo_labelled, their recorded teachers);
        backlog_status: status with the pseudo-labelled sets (their faces and their drops) left out, what the
        untransliterated backlog reads: a tablet trained only on a reader's own read of it still needs a draft (IDEAS
        I-544: before, the pseudo sets hid their tablets from new_photo_only). Not checked here (the censuses do it before a collection): museum-number keys
        beyond the frozen museum twins, and near-copies of evaluation texts not yet on a near-copy list.
      the honest count of new training data (IDEAS I-297; DEFINITIONS words each): photo_state (photo_states: confirmed
        | photo record, unconfirmed | no record, unchecked | checked, none | no CDLI record; one per text);
        reader_period (reader_period_of: the recipe period code of a period with a reader, else NULL); same_object_used
        (same_object_used: the trained or held-out other records of the same object of a free text with a usable photo);
        new_trainable: transliterated, status free, usable_photo, a tablet (TABLET_TYPES), reader_period set,
        same_object_used NULL (a new photo-text pair); new_photo_only: untransliterated, backlog_status free,
        usable_photo, a tablet, reader_period set, and no other record of the same object trained on gold text or held
        out (same_object_used over backlog_status): the backlog, pseudo-labelled tablets included."""
    from cuneiform import corpus as C
    if tuple(sorted(C.SNAPSHOTS)) != CORPUS_SNAPSHOTS:
        raise ValueError(f"corpus.SNAPSHOTS {sorted(C.SNAPSHOTS)} is not CORPUS_SNAPSHOTS {CORPUS_SNAPSHOTS}: the corpus "
                         "table's per-snapshot columns name them")
    con = reg.con
    con.register("_held", pd.DataFrame(held_rows(), columns=["id", "set_code"]))
    con.register("_excl", pd.DataFrame(exclusion_rows(), columns=["id", "why"]))
    con.register("_sel", pd.DataFrame(E.ebl_cdli_of().items(), columns=["ebl_id", "cdli"]))
    con.register("_pseudo", pd.DataFrame(pseudo_sets(reg), columns=["name"]))
    usable = ", ".join(f"'{k}'" for k in USABLE_KINDS)
    try:
        df = con.execute(f"""
        WITH cat AS (SELECT * FROM catalogue QUALIFY row_number() OVER (PARTITION BY pid ORDER BY snapshot DESC) = 1),
        inn AS (SELECT pid, bool_or(snapshot = '2022') AS in_2022, bool_or(snapshot = '2026') AS in_2026
                FROM (SELECT snapshot, pid FROM catalogue UNION SELECT snapshot, pid FROM corpus_atf) GROUP BY pid),
        atf AS (SELECT * FROM corpus_atf QUALIFY row_number() OVER (PARTITION BY pid ORDER BY snapshot DESC) = 1),
        atfs AS (SELECT pid, max(CASE WHEN snapshot = '2022' THEN signs END) AS s22,
                        max(CASE WHEN snapshot = '2026' THEN signs END) AS s26 FROM corpus_atf GROUP BY pid),
        ebl AS (SELECT * FROM ebl_fragments QUALIFY row_number() OVER (PARTITION BY ebl_id ORDER BY source) = 1),
        lnk AS (SELECT ebl_id, cdli FROM ebl WHERE cdli IS NOT NULL UNION SELECT ebl_id, cdli FROM _sel),
        att AS (SELECT l.ebl_id, l.cdli AS pid FROM lnk l JOIN inn ON inn.pid = l.cdli),
        rws AS (SELECT pid AS id, 'cdli' AS id_kind FROM inn
                UNION ALL SELECT ebl_id, 'ebl' FROM ebl WHERE ebl_id NOT IN (SELECT ebl_id FROM att)),
        mem AS (SELECT id, id AS m FROM rws UNION SELECT pid, ebl_id FROM att
                UNION SELECT r.id, l.cdli FROM rws r JOIN lnk l ON l.ebl_id = r.id WHERE r.id_kind = 'ebl'),
        ev AS (SELECT m.id, e.* EXCLUDE (id) FROM mem m JOIN photo_evidence e ON e.id = m.m),
        evg AS (SELECT id,
            bool_or(kind = 'asset_photo') AS photo_asset, bool_or(kind = 'asset_lineart') AS lineart_asset,
            CASE WHEN bool_or(kind = 'main' AND outcome = 'ok') THEN 'yes'
                 WHEN bool_or(kind = 'main' AND outcome = 'absent') THEN 'no' END AS main_photo,
            CASE WHEN bool_or(kind = 'detail' AND outcome = 'rejected') THEN 'rejected'
                 WHEN bool_or(kind = 'detail' AND outcome = 'ok') THEN 'yes'
                 WHEN bool_or(kind = 'detail' AND outcome = 'absent') THEN 'no' END AS detail_photo,
            CASE WHEN bool_or(kind = 'lineart' AND outcome = 'ok') THEN 'yes' END AS lineart,
            bool_or(kind = 'photo' AND outcome = 'ok') AS photo_unrecorded,
            bool_or(kind = 'ebl' AND outcome = 'ok' AND local) AS ebl_local,
            bool_or(local) AS downloaded,
            string_agg(DISTINCT CASE WHEN local THEN source END, ',' ORDER BY CASE WHEN local THEN source END)
                AS local_photos,
            string_agg(DISTINCT CASE WHEN kind IN ('main', 'detail', 'lineart', 'photo') THEN source END, ','
                       ORDER BY CASE WHEN kind IN ('main', 'detail', 'lineart', 'photo') THEN source END) AS photo_by
            FROM ev GROUP BY id),
        eg AS (SELECT m.id, string_agg(DISTINCT b.ebl_id, '; ' ORDER BY b.ebl_id) AS ebl_ids,
                      count(DISTINCT b.ebl_id) AS ebl_n, bool_or(b.has_photo) AS ebl_flag,
                      max(b.lines) AS ebl_lines, max(b.signs) AS ebl_signs,
                      string_agg(DISTINCT CASE WHEN trim(coalesce(b.script_period, '')) NOT IN ('', 'None')
                                 THEN trim(b.script_period) END, '; ') AS e_periods,
                      arg_max(b.words, coalesce(b.signs, -1)) AS e_words,
                      arg_max(b.sux_words, coalesce(b.signs, -1)) AS e_sux,
                      arg_max(b.akk_words, coalesce(b.signs, -1)) AS e_akk,
                      arg_max(b.other_words, coalesce(b.signs, -1)) AS e_oth
               FROM mem m JOIN ebl b ON b.ebl_id = m.m GROUP BY m.id),
        fs AS (SELECT m.id, string_agg(DISTINCT f.face_set, ',' ORDER BY f.face_set) AS face_sets,
                      string_agg(DISTINCT f.pseudo_set, ',' ORDER BY f.pseudo_set) AS pseudo_face_sets,
                      bool_or(f.pseudo_set IS NULL) AS gold_faces
               FROM mem m JOIN (SELECT DISTINCT face_set, pid, CASE WHEN face_set IN (SELECT name FROM _pseudo)
                                THEN face_set END AS pseudo_set FROM faces) f ON f.pid = m.m GROUP BY m.id),
        ls AS (SELECT m.id, string_agg(DISTINCT s.line_set, ',' ORDER BY s.line_set) AS line_sets,
                      bool_or(s.line_set NOT IN (SELECT name FROM _pseudo)) AS gold_lines
               FROM mem m JOIN line_sets s ON s.pid = m.m GROUP BY m.id),
        ho AS (SELECT m.id, string_agg(DISTINCT h.set_code, ',' ORDER BY h.set_code) AS held_out
               FROM mem m JOIN _held h ON h.id = m.m GROUP BY m.id),
        ex AS (SELECT m.id, string_agg(DISTINCT x.why, '; ' ORDER BY x.why) AS exclusion
               FROM mem m JOIN _excl x ON x.id = m.m GROUP BY m.id),
        fd AS (SELECT m.id, string_agg(DISTINCT 'dropped by ' || d.face_set || ': ' || d.reasons, '; '
                                       ORDER BY 'dropped by ' || d.face_set || ': ' || d.reasons) AS dropped,
                      bool_or(d.face_set NOT IN (SELECT name FROM _pseudo)) AS gold_dropped
               FROM mem m JOIN face_drops d ON d.pid = m.m WHERE d.samples = 0
               AND NOT {TD.not_dropped_sql('d.reasons')} AND d.reasons NOT LIKE 'not reproduced:%'
               GROUP BY m.id),
        j AS (
          SELECT r.id, r.id_kind,
            CASE WHEN r.id_kind = 'cdli' THEN cat.snapshot ELSE 'ebl' END AS snapshot,
            coalesce(inn.in_2022, false) AS in_2022, coalesce(inn.in_2026, false) AS in_2026,
            cat.designation, CASE WHEN r.id_kind = 'cdli' THEN cat.period ELSE eb.script_period END AS period,
            CASE WHEN r.id_kind = 'cdli' THEN cat.genre ELSE eb.genre END AS genre, cat.subgenre, cat.language,
            cat.provenience, CASE WHEN r.id_kind = 'cdli' THEN cat.museum_no ELSE eb.museum_no END AS museum_no,
            nullif(trim(cat.collection), '') AS cat_collection, nullif(trim(cat.object_type), '') AS object_type,
            atf.snapshot AS atf_snapshot, atf.lines AS atf_lines, atf.signs AS atf_signs, atf.visible AS atf_visible,
            atfs.s22 AS atf_signs_2022, atfs.s26 AS atf_signs_2026, atf.atf_lang, atf.error AS atf_error,
            CASE WHEN coalesce(atf.words, 0) > 0 THEN 'cdli' WHEN coalesce(eg.e_words, 0) > 0 THEN 'ebl' END
                AS lang_from,
            CASE WHEN coalesce(atf.words, 0) > 0 THEN atf.words ELSE eg.e_words END AS w,
            CASE WHEN coalesce(atf.words, 0) > 0 THEN atf.sux_words ELSE eg.e_sux END AS ws,
            CASE WHEN coalesce(atf.words, 0) > 0 THEN atf.akk_words ELSE eg.e_akk END AS wa,
            CASE WHEN coalesce(atf.words, 0) > 0 THEN atf.other_words ELSE eg.e_oth END AS wo,
            coalesce(evg.photo_asset, false) AS photo_asset, coalesce(evg.lineart_asset, false) AS lineart_asset,
            evg.main_photo, evg.detail_photo, evg.lineart,
            CASE WHEN evg.main_photo = 'yes' THEN 'main' WHEN evg.detail_photo = 'yes' THEN 'detail'
                 WHEN evg.lineart = 'yes' THEN 'lineart' WHEN evg.photo_unrecorded THEN 'photo'
                 WHEN evg.main_photo = 'no' AND evg.detail_photo IN ('no', 'rejected') THEN 'none'
                 WHEN r.id_kind = 'ebl' AND r.id NOT IN (SELECT ebl_id FROM lnk) THEN '{NO_CDLI}'
                 ELSE 'unknown' END AS photo_kind,
            evg.photo_by, eg.ebl_ids, coalesce(eg.ebl_n, 0) AS ebl_n,
            CASE WHEN r.id_kind = 'ebl' THEN eb.cdli END AS ebl_cdli,
            CASE WHEN r.id_kind = 'ebl' THEN eb.script_period END AS ebl_period,
            CASE WHEN r.id_kind = 'cdli' THEN eg.e_periods END AS linked_ebl_period,
            CASE WHEN r.id_kind = 'ebl' THEN eb.genre END AS ebl_genre,
            CASE WHEN evg.ebl_local THEN 'downloaded' WHEN eg.ebl_flag THEN 'flag' END AS ebl_photo,
            eg.ebl_lines, eg.ebl_signs,
            coalesce(evg.downloaded, false) AS downloaded, evg.local_photos, fs.face_sets, fs.pseudo_face_sets,
            ls.line_sets, ho.held_out, ex.exclusion, fd.dropped, coalesce(fs.gold_faces, false) AS gold_faces,
            coalesce(ls.gold_lines, false) AS gold_lines, coalesce(fd.gold_dropped, false) AS gold_dropped
          FROM rws r LEFT JOIN cat ON cat.pid = r.id AND r.id_kind = 'cdli' LEFT JOIN inn ON inn.pid = r.id
          LEFT JOIN atf ON atf.pid = r.id AND r.id_kind = 'cdli' LEFT JOIN atfs ON atfs.pid = r.id AND r.id_kind = 'cdli'
          LEFT JOIN ebl eb ON eb.ebl_id = r.id AND r.id_kind = 'ebl'
          LEFT JOIN evg ON evg.id = r.id LEFT JOIN eg ON eg.id = r.id LEFT JOIN fs ON fs.id = r.id
          LEFT JOIN ls ON ls.id = r.id LEFT JOIN ho ON ho.id = r.id LEFT JOIN ex ON ex.id = r.id
          LEFT JOIN fd ON fd.id = r.id)
        SELECT * EXCLUDE (w, ws, wa, wo, gold_faces, gold_lines, gold_dropped), w AS words,
          CASE WHEN ws + wa + wo > 0 THEN ws / (ws + wa + wo) END AS sux_share,
          CASE WHEN ws + wa + wo > 0 THEN wa / (ws + wa + wo) END AS akk_share,
          CASE WHEN w > 0 THEN (ws + wa + wo) / w END AS tagged_share,
          CASE WHEN coalesce(atf_signs, 0) > 0 AND coalesce(ebl_signs, 0) > 0 THEN 'both'
               WHEN coalesce(atf_signs, 0) > 0 THEN 'cdli' WHEN coalesce(ebl_signs, 0) > 0 THEN 'ebl' END AS translit,
          photo_kind IN ({usable}) OR ebl_photo IS NOT NULL AS usable_photo,
          CASE WHEN held_out IS NOT NULL THEN 'held out' WHEN exclusion IS NOT NULL THEN 'excluded'
               WHEN face_sets IS NOT NULL OR line_sets IS NOT NULL THEN 'trained'
               WHEN dropped IS NOT NULL THEN 'dropped' ELSE 'free' END AS status,
          CASE WHEN held_out IS NOT NULL THEN 'held out' WHEN exclusion IS NOT NULL THEN 'excluded'
               WHEN gold_faces OR gold_lines THEN 'trained' WHEN gold_dropped THEN 'dropped'
               ELSE 'free' END AS backlog_status
        FROM j ORDER BY id_kind, id""").df()
    finally:
        for t in ("_held", "_excl", "_sel", "_pseudo"):
            con.unregister(t)
    df["collection"], df["collection_from"] = collection_of_rows(df["cat_collection"], df["museum_no"])
    df = df.drop(columns=["cat_collection"])
    df["photo_state"] = photo_states(df)
    df["reader_period"] = reader_period_of(df)
    df["same_object_used"] = same_object_used(reg, df)
    shown = df["usable_photo"].fillna(False).astype(bool) & is_tablet(df) & df["reader_period"].notna()
    df["new_trainable"] = (shown & (df["status"] == "free") & df["same_object_used"].isna()
                           & df["translit"].notna())
    attach_editions(df)
    # the backlog: a pseudo-label (a reader's own read) is no transliteration, so pseudo-labelled sets do not count
    unread = same_object_used(reg, df, "backlog_status")
    df["new_photo_only"] = (shown & (df["backlog_status"] == "free") & pd.Series(unread, index=df.index).isna()
                            & df["translit"].isna())
    return df


def pseudo_sets(reg: Registry) -> list[str]:
    """The face and line sets (faces, face_drops and line_sets: data dirs under the registry's data root) whose texts
    are pseudo-labels, a model's reads of untransliterated photos (sealedsets.pseudo_labelled: their recorded teachers;
    a pseudo-marked dir without a record stops). A dir the tables name that is gone stops."""
    names = {r[0] for t, c in (("faces", "face_set"), ("face_drops", "face_set"), ("line_sets", "line_set"))
             for r in reg.con.execute(f"SELECT DISTINCT {c} FROM {t}").fetchall()}
    out: list[str] = []
    for n in sorted(names):
        d = reg.data / n
        if not d.is_dir():
            raise FileNotFoundError(f"{d}: a training set the registry's tables name is not under the data root")
        if SS.pseudo_labelled(d, E.repo_path):
            out.append(n)
    return out


# ---- the honest count of new training data (IDEAS I-297) ---------------------------------------------------------------
# photo_state: one value per text, from the photo columns (a partition; the first that applies)
PHOTO_CONFIRMED = "confirmed"                  # usable_photo: a checked or held CDLI photo of USABLE_KINDS, or an eBL photo
PHOTO_RECORD = "photo record, unconfirmed"     # never checked, but CDLI 2026 holds a photo asset record for it
PHOTO_UNCHECKED = "no record, unchecked"       # never checked and no photo asset record
PHOTO_ABSENT = "checked, none"                 # main and detail checked absent (photo_kind none), no eBL photo
PHOTO_STATES = (PHOTO_CONFIRMED, PHOTO_RECORD, PHOTO_UNCHECKED, PHOTO_ABSENT, NO_CDLI)
# The object types counted as a tablet (CDLI's object_type, exact): "tablet & envelope" is a tablet still in (or with)
# its envelope, whose tablet faces are what a photo shows and what training holds (1,126 trained on 2026-11-29);
# "envelope" alone, tags, bullae, cones, bricks, prisms, cylinders, seals and the rest are not. An eBL-only row (no CDLI
# record, so no object type) counts as a tablet: eBL's Fragmentarium catalogues tablet fragments. A CDLI record with
# no object type does not count.
TABLET_TYPES = ("tablet", "tablet & envelope")
# what reg.py coverage --kinds and the viewer say each of these counts mean (one line each, the same words in both)
DEFINITIONS = {
    "record": "photo record, unconfirmed: never checked, but CDLI 2026 holds a photo asset record; the record predicted "
              "a photo 94-100% of the time in the photo check (IDEAS I-281, I-299); unconfirmed",
    "unknown": "no record, unchecked: never checked and no CDLI photo asset record (4 of 300 sampled had a photo)",
    "unchecked": "never checked: photo record, unconfirmed + no record, unchecked; a low photo count in a row with a "
                 "high share means 'not looked', not 'absent'",
    "same_object_used": "free with a usable photo, but another record of the same object (a museum-number key shared "
                        "by the same-object rules v2 | v3: a CDLI duplicate, an eBL fragment) is trained or held out",
    "new_trainable": "new trainable: a new photo-text pair; transliterated, free (not trained, held out, excluded, or "
                     "offered to a face build and left out with a reason: dropped, I-402), "
                     "a confirmed usable photo, a tablet (tablet or tablet & envelope; an eBL fragment), a period with a "
                     "reader (benchmark/current_recipe.json), and not same_object_used",
    "new_photo_only": "new photo only: no reading found in checked sources, including the v1 edition inventory, and a "
                      "tablet trained only as a pseudo-label (a reader's own read) still counts (backlog_status)",
}


def photo_states(df: pd.DataFrame) -> list[str]:
    """PHOTO_STATES of each corpus row, the first that applies: confirmed (usable_photo), checked none (photo kind
    none), no CDLI record, photo record unconfirmed (photo kind unknown with a CDLI photo asset record), else no record
    unchecked."""
    out = []
    for up, kind, asset in zip(df["usable_photo"], df["photo_kind"], df["photo_asset"]):
        if bool(up):
            out.append(PHOTO_CONFIRMED)
        elif kind == "none":
            out.append(PHOTO_ABSENT)
        elif kind == NO_CDLI:
            out.append(NO_CDLI)
        elif kind != "unknown":
            raise ValueError(f"photo kind {kind!r} with no usable photo: photo_states knows none of it")
        else:
            out.append(PHOTO_RECORD if bool(asset) else PHOTO_UNCHECKED)
    return out


def reader_periods() -> dict[str, dict[str, str]]:
    """{"cdli": {CDLI catalogue period: code}, "ebl": {eBL script period: code}} of benchmark/current_recipe.json's
    periods (the periods with a reader): every corpus string cuneiform.periods gives each, so OB's "Early Old
    Babylonian" is OB's as in its word pairs, sign LMs and training sets (IDEAS I-541 survey (a)); a missing or
    malformed recipe stops (recipe.load)."""
    from cuneiform import periods as PER, recipe as RP
    codes = RP.load()["periods"]
    return {kind: {s: c for c in codes for s in getattr(PER.get(c), kind)} for kind in ("cdli", "ebl")}


# Periods whose eBL script outranks the catalogue period of the CDLI record of the same object (owner 6a, 2026-12-07,
# IDEAS I-541): a fragment eBL reads as Late Babylonian or Persian script (Hellenistic and Parthian are Late
# Babylonian's too) is that period's under D3, whatever date the CDLI record gives, so no reader of another period
# takes it.
SCRIPT_OVER_DATE = _PER.SCRIPT_OVER_DATE


def reader_period_of(df: pd.DataFrame) -> list[str | None]:
    """The recipe period code of each row whose period has a reader (reader_periods): a CDLI record's catalogue period
    among a recipe period's CDLI strings, an eBL row's script period among its eBL strings, or, for a CDLI record with
    no period, its linked eBL fragments' script period when that is exactly one such eBL string (PERIOD_KEY's
    "(eBL: ...)" rows); else None. A CDLI record linked to a fragment of a SCRIPT_OVER_DATE script is None (that
    period's, which has no reader). The rows' id_kind decides which strings apply (a missing column stops)."""
    from cuneiform import periods as PER
    rp = reader_periods()
    later = {s for c in SCRIPT_OVER_DATE for s in PER.get(c).ebl}
    out = []
    for kind, raw_p, raw_lp in zip(df["id_kind"], df["period"], df["linked_ebl_period"], strict=True):
        if kind not in rp:
            raise ValueError(f"corpus row id_kind {kind!r}: reader_period_of knows {sorted(rp)}")
        p = raw_p.strip() if isinstance(raw_p, str) else ""
        lp = raw_lp.strip() if isinstance(raw_lp, str) else ""
        if p not in later and {s.strip() for s in lp.split(";")} & later:
            out.append(None)
        else:
            out.append(rp[kind].get(p) if p else rp["ebl"].get(lp))
    return out


def is_tablet(df: pd.DataFrame) -> pd.Series:
    """TABLET_TYPES: a CDLI object type of the list, or an eBL-only row."""
    return df["object_type"].isin(TABLET_TYPES) | (df["id_kind"] == "ebl")


def record_keys(museum_nos: Iterable[str | None], designations: Iterable[str | None],
                ebl_ids: Iterable[str | None]) -> set[str]:
    """The same-object keys of one record: museum_keys_v2 (tagged "2:") and object_keys_v3 of each museum number (every
    CDLI snapshot's), the v3 keys of each designation less those of a collection its museum numbers already name
    (same_object_v3.Index's rule: "N 6257 | MSL 10, 120 F, N 6527" is a typo on one side, not a second object), and
    both of each eBL id (dots as spaces for v2). Not v1: the training guards add it (exclusion only grows), but as a
    count it folds other objects together (2026-11-29 sample of 40: "Rm 587" ~ "Rm-IV.587", "Rm 265" ~ "Rm 2, 265",
    "BdI A 21" ~ "BdI C 21", "Ist Ni 3856" ~ "Ist L 3856", "K 12000bb" ~ "K 12000", "N 6064" ~ "N 6064bis"), the
    known v1 flaws museum_twins_strict leaves out."""
    out: set[str] = set()
    v3m: set[str] = set()
    for m in museum_nos:
        if isinstance(m, str) and m.strip():
            out |= {f"2:{k}" for k in E.museum_keys_v2(m)}
            if re.search(r"\d", m):
                v3m |= E.object_keys_v3(m)
    cls = {k.split("|")[0] for k in v3m}
    for d in designations:
        if isinstance(d, str) and re.search(r"\d", d):
            v3m |= {k for k in E.object_keys_v3(d) if k.split("|")[0] not in cls}
    for e in ebl_ids:
        if isinstance(e, str) and e.strip():
            out |= {f"2:{k}" for k in E.museum_keys_v2(e.replace(".", " "))} | E.object_keys_v3(e)
    return out | v3m


def object_key_rows(snapshot: str, recs: pd.DataFrame) -> pd.DataFrame:
    """object_keys rows (snapshot, rid, key) of one CDLI snapshot's catalogue (pid, museum_no, designation) or of the
    eBL fragments (snapshot "ebl": pid the eBL id, its museum number; the id is read as an eBL id too)."""
    out = []
    for rid, m, d in recs[["pid", "museum_no", "designation"]].itertuples(index=False):
        ks = record_keys([m], [d], [rid]) if snapshot == "ebl" else record_keys([m], [d], [])
        out += [(snapshot, rid, k) for k in sorted(ks)]
    return pd.DataFrame(out, columns=[c for c, _ in TABLES["object_keys"]])


def same_object_used(reg: Registry, df: pd.DataFrame, status: str = "status") -> list[str | None]:
    """For each free corpus row with a usable photo (the rows new_trainable reads; None on every other row): the ids
    of the other rows, trained or held out, that share a same-object key with it, joined by "; " with their status
    ("P123456 (trained)"), else None. A row's keys (object_keys, record_keys: v2 museum keys and SAME_OBJECT_RULE v3
    over museum numbers, designations and eBL ids) are those of its own record (a CDLI record: the newest snapshot
    cataloguing it, as its catalogue fields) and of the eBL fragments linked to it (ebl_ids). An eBL fragment carrying
    the row's CDLI number is the row itself (its status already counts it), so what this adds is the other records: a
    second P-number of the same museum number, an eBL fragment no CDLI number ties to the record. Not read: eBL notes'
    joins and the hedged links (benchmark/museum_key_twins_v4.json 'possible' holds them for the evaluation tablets
    only). STATUS: the status column read (status; backlog_status for new_photo_only, where a record trained only as a
    pseudo-label is not used)."""
    up = df["usable_photo"].fillna(False).astype(bool)
    scope = df.loc[((df[status] == "free") & up) | df[status].isin(("trained", "held out")),
                   ["id", "ebl_ids", status]].rename(columns={status: "status"}).assign(cand=lambda x: x["status"] == "free")
    con = reg.con
    con.register("_scope", scope)
    try:
        hit = dict(con.execute("""
            WITH m AS (SELECT id, id AS rid FROM _scope
                       UNION SELECT id, unnest(string_split(ebl_ids, '; ')) FROM _scope WHERE ebl_ids IS NOT NULL),
            ok AS (SELECT rid, key FROM object_keys QUALIFY snapshot = max(snapshot) OVER (PARTITION BY rid)),
            k AS (SELECT DISTINCT m.id, ok.key FROM m JOIN ok USING (rid))
            SELECT c.id, string_agg(DISTINCT u.id || ' (' || us.status || ')', '; '
                                    ORDER BY u.id || ' (' || us.status || ')')
            FROM k c JOIN _scope cs ON cs.id = c.id AND cs.cand
            JOIN k u ON u.key = c.key AND u.id <> c.id JOIN _scope us ON us.id = u.id AND NOT us.cand
            GROUP BY c.id""").fetchall())
    finally:
        con.unregister("_scope")
    return [hit.get(i) for i in df["id"]]


def collection_of_rows(cat_collection: Iterable[object], museum_no: Iterable[object]) -> tuple[list, list]:
    """The corpus table's collection (where a text is held, IDEAS I-246) and where it was read from: the CDLI
    catalogue's collection field where it is filled ("British Museum, London, UK"), else the museum number's prefix
    (photostats.collection_of, I-222's rule: "CBS 01234" -> "CBS", an eBL "BM.47185" -> "BM"), else NULL. So a value
    is either a catalogue name or a prefix; collection_from says which ("catalogue" | "museum_no" | NULL)."""
    from cuneiform.registry import photo_measures as PS
    col, how = [], []
    for c, m in zip(cat_collection, museum_no):
        if isinstance(c, str) and c.strip():
            col.append(c.strip()); how.append("catalogue")
        elif isinstance(m, str) and PS.collection_of(m):
            col.append(PS.collection_of(m)); how.append("museum_no")
        else:
            col.append(None); how.append(None)
    return col, how


COVERAGE_COLS = ("texts", "transliterated", "usable_photo", "both", "trained", "held_out", "excluded", "dropped",
                 "free")
COVERAGE_KINDS = ("main", "detail", "lineart", "photo", "ebl", "none", "no_cdli", "record", "unknown", "unchecked")
# with --kinds, after the photo kinds (IDEAS I-297): DEFINITIONS says what each counts
COVERAGE_NEW = ("same_object_used", "new_trainable", "new_photo_only")
# the row condition of a --kinds column that is not photo_kind = <its name> (the viewer's measures use the same)
COVERAGE_COND = {
    "ebl": f"photo_kind NOT IN ({', '.join(repr(x) for x in USABLE_KINDS)}) AND ebl_photo IS NOT NULL",
    "no_cdli": f"photo_kind = '{NO_CDLI}'",
    "record": f"photo_state = '{PHOTO_RECORD}'",
    "unknown": f"photo_state = '{PHOTO_UNCHECKED}'",
    "unchecked": f"photo_state IN ('{PHOTO_RECORD}', '{PHOTO_UNCHECKED}')",
    "same_object_used": "same_object_used IS NOT NULL",
    "new_trainable": "new_trainable",
    "new_photo_only": "new_photo_only",
}


def coverage(reg: Registry, by: str = "period", period: str | None = None, genre: str | None = None,
             snapshot: str | None = None, kinds: bool = False, views: bool = False) -> pd.DataFrame:
    """reg.py coverage: per group (by period | genre | language) of the corpus table's rows (filtered by period, genre:
    exact, case-insensitive; snapshot: 2022 | 2026 the texts that snapshot holds, ebl the eBL-only rows): texts,
    transliterated (translit), with a usable photo, both, then the local status of all the group's texts: trained,
    held out, excluded, dropped (status; I-402: offered to a face build and left out with a reason), and free: both
    and status free. kinds: the texts by photo kind (ebl: an eBL photo and
    no CDLI one of USABLE_KINDS; no_cdli: photo kind NO_CDLI; record and unknown: photo_state photo record unconfirmed
    and no record unchecked, so an unknown text with an eBL photo is under ebl only; unchecked: the two), then
    COVERAGE_NEW (same_object_used, new_trainable; DEFINITIONS). views (builds the photos table: data/img photos
    measured, minutes cold): of the main photos, those of data/img that show several views (fatcross) or one
    (one_view). The period key is PERIOD_KEY (a CDLI record with no period: "(eBL: <its linked fragments' period>)")."""
    if by not in ("period", "genre", "language"):
        raise ValueError(f"--by {by}: period, genre or language")
    where, args = [], []
    for col, v in (("period", period), ("genre", genre)):
        if v is not None:
            where.append(f"lower(coalesce({col}, '')) = lower(?)")
            args.append(v)
    if snapshot is not None:
        if snapshot not in (*CORPUS_SNAPSHOTS, "ebl"):
            raise ValueError(f"--snapshot {snapshot}: one of {', '.join((*CORPUS_SNAPSHOTS, 'ebl'))}")
        where.append("id_kind = 'ebl'" if snapshot == "ebl" else f"in_{snapshot}")
    w = f"WHERE {' AND '.join(where)}" if where else ""
    kind_cols = ""
    if kinds:
        kind_cols = "".join(f", count(*) FILTER (WHERE {COVERAGE_COND.get(k, f'photo_kind = {k!r}')}) AS {k}"
                            for k in (*COVERAGE_KINDS, *COVERAGE_NEW))
    views_join = views_cols = ""
    if views:
        reg.ensure("photos")
        views_join = "LEFT JOIN (SELECT pid, any_value(kind) AS layout FROM photos GROUP BY pid) ph ON ph.pid = c.id"
        views_cols = (", count(*) FILTER (WHERE photo_kind = 'main' AND ph.layout = 'fatcross') AS fatcross"
                      ", count(*) FILTER (WHERE photo_kind = 'main' AND ph.layout = 'main') AS one_view")
    key = PERIOD_KEY if by == "period" else f"coalesce(nullif({by}, ''), '(none)')"
    df = reg.df(f"""SELECT {key} AS {by}, count(*) AS texts,
        count(*) FILTER (WHERE translit IS NOT NULL) AS transliterated,
        count(*) FILTER (WHERE usable_photo) AS usable_photo,
        count(*) FILTER (WHERE translit IS NOT NULL AND usable_photo) AS both,
        count(*) FILTER (WHERE status = 'trained') AS trained, count(*) FILTER (WHERE status = 'held out') AS held_out,
        count(*) FILTER (WHERE status = 'excluded') AS excluded, count(*) FILTER (WHERE status = 'dropped') AS dropped,
        count(*) FILTER (WHERE status = 'free' AND translit IS NOT NULL AND usable_photo) AS free{kind_cols}{views_cols}
        FROM corpus c {views_join} {w} GROUP BY 1 ORDER BY texts DESC, 1""", args)
    if df.empty and (period or genre):
        raise CuneiformError(reason=f"no corpus text has "
                                    f"{' and '.join(f'{k} {v!r}' for k, v in (('period', period), ('genre', genre)) if v)}"
                                    f" (reg.py coverage --by {'period' if period else 'genre'} lists them)")
    return df
