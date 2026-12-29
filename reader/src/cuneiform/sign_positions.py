"""Sign positions in two named frames (I-600, I-610). RAW: the reader's emissions as it wrote them (sign_xy). PHOTO:
physical photo coordinates through a calibration profile, valid only for the read it was fit on.

A caller says which frame it wants: raw(run) or photo(run, data). Either gives a Conversion whose lines() returns
display copies in which every line carries position_frame ("raw" or "photo") and display_xy (None where the frame has
no position: position_reason says why; raw_reason says why a line photo() was asked for stays raw). points() reads them back and refuses a line nobody converted, so no consumer can take raw emissions for
photo coordinates by default. A line converted once is refused a second time, so a profile is never applied twice.
The prediction's own sign_xy is never changed.

photo() keeps the raw emission, labelled raw with the reason, for a read before config.json, a reader with no profile
for its period, face-local crops and lines not in the photo frame: never silently corrected. A profile registered
for the reader and period whose recorded fit (FITS) differs from the read in decoder, alignment, crop preprocessing,
scale or detector stops with ProfileMismatch (rule 4). Conversion.provenance records what was converted and how."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

from cuneiform import detr_inputs as DI
from cuneiform import facecrops as FC
from cuneiform import ondisk as OD
from cuneiform import photo_identity as PI
from cuneiform import recipebehaviour as RB

if TYPE_CHECKING:
    from cuneiform.release import files as F

RAW, PHOTO = "raw", "photo"
FRAME = PI.POSITION_FRAME            # the key every converted line carries
RAW_REASON = "raw_reason"           # why a line a PHOTO conversion was asked for keeps its raw emission


class ProfileMismatch(ValueError):
    """A profile exists for the reader and period, but the read differs from the one it was fit on."""


@dataclass(frozen=True)
class Calibration:
    """Translation in median detector heights, in the original photo axes."""
    version: str
    period: str
    dx: float
    dy: float
    snap_radius: float | None


@dataclass(frozen=True)
class ReadProvenance:
    """What a read's emissions depend on, from its config.json: the reader's weights, period, crop route, scale,
    detector, decoder (config "decoding") and alignment (the decode_witness version that places each sign's frame)."""
    checkpoint_sha1: str | None
    period: str | None
    crop: str
    scale: str | None
    detector_sha1: str | None
    decoder: str | None
    alignment: str

    @classmethod
    def of(cls, cfg: OD.RunConfig) -> ReadProvenance:
        d = cfg.as_dict()
        env = cfg.env or {}
        scale = f"{env['NSCALE']} {env.get('DETR_K', '')}".strip() if "NSCALE" in env else None
        return cls(cfg.model_sha1, env.get("READ_PERIOD"), FC.crop_route_label(FC.crop_route_of(d)), scale,
                   (d.get("detr_inputs") or {}).get("checkpoint_sha1"), d.get("decoding"), RB.decode_witness_of(d))


# Fit on unique high-confidence label pairs on even-numbered pilot Ur III tablets (F-0263).
# The key is the reader weights' SHA-1. Never transfer an offset by period or architecture.
PROFILES = {
    "217d309c5bad44be9c1b4145298928a2984ddfd4": Calibration("ur3-photo-v1", "ur3", .558, -.990, .75),
}
# The read each profile was fit on (backlog-ur3.mp-face-30.i544): a read that differs in any field stops.
FITS = {
    "ur3-photo-v1": ReadProvenance("217d309c5bad44be9c1b4145298928a2984ddfd4", "ur3", "live-v1", "detr 1.0",
                                   "7ba7893b60009c42230946840b598c4d36d28530", "beam + sign LM", "off"),
}

# F-0677/F-0678: fixed translation checked on selected validation matches only. Never selected by weights alone.
_W = FITS["ur3-photo-v1"]
_WITNESS = Calibration("ur3-witness-v1-nosnap", "ur3", .558, -.990, None)


def _check_witness(run: Path, cfg: OD.RunConfig) -> None:
    d = cfg.as_dict()
    route = FC.crop_route_of(d)
    env = cfg.env or {}
    identity = dict(model_sha1=_W.checkpoint_sha1, weights_vocab_sha1="f41006179f0d433c6f21ae323244d418b2342fda",
                    decoding=_W.decoder, decode_witness="v1", lm_sha1="4ba218bef44d80af3e8745eb4f02ff0785d42bc7",
                    alpha=.3, beta=1., blank=0.)
    if RB.calibration_input(d) != identity:
        raise ProfileMismatch(f"{run}: {_WITNESS.version} requires the validation reader, vocabulary and decoder/LM")
    behaviour = (cfg.pipeline or {}).get("behaviour") or {}
    if (route.get("route") != "live" or route.get("live_crop") != "v1" or route.get("jpeg_quality") != 95
            or (route.get("view_filter") or {}).get("version") != "v0" or env.get("COLUMNS") not in (None, "")
            or behaviour.get("view_filter") != "v0" or behaviour.get("decode_witness") != "v1"
            or not PI.records_inputs(route)):
        raise ProfileMismatch(f"{run}: {_WITNESS.version} requires live-v1 q95, view filter v0, no columns "
                              "and recorded input hashes")


@dataclass(frozen=True)
class Box:
    label: str
    x: float
    y: float
    height: float
    score: float


def _detector(path: Path, crop: list[int], pred: dict[str, Any], face: str,
              legacy: bool) -> tuple[dict[str, Any], list[Box]]:
    x0, y0, x1, y1 = crop
    data = path.read_bytes()
    # Even without snapping, median detector height determines every point's translation.
    if not legacy or PI.INPUTS_KEY in pred:
        proof = PI.input_proven(pred, PI.DETECTOR, face, hashlib.sha256(data).hexdigest())
        if proof is not True:
            why = "missing" if proof is None else "mismatched"
            raise ValueError(f"{path}: {why} detector SHA-256 for {face}")
    rec = json.loads(data)
    if (rec["width"], rec["height"]) != (x1 - x0, y1 - y0) or rec[DI.CKPT_FIELD] != DI.CKPT_SHA1:
        raise ValueError(f"{path}: detector checkpoint or crop dimensions differ from the read")
    boxes = []
    for x, y, w, h, label, score in rec["boxes"]:
        if not (all(map(math.isfinite, (x, y, w, h))) and w > 0 and h > 0 and .3 <= score <= 1):
            raise ValueError(f"{path}: invalid detector box")
        boxes.append(Box(label, x0 + x + w / 2, y0 + y + h / 2, h, score))
    return rec, boxes


def _boxes(path: Path, crop: list[int], pred: dict[str, Any], face: str, legacy: bool) -> list[Box]:
    return _detector(path, crop, pred, face, legacy)[1]


def _standard_boxes(path: Path, crop: list[int], pred: dict[str, Any], face: str) -> list[Box] | None:
    """None denotes a verified rescue-scale face outside the private profile's evidence."""
    rec, boxes = _detector(path, crop, pred, face, legacy=False)
    if rec.get("score_thr") != .3 or rec.get("backend") != "transformers":
        raise ValueError(f"{path}: incompatible detector threshold or backend")
    if rec.get("test_scale") == list(DI.REDETECT_SCALE):
        return None
    if rec.get("test_scale") != list(DI.BASE_SCALE):
        raise ValueError(f"{path}: missing or unknown detector test_scale")
    return boxes


def _shift(value: float, delta: float, low: int, high: int) -> float:
    """Near the crop edge, limit a shift to half the remaining space to avoid piling dots on the border."""
    return value + max((low - value) / 2, min(delta, (high - value) / 2))


def _align(lines: list[dict[str, Any]], boxes: list[Box], profile: Calibration, crop: list[int]) -> None:
    """Modify display copies only. A repeated label never competes for a single detection."""
    left, top, right, bottom = crop
    scale = median(b.height for b in boxes)
    counts = Counter(k for line in lines for k in line["atf"].split())
    for line in lines:
        points, sources = [], []
        for label, (raw_x, raw_y), conf in zip(line["atf"].split(), line["sign_xy"], line["sign_conf"], strict=True):
            x, y = raw_x + scale * profile.dx, raw_y + scale * profile.dy
            source = "calibrated"
            if profile.snap_radius is not None and conf >= .85 and counts[label] == 1:
                nearby = [b for b in boxes if b.label == label and b.score >= .8
                          and math.hypot(b.x - x, b.y - y) < profile.snap_radius * scale]
                if len(nearby) == 1:
                    x, y = nearby[0].x, nearby[0].y
                    source = "detector"
            if source == "calibrated":
                x = _shift(raw_x, scale * profile.dx, left, right)
                y = _shift(raw_y, scale * profile.dy, top, bottom)
            points.append([round(x, 1), round(y, 1)])
            sources.append(source)
        # One point per sign is part of the release contract. Dropping a point would shift later indices.
        if any(not (left <= x < right and top <= y < bottom) for x, y in points):
            line.update(display_xy=None, position_reason="position outside the face")
        else:
            line.update(display_xy=points, position_sources=sources)


def _copy(xy: list[list[float]] | None) -> list[list[float]] | None:
    return [list(p) for p in xy] if xy is not None else None


def points(line: dict[str, Any]) -> tuple[str, list[list[float]] | None]:
    """(frame, positions) of a converted line. An unconverted line stops: the caller must choose raw() or photo()."""
    return PI.display_points(line)


@dataclass(frozen=True)
class Conversion:
    """One run's conversion. frame: RAW or PHOTO; read: the read's provenance (None before config.json); profile: the
    calibration applied (PHOTO only); note: why a requested PHOTO conversion keeps raw emissions; snap: whether a
    confident unique sign may move onto its matching detection (False keeps the profile's translation only, so no
    position rests on detector agreement); directory: the read's detector boxes (PHOTO only)."""
    frame: str
    read: ReadProvenance | None
    profile: Calibration | None = None
    note: str | None = None
    snap: bool = True
    directory: Path | None = None
    legacy_boxes: bool = False  # historical research without detector hashes; releases require a pinned replay

    @property
    def provenance(self) -> dict[str, Any]:
        """What was converted and how: the frame, the profile version (None for raw), the crop transform, the read's
        provenance."""
        return {"frame": self.frame, "profile": self.profile.version if self.profile else None,
                "crop_transform": ("photo pixels; each face clamped to the read's recorded crop (pred crops.faces)"
                                   if self.profile else "none: the emissions as written, in their xy_frame"),
                "snap": self.snap if self.profile else None, "note": self.note, "legacy_boxes": self.legacy_boxes,
                "read": asdict(self.read) if self.read else None}

    def lines(self, pid: str, pred: dict[str, Any], *, viewer: bool = False) -> list[dict[str, Any]]:
        """Display copies of PRED's lines in this frame. Only ordinary photo faces with a known scale are calibrated;
        an unsupported face keeps display_xy None with position_reason. VIEWER: missing detector data marks the face
        unavailable instead of stopping."""
        if any(FRAME in line or "display_xy" in line for line in pred["lines"]):
            raise ValueError(f"{pid}: sign positions already converted; a profile is never applied twice")
        result = [dict(line) for line in pred["lines"]]
        if self.profile is None:
            for line in result:
                line.update({FRAME: RAW, "display_xy": _copy(line.get("sign_xy"))})
                if self.note is not None and line.get("sign_xy"):
                    line[RAW_REASON] = self.note
            return result
        for line in result:
            self._label(line, self.profile)
        for face in ("obverse", "reverse"):
            group = [line for line in result if line.get("surface") == face and line.get("sign_xy")
                     and line[FRAME] == PHOTO]
            if group:
                self._face(pid, pred, face, group, viewer)
        return result

    @staticmethod
    def _label(line: dict[str, Any], profile: Calibration) -> None:
        """A line's frame under a PHOTO conversion: photo (positions to come, or None), or raw with the reason."""
        line.update({FRAME: PHOTO, "display_xy": None})
        if line.get("sign_xy") and line.get("xy_frame") != PHOTO:
            line.update({FRAME: RAW, "display_xy": _copy(line["sign_xy"]),
                         RAW_REASON: f"emission frame {line.get('xy_frame') or 'not recorded'}, "
                                     f"not the photo frame {profile.version} was fit in"})
        elif line.get("sign_xy") and line.get("surface") not in ("obverse", "reverse"):
            line["position_reason"] = f"no calibrated position on the {line.get('surface')}"

    def _face(self, pid: str, pred: dict[str, Any], face: str, group: list[dict[str, Any]], viewer: bool) -> None:
        """Calibrate one face's photo-frame lines, or give each the reason the face has no positions."""
        if self.profile is None:
            raise ValueError(f"{pid}: a photo conversion without a profile")
        profile = self.profile if self.snap else replace(self.profile, snap_radius=None)
        reason = None
        if any(b.startswith(face + ":") for b in pred.get("faces_banded", [])) or any(
                str(line["column"]) != "0" for line in group):
            reason = "banded or multi-column face"
        elif self.directory is None:
            raise ValueError(f"{pid}: a photo conversion without the read's detector boxes")
        else:
            crop = pred["crops"]["faces"][face]
            try:
                path = self.directory / f"{pid}_{face[0]}.json"
                boxes = (_standard_boxes(path, crop, pred, face) if profile == _WITNESS else
                         _boxes(path, crop, pred, face, self.legacy_boxes and not viewer))
            except (OSError, KeyError, TypeError, ValueError) as exc:
                if not viewer:
                    raise
                boxes, reason = [], f"{face} detector data unavailable ({type(exc).__name__})"
            if boxes is None:
                reason = "no calibrated positions at rescue scale"
            elif reason is None and len(boxes) < DI.MIN_BOXES:
                reason = "insufficient detector boxes"
            elif reason is None:
                _align(group, boxes, profile, crop)
        for line in group if reason is not None else ():
            line.update(position_reason=reason)


def raw(run: Path) -> Conversion:
    """The reader's emissions as written, labelled raw: the historical replay and the uncalibrated path."""
    cfg = OD.RunConfig.read_if(run / "config.json")
    return Conversion(RAW, ReadProvenance.of(cfg) if cfg is not None else None)


def why_no_profile(read: ReadProvenance | None, code: str) -> str:
    """Why photo() kept READ raw (no profile applies), for a release's refusal (I-689); CODE: the release period."""
    if read is None or read.checkpoint_sha1 in (None, ""):
        return "the read records no reader"
    sha, period = read.checkpoint_sha1[:10], read.period or "not recorded"
    profile = PROFILES.get(read.checkpoint_sha1)
    if profile is None:
        return f"reader {sha} has no position profile (read period {period})"
    if read.period != profile.period:
        return (f"reader {sha}'s position profile {profile.version} is fit for period {profile.period}, not read "
                f"period {period} (release period {code})")
    return f"the read used {read.crop} crops, and {profile.version} was fit in photo coordinates"


def photo(run: Path, data: Path, *, snap: bool = True, private_ur3: bool = False) -> Conversion:
    """Physical photo coordinates where a profile fit on this exact read applies, else raw emissions labelled raw with
    the reason (an unknown reader is never corrected). A profile for the reader and period that was fit on a
    different decoder, alignment, crop preprocessing, scale or detector stops with ProfileMismatch.
    Private Ur III requires an exact match and never snaps or falls back to raw."""
    cfg = OD.RunConfig.read_if(run / "config.json")
    if cfg is None or cfg.model_sha1 is None:
        if private_ur3:
            raise ProfileMismatch(f"{run}: {_WITNESS.version} requires a recorded reader")
        return Conversion(RAW, None, note="no position profile: the read records no reader")
    if private_ur3:
        _check_witness(run, cfg)
    read = ReadProvenance.of(cfg)
    profile = _WITNESS if private_ur3 else PROFILES.get(cfg.model_sha1)
    if profile is None or (not private_ur3 and read.period != profile.period):
        return Conversion(RAW, read, note=f"no position profile for reader {cfg.model_sha1[:10]} in period "
                                          f"{read.period or 'not recorded'}")
    if read.crop.startswith("saved"):
        return Conversion(RAW, read, note=f"face-local crops ({read.crop}): {profile.version} was fit in photo "
                                          f"coordinates")
    fit = replace(_W, alignment="v1") if private_ur3 else FITS[profile.version]
    differ = [f"{f.name} {getattr(read, f.name)!r} (fit on {getattr(fit, f.name)!r})" for f in fields(fit)
              if getattr(read, f.name) != getattr(fit, f.name)]
    if differ:
        raise ProfileMismatch(f"{run}: position profile {profile.version} does not apply to this read: "
                              + "; ".join(differ) + ". Refit the profile on this read, or ask for raw positions")
    env = cfg.env or {}
    inputs = cfg.as_dict()["detr_inputs"]
    folder = Path(env["DETR_DIR"])
    if folder != Path(inputs["dir"]) or folder.parent.parts != ("data", "ext", "detr_out"):
        raise ValueError(f"{run}: inconsistent detector inputs for sign positions")
    route = FC.crop_route_of(cfg.as_dict())
    if PI.INPUTS_KEY in route and not PI.records_inputs(route):
        raise ProfileMismatch(f"{run}: unknown detector input record version")
    return Conversion(PHOTO, read, profile, snap=snap and not private_ur3, directory=data / folder.relative_to("data"),
                      legacy_boxes=PI.INPUTS_KEY not in route)


# I-689: existing public coordinates can be reproduced without claiming the detector bytes are known.
# Independent pins from notebook/reports/I-661_exposure.md. The configuration selects just one period and run.
LEGACY_CONFIG = "4d8569feb3bd6142f9b4d9a6fa79b9b7771abfecc3a5b4370abdf81c184565db"
_LEGACY_PREDS = "fc8688a5998c292df00ca4205d07d739bd6306497e261b45581d4ffddbd1f79b"
_LEGACY_TABLES = {
    "tablets": "059f7adf1495fba0ca70edff849a1bc57340226a6746832f359df3c51d3d3bb6",
    "lines": "0595fe103e8e208649b64a39265927e03813399f6ac5a27a4509617a1d91a384",
}


def _archived(folder: Path, table: str, columns: list[str]) -> list[dict[str, Any]]:
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    path = folder / f"{table}.parquet"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _LEGACY_TABLES[table]:
        raise ValueError(f"{path}: historical table SHA-256 mismatch")
    return pq.read_table(pa.BufferReader(data), columns=columns).to_pylist()


def release_positions(display: Conversion, data: Path, run: Path, tablets: list[F.TabletRow],
                      lines: list[F.LineRow]) -> str:
    """Private provenance. Without read-time hashes require the original read and every exported point
    to agree with the pinned v0.3 tables, keyed by object and exact line content. A newer photo check
    may withhold points, never add or move them."""
    if display.profile is None:
        return "emissions"
    if not display.legacy_boxes:
        return display.profile.version
    with (run / "preds.parquet").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _LEGACY_PREDS:
            raise ValueError(f"{run}: historical predictions SHA-256 mismatch")
    folder = data / "derived" / "releases" / "v0.3"
    ids = {r["tid"]: r["id"] for r in _archived(folder, "tablets", ["tid", "id"])}
    keys = ["surface", "column", "label", "signs", "position_frame", "sign_x", "sign_y"]
    old = {(ids[r["tid"]], r["line"]): [r[k] for k in keys]
           for r in _archived(folder, "lines", ["tid", "line", *keys])}
    current = {t.tid: t.id for t in tablets}
    for line in lines:
        if line.position_frame is not None:
            key = current[line.tid], line.line
            if old.get(key) != [getattr(line, k) for k in keys]:
                raise ValueError(f"{key}: positions differ from the pinned historical release")
    return f"{display.profile.version} (v0.3 replay checked against published positions; detector bytes unverified)"
