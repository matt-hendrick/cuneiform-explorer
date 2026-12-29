"""The settings and input gates of a face read (scripts/recog/face_infer.py; cuneiform.face_read's docstring says what
each setting does): the command line, the feature flags, the face route (saved crops or the live cut and its view
filter), the edge read's period and edge set, the envelope read, the detector's boxes, the lineage and LM guards, the
model, the LM and the column detector, each checked in the order the command always checked them, before anything is
read (INPUTS_ONLY=1 stops after the input gates). Moved from scripts/recog/face_infer.py's module level (IDEAS I-527),
where these were globals: they are the attributes of FaceRead."""
from collections.abc import Callable
from typing import Any
import hashlib
import json
import os
import sys
from pathlib import Path

from cuneiform.errors import ConfigError, CuneiformError, GuardError, MissingInputError, StaleArtifactError
from cuneiform import detr_inputs as DI, facecrops as FC, imaging as I, photo_identity as PI
from cuneiform.reader import decode as D
from cuneiform.reader import face_arrays as F  # (no PyTorch: the ONNX engine runs without it, I-546)
from cuneiform.reader import face_onnx as FO
from cuneiform.reader.vocab import Vocab
from cuneiform import envelope as EV, objecttypes as OT, viewfilter as VF
from cuneiform.settings import feature_flags as FF
from cuneiform.settings import removed_options as RM
from cuneiform import edges as ED, evalsets as E, records as RC, runs as RU
from cuneiform.settings import edge_versions as EDV
from cuneiform.reader import logp_cache as LC  # (LOGP_CACHE entries: I-360, I-453)
from cuneiform import unread as UR
from cuneiform.portable import guards as PG  # (PORTABLE_READ: the research guards off, I-586)

ENV_SURFACES = set(EV.SURFACES.values())


class FaceRead:
    """One read: what face_infer.py held in module globals, under the same names."""
    code_dir: Path                                 # the command's folder: config.json records its checkout's commit
    READER_ONNX: Any = None                        # the engine (IDEAS I-546): None, PyTorch; else the ONNX file
    DEV: Any = None
    ENGINE_CPU: Any = None
    mdir: Path
    src: str
    dst: str
    INPUTS_ONLY = False
    PIPELINE: Any = None
    GUARDS: Any = True
    mode: Any = None
    FACES_DIR: str | None = None
    FACE_MANIFEST: Any = None
    LIVE_CROP: Any = None
    VIEW_FILTER: Any = None
    EDGE_VERSION: Any = None
    EDGES: list[Any]
    EDGES_DIR: str | None = None
    EDGE_MANIFEST: Any = None
    EDGE_PERIOD: Any = None
    EDGE_PERIOD_HOW: Any = None
    I472_NEIGHBOUR: str | None = None
    ENVELOPE: Any = None
    ENVELOPE_DIR: str | None = None
    ENVELOPE_DETR_DIR: str | None = None
    ENVELOPE_MANIFEST: Any = None
    ENVELOPE_CANDIDATES: list[Any]
    DETR_CKPT: Any = None
    DETR_INPUTS: Any = None
    VF_TYPES: dict[str, Any]
    vocab: Any = None
    net: Any = None
    line_net: Any = None
    LM_ALPHA: Any = None
    LM_BETA: Any = None
    LM_BLANK: Any = None
    lm: Any = None
    NSCALE_MULT: Any = None
    FACE_CLAHE: Any = None
    NBEST_DUMP: str | None = None
    LOGP_CACHE: str | None = None
    MODEL_SHA1: Any = None
    LOGP_CACHE_DEVICE: Any = None
    RESUME = False
    COLUMNS = ""
    DETECTOR_REC: dict[str, Any]
    MAX_CELLS: int

    def __init__(self, argv: list[str], code_dir: Path) -> None:
        self.code_dir = code_dir
        self.photos = live_photos(argv[4:])
        self.READER_ONNX = FO.reader_onnx()
        self.DEV, self.ENGINE_CPU = FO.engine_settings(self.READER_ONNX)   # CPU when no GPU is visible or on ONNX
        self.mdir, self.src, self.dst = Path(argv[1]), argv[2], argv[3]
        # (pid, surface) -> the detector file that scales a surface read from a crop set of its own (the envelope's
        # faces); every other face: DETR_DIR/<pid>_<o|r>.json
        self.SURFACE_DETR: dict[tuple[str, str], Path] = {}
        self.EDGES = []                               # the edge surfaces this read reads, in EDGE_SURFACES order
        self.LIVE_STRIPS: dict[str, Any] = {}        # pid -> (strips, absent, obverse size) cut at read time (live)
        self.ENVELOPE_CANDIDATES = []
        self.VF_TYPES = {}                            # pid -> catalogue object type (VIEW_FILTER, live cut only)
        # pid -> {face: why} of the faces read at the heuristic scale in place of the read's own (readcounts' reasons)
        self.SCALE_FALLBACK: dict[str, Any] = {}
        self.LOGP_HITS: dict[str, Any] = {}          # cache dir -> [regions read from it, computed and stored]
        self.VF_RECORDS: dict[str, Any] = {}         # pid -> viewfilter.Choice.record() (VIEW_FILTER; changed photos only)
        # pid -> the prediction's "crops" (IDEAS I-333): where each face read live was cut from the photo
        self.CROPS: dict[str, Any] = {}
        # pid -> the prediction's "image" (I-705, imaging.load_photo): the photo a live cut read, by its bytes' hash
        self.IMAGES: dict[str, dict[str, Any]] = {}
        # pid -> the prediction's photo_identity.INPUTS_KEY (I-705, note_input): the saved crops and
        # detector box files the read used, by their bytes' SHA-256
        self.INPUTS: dict[str, dict[str, dict[str, str]]] = {}
        self.GAP_EQUAL: list[Any] = []               # oracle-gap faces with < 3 boxes, cut in equal widths
        self.DETECTOR_REC = {}                        # COLUMNS=detector: COLUMN_DIR/coldet.json (I-349); else empty
        self.DETECTOR_SPLIT: list[Any] = []          # COLUMNS=detector: the faces it split, with their column count

    def pids(self) -> list[str]:
        """The source run's tablets, in the folder's listing order."""
        return [d.name for d in (RU.run_dir(self.src, "runs") / "tablets").iterdir()]


def check_resume_photos(folder: Path, photos: Path) -> None:
    """Never claim existing predictions came from an external image folder without evidence."""
    from cuneiform import ondisk as OD

    config = folder / "config.json"
    old = OD.RunConfig.read(config).as_dict() if config.is_file() else {}
    route = old.get("crop_route") or {}
    if route.get("route") != "live" or route.get("photos") != photos.as_posix():
        raise StaleArtifactError(subject="RESUME", reason="existing predictions lack a matching live photo folder",
                                 path=str(config))


def live_photos(args: list[str]) -> Path:
    if not args:
        return Path("data/img")
    if len(args) != 2 or args[0] != "--photos" or not Path(args[1]).is_absolute() or os.environ.get("FACES_DIR") not in (None, ""):
        raise ConfigError(setting="--photos", reason="expected an absolute live photo directory without FACES_DIR")
    return Path(args[1])


def photo(pid: str, fr: FaceRead) -> Path:
    """A tablet's photo, as the live cut reads it (relative to the working directory, the checkout read in)."""
    return fr.photos / f"{pid}.jpg"


def check_inputs(fr: FaceRead, pids: list[str]) -> None:
    """Stop before reading anything if a tablet's input is missing: with FACES_DIR, a face its faces.json neither
    lists as written nor as absent with a reason (until 2026-11-25 a missing crop was silently not read: OB val lost
    20 gold faces, §86); without, the photo in the live image folder (until then a missing photo read as an empty tablet).
    These local files are checked before the catalogue is looked up (object types below): a missing photo is named as
    such, not as whatever the catalogue lookup stops on."""
    for pid in pids:
        if fr.FACES_DIR not in (None, ""):
            try:
                FC.faces_of(fr.FACE_MANIFEST, fr.FACES_DIR, pid)
            except FC.FaceSetError as e:
                raise CuneiformError(reason=str(e)) from e
        elif not photo(pid, fr).exists():
            raise MissingInputError(reason=f"{photo(pid, fr).as_posix()} missing: no photo for a tablet of runs/{fr.src}; "
                                           "prepare the set's photos first", path=str(photo(pid, fr)), ids=(pid,))


def check_edges(fr: FaceRead, pids: list[str]) -> None:
    """Every requested edge of every tablet is in the strip set, as a strip or as absent with its reason."""
    for pid in pids:
        try:
            FC.edges_of(fr.EDGE_MANIFEST, fr.EDGES_DIR, pid, fr.EDGES)
        except FC.FaceSetError as e:
            raise CuneiformError(reason=str(e)) from e


def check_envelopes(fr: FaceRead, pids: list[str]) -> None:
    """Every tablet's envelope faces are in the envelope crop set, each as a crop or as absent with its reason."""
    for pid in pids:
        try:
            FC.faces_of(fr.ENVELOPE_MANIFEST, fr.ENVELOPE_DIR, pid)
        except FC.FaceSetError as e:
            raise CuneiformError(reason=str(e)) from e


def lineage_check(fr: FaceRead, model_dir: Path, every_frozen: bool = False) -> None:
    """Stop when a tablet read belongs to a single-use set (evalsets.LINEAGE_GUARDED: ur3-test2, ob-letters-test,
    mb-kassite-val, the tests) and the model's lineage trained on it, its twins or its near-copies, or is not known
    (IDEAS I-208; LINEAGE_UNKNOWN_OK=1 allows unknown lineage and is recorded in config.json). EVERY_FROZEN (a column
    detector, IDEAS I-384: its trainer holds no frozen val set out): any frozen set, val included. A portable read
    (GUARDS off) checks nothing."""
    why = E.lineage_problem(model_dir, fr.pids(), every_frozen=every_frozen) if fr.GUARDS else None
    if why not in (None, ""):
        sys.exit(why)


def cut_live(fr: FaceRead, im: Any, pid: str) -> tuple[Any, Any]:
    """The views a live cut reads in photo IM: the view filter's (and its choice, recorded when it changed something),
    or segment_faces' under a legacy override that turns the filter off."""
    if fr.VIEW_FILTER not in (None, ""):
        ch = VF.faces(im, fr.VF_TYPES.get(pid), version=fr.VIEW_FILTER)
        return ch.faces, ch
    return I.segment_faces(im), None


def check_live_detr_sizes(fr: FaceRead, pids: list[str]) -> None:
    """INPUTS_ONLY with the live cut: every face it reads, cut as the read cuts it (cut_live), has its detector file in
    DETR_DIR, made over an image of that face's size."""
    dd = Path(os.environ["DETR_DIR"])
    for pid in pids:
        im = I.load(photo(pid, fr))
        found, _ = cut_live(fr, im, pid)
        for fc in found:
            if fc.name not in FC.SURFACES:
                continue
            h, w = FC.live_face(im, fc.box, fr.LIVE_CROP).shape[:2]
            jf = dd / f"{pid}_{fc.name[0]}.json"
            if not jf.exists():
                raise MissingInputError(reason=f"{jf} missing: the detector did not run on the {fc.name} the live cut "
                                               f"reads of {pid}", path=str(jf), ids=(pid,))
            dj = json.loads(jf.read_text(encoding="utf-8"))
            if (dj["width"], dj["height"]) != (w, h):
                raise StaleArtifactError(subject=str(jf), reason=f"the detector saw a {dj['width']}x{dj['height']} "
                                                                 f"image but the live cut's {fc.name} of {pid} is "
                                                                 f"{w}x{h}: {dd} was not made over the views this read "
                                                                 f"cuts (view filter {fr.VIEW_FILTER or 'off'})",
                                         path=str(jf), ids=(pid,))


def check_detr_sizes(fr: FaceRead, pids: list[str], live: bool = False, *,
                     verified_crops: Path | None = None) -> None:
    """With NSCALE=detr: every saved crop (and envelope crop) read has its detector file, made over an image of the
    crop's size, so boxes made over other crops (another build, another view choice) stop the run here, before the model
    loads, and not at that tablet mid-read. LIVE (INPUTS_ONLY): the live cut's faces too, cut as the read cuts them
    (cut_live; a read checks them per face as it reads)."""
    from PIL import Image
    sets = []
    if live and fr.FACES_DIR in (None, ""):
        if verified_crops is None:
            check_live_detr_sizes(fr, pids)
        else:
            sets.append((FC.load_manifest(verified_crops), verified_crops, Path(os.environ["DETR_DIR"])))
    if fr.FACES_DIR not in (None, ""):
        sets.append((fr.FACE_MANIFEST, fr.FACES_DIR, Path(os.environ["DETR_DIR"])))
    if fr.ENVELOPE_MANIFEST is not None:
        sets.append((fr.ENVELOPE_MANIFEST, fr.ENVELOPE_DIR, Path(os.environ[EV.DETR_ENV])))
    for man, folder, dd in sets:
        for pid in pids:
            present, _ = FC.faces_of(man, folder, pid)
            for nm, crop in present.items():
                jf = dd / f"{pid}_{nm[0]}.json"
                if not jf.exists():
                    raise MissingInputError(reason=f"{jf} missing: the detector did not run on {crop} (run it on "
                                                   f"{folder} first)", path=str(jf), ids=(pid,))
                dj = json.loads(jf.read_text(encoding="utf-8"))
                with Image.open(crop) as im:
                    size = im.size
                if (dj["width"], dj["height"]) != size:
                    raise StaleArtifactError(subject=str(jf), reason=f"the detector saw a {dj['width']}x"
                                                                     f"{dj['height']} image but the crop {crop} is "
                                                                     f"{size[0]}x{size[1]}: {dd} was not made over "
                                                                     f"{folder}", path=str(jf), ids=(pid,))


def _route(fr: FaceRead) -> None:
    """The command line's checks, the flags and the face route (saved crops or the live cut, its view filter)."""
    fr.INPUTS_ONLY = os.environ.get("INPUTS_ONLY") == "1"   # check the read's inputs, then exit (docstring)
    if fr.INPUTS_ONLY and not (RU.run_dir(fr.src, "runs") / "tablets").is_dir():
        raise MissingInputError(reason=f"runs/{fr.src}/tablets missing: the read's source run is not made",
                                path=str(RU.run_dir(fr.src, "runs") / "tablets"))
    # options removed by I-259 (notebook/REMOVED.md): set to anything but the value the old code read as off, the run stops
    RM.check(os.environ, RM.FACE_INFER, "face_infer.py")
    # the feature flags (cuneiform.settings.feature_flags, I-338): retired flags and legacy overrides checked; the stamp
    fr.PIPELINE = FF.start("scripts/recog/face_infer.py")
    # the research guards (lineage, LM, frozen set code, set-apart record): off only in a portable read (PORTABLE_READ,
    # set by cuneiform read), which stops outside a portable home (cuneiform.portable.guards, IDEAS I-586)
    fr.GUARDS = PG.research_guards(FF.get("PORTABLE_READ"))
    fr.mode = FF.get("NSCALE")
    fr.FACES_DIR = os.environ.get("FACES_DIR")
    try:                                          # every face the crop set left out must be listed with its reason (§86)
        fr.FACE_MANIFEST = FC.load_manifest(fr.FACES_DIR) if fr.FACES_DIR not in (None, "") else None
    except FC.FaceSetError as e:
        raise CuneiformError(reason=str(e)) from e
    try:                                          # how a face is cut from the photo when no FACES_DIR is given (I-269)
        fr.LIVE_CROP = FC.live_crop_version()
    except ValueError as e:
        raise ConfigError(reason=str(e), setting=FC.LIVE_CROP_ENV) from e
    if fr.FACES_DIR not in (None, "") and FF.get(FC.LIVE_CROP_ENV):
        raise ConfigError(reason=f"{FC.LIVE_CROP_ENV} chooses how a face is cut live from the photo; with FACES_DIR "
                                 "the saved crops are read", setting=FC.LIVE_CROP_ENV)
    try:                                          # which views can be faces in the live cut (I-330 / I-332)
        fr.VIEW_FILTER = VF.version()
    except VF.ViewFilterError as e:
        raise ConfigError(reason=str(e)) from e
    if (fr.FACE_MANIFEST is not None and fr.VIEW_FILTER not in (None, "")
            and f"{VF.ENV}={fr.VIEW_FILTER}" not in (fr.FACE_MANIFEST.get("builder") or "")):
        raise ConfigError(reason=f"the view filter ({fr.VIEW_FILTER}, always on since IDEAS I-338) with FACES_DIR: the "
                                 "saved crops must have been built with it (build_crops.py or view_select.py, which "
                                 f"apply it); {fr.FACES_DIR} was built by {fr.FACE_MANIFEST.get('builder')!r}: rebuild "
                                 f"them, or name a declared legacy override ({FF.LEGACY_ENV}, "
                                 "cuneiform.settings.feature_flags.LEGACY) for a paired comparison with an unfiltered "
                                 "read", setting="FACES_DIR")


def _edge_set(fr: FaceRead) -> None:
    """Saved crops: the edge set built with them (build_crops.py), checked against FACES_DIR and the view filter."""
    if fr.EDGES_DIR in (None, ""):
        raise ConfigError(reason=f"edges {fr.EDGE_VERSION} reads {','.join(fr.EDGES)} on this {fr.EDGE_PERIOD} read "
                                 f"({fr.EDGE_PERIOD_HOW}): with FACES_DIR it needs EDGES_DIR, the edge set built with "
                                 f"the crops ({ED.edges_dir(str(fr.FACES_DIR))}: python -m cuneiform.crop_set_build "
                                 "writes it beside every face set)", setting="EDGES_DIR")
    try:
        fr.EDGE_MANIFEST = FC.load_edges(fr.EDGES_DIR)
    except FC.FaceSetError as e:
        raise CuneiformError(reason=str(e)) from e
    why = ED.check_set(fr.EDGE_MANIFEST, str(fr.FACES_DIR), fr.EDGE_VERSION, fr.VIEW_FILTER, fr.EDGES_DIR)
    if why not in (None, ""):
        sys.exit(why)


def _i472_neighbour(fr: FaceRead) -> str:
    """Borrow only the v2 surfaces on the D6 pilot rosters, including the fixed LB subset. Keep the real period."""
    from cuneiform import periods
    period = fr.EDGE_PERIOD
    if period not in ("oakk", "ed3", "oa", "lb", "ach") or not fr.GUARDS:
        sys.exit("I-472 requires a D6 validation set with research guards and v2-compatible edges")
    code = f"{period}-val"
    ids = next((ids for c, _, ids, _ in E.frozen_sets() if c == code), None)
    if period == "lb" and ids is not None:
        from cuneiform.reader import paired_seeds

        ids = paired_seeds.lb_sample(ids)
    if ids is None or len(ids) == 0 or sorted(fr.pids()) != sorted(ids):
        sys.exit(f"I-472 requires the exact {code} roster")
    return periods.get(period).group


def _edges(fr: FaceRead, *, i472: bool = False) -> None:
    """The edges read as surfaces of their own (I-071, I-340; unconditional since I-340, stamped "edges": "v0"): the
    read's period's row of cuneiform.edges.TABLE; None only under a declared legacy override."""
    fr.EDGE_VERSION = ED.version()
    fr.EDGES_DIR, fr.EDGE_MANIFEST = os.environ.get("EDGES_DIR"), None
    if i472 and fr.EDGE_VERSION not in ("v2", "v3"):
        sys.exit("I-472 requires v2-compatible edges")
    if fr.EDGE_VERSION in (None, ""):
        if fr.EDGES_DIR not in (None, ""):
            raise ConfigError(reason="EDGES_DIR is set but a legacy override turns the edge read off",
                              setting="EDGES_DIR")
        return
    try:
        fr.EDGE_PERIOD, fr.EDGE_PERIOD_HOW = (    # a portable read: the period asked for, no frozen set looked up (I-586)
            ED.read_period(RC.tablet_ids(RU.run_dir(fr.src, "runs")), FF.get("READ_PERIOD"),
                           names=(RU.run_dir(fr.src, "runs").name, fr.dst)) if fr.GUARDS
            else ED.given_period(FF.get("READ_PERIOD"), "a portable read (PORTABLE_READ)"))
    except EDV.EdgeError as e:
        raise CuneiformError(reason=str(e)) from e
    fr.I472_NEIGHBOUR = _i472_neighbour(fr) if i472 else None
    if fr.I472_NEIGHBOUR is not None and not EDV.same_reading(fr.I472_NEIGHBOUR, "v2", fr.EDGE_VERSION):
        raise CuneiformError(reason="I-472 requires an unchanged v2 neighbour row")
    fr.EDGES = list(EDV.surfaces(fr.I472_NEIGHBOUR or fr.EDGE_PERIOD, fr.EDGE_VERSION))
    old = FF.replayed("EDGES")                  # an old config's EDGES replays only at the period's surfaces
    if old is not None and old.split(",") != fr.EDGES:
        raise ConfigError(subject=f"EDGES={old!r}", reason=f"retired (I-340); edges {fr.EDGE_VERSION} reads "
                                                           f"{','.join(fr.EDGES) or 'no edges'} on this "
                                                           f"{fr.EDGE_PERIOD} read ({fr.EDGE_PERIOD_HOW}); for a "
                                                           "paired comparison with another edge reading name a "
                                                           f"declared legacy override ({FF.LEGACY_ENV}) or run the "
                                                           "commit before the adoption", setting="EDGES")
    if fr.EDGES and not os.environ.get("DETR_DIR", ""):
        raise ConfigError(reason=f"edges {fr.EDGE_VERSION} ({','.join(fr.EDGES)}, {fr.EDGE_PERIOD}) needs DETR_DIR set "
                                 "explicitly: each strip is scaled by the obverse crop's eBL-DETR boxes",
                          setting="DETR_DIR")
    if fr.EDGES and fr.FACES_DIR not in (None, ""):                       # saved crops: the edge set built with them
        _edge_set(fr)
    elif fr.EDGES_DIR not in (None, ""):
        raise ConfigError(reason="EDGES_DIR is set but this read needs no edge set: " + (
            "its faces are cut live, so the strips are cut at read time from the same views" if fr.EDGES else
            f"edges {fr.EDGE_VERSION} reads no edges on {fr.EDGE_PERIOD} ({EDV.row(fr.EDGE_PERIOD, fr.EDGE_VERSION).why})"),
            setting="EDGES_DIR")


def _envelope_set(fr: FaceRead) -> None:
    """ENVELOPE_DIR's crop set: built for the envelope read, with ENVELOPE_DETR_DIR beside it under NSCALE=detr."""
    try:
        fr.ENVELOPE_MANIFEST = FC.load_manifest(fr.ENVELOPE_DIR)
    except FC.FaceSetError as e:
        raise CuneiformError(reason=str(e)) from e
    if not EV.builder_names(fr.ENVELOPE_MANIFEST.get("builder"), fr.ENVELOPE):
        raise ConfigError(reason=f"{EV.DIR_ENV}={fr.ENVELOPE_DIR} was built by "
                                 f"{fr.ENVELOPE_MANIFEST.get('builder')!r}, not for {EV.ENV}={fr.ENVELOPE}: not an "
                                 "envelope crop set", setting=EV.DIR_ENV)
    if fr.mode == "detr" and (fr.ENVELOPE_DETR_DIR in (None, "") or not Path(fr.ENVELOPE_DETR_DIR).is_dir()):
        raise ConfigError(reason=f"the envelope read with NSCALE=detr needs {EV.DETR_ENV}, the detector output of "
                                 f"the envelope crops (got {fr.ENVELOPE_DETR_DIR!r})", setting=EV.DETR_ENV)


def _envelope(fr: FaceRead) -> None:
    """The envelope photo read as extra surfaces (I-329; unconditional since I-338): every tablet that may have a CDLI
    envelope photo (envelope.candidates: an envelope asset record, or a HEAD that answered with a photo) is read from
    the envelope crop set ENVELOPE_DIR; None only under a declared legacy override. Then every box file's checkpoint."""
    fr.ENVELOPE = None if FF.behaviour("envelope") == FF.OFF else FF.BEHAVIOURS["envelope"].version
    fr.ENVELOPE_DIR, fr.ENVELOPE_DETR_DIR = os.environ.get(EV.DIR_ENV), os.environ.get(EV.DETR_ENV)
    fr.ENVELOPE_MANIFEST = None
    if fr.ENVELOPE not in (None, ""):
        try:
            fr.ENVELOPE_CANDIDATES = EV.candidates(fr.pids())
        except EV.EnvelopeError as e:
            raise CuneiformError(reason=str(e)) from e
        if fr.ENVELOPE_CANDIDATES and fr.ENVELOPE_DIR in (None, ""):
            raise ConfigError(reason=f"{len(fr.ENVELOPE_CANDIDATES)} tablets of runs/{fr.src} may have a CDLI envelope "
                                     f"photo ({', '.join(fr.ENVELOPE_CANDIDATES[:8])}): the envelope read (I-329, "
                                     f"always on since I-338) needs {EV.DIR_ENV}, their envelope crop set "
                                     "(scripts/data/envelope_photos.py head --run / fetch --run / crops), and with "
                                     f"NSCALE=detr {EV.DETR_ENV}, the detector over it", setting=EV.DIR_ENV)
        if fr.ENVELOPE_DIR not in (None, ""):
            _envelope_set(fr)
        elif fr.ENVELOPE_DETR_DIR not in (None, ""):
            raise ConfigError(reason=f"{EV.DETR_ENV} is set but {EV.DIR_ENV} is not", setting=EV.DETR_ENV)
    elif fr.ENVELOPE_DIR not in (None, "") or fr.ENVELOPE_DETR_DIR not in (None, ""):
        raise ConfigError(reason=f"{EV.DIR_ENV} / {EV.DETR_ENV} are set but a legacy override turns the envelope "
                                 "read off", setting=EV.DIR_ENV if fr.ENVELOPE_DIR not in (None, "") else EV.DETR_ENV)
    try:                                          # every box file of the pinned detector checkpoint (I-389)
        fr.DETR_CKPT = DI.input_checkpoints({EV.DETR_ENV: fr.ENVELOPE_DETR_DIR})
    except DI.DetrInputError as e:
        raise CuneiformError(reason=str(e)) from e


HistoricalCheck = Callable[[FaceRead], None]


def _local_inputs(fr: FaceRead, historical: HistoricalCheck | None = None) -> None:
    """Every tablet's faces or photo (before any model loads: fail in seconds), then the catalogue's object types, the
    envelope and edge sets' listings, and the model's lineage (left to the job under INPUTS_ONLY)."""
    check_inputs(fr, fr.pids())
    # the catalogue's object types, looked up after the local inputs are checked (check_inputs)
    if fr.VIEW_FILTER not in (None, "") and fr.FACES_DIR in (None, ""):   # saved crops: their builder applied the filter
        try:
            fr.VF_TYPES = OT.object_types(fr.pids())
        except OT.ObjectTypeError as e:
            raise CuneiformError(reason=str(e)) from e
    if fr.ENVELOPE_MANIFEST is not None:
        check_envelopes(fr, fr.pids())
    if fr.EDGE_MANIFEST is not None:
        check_edges(fr, fr.pids())
    if not fr.INPUTS_ONLY:                                # the model may not exist yet: the job guards its lineage
        if historical is None:
            lineage_check(fr, fr.mdir)
        else:
            historical(fr)  # I-764 compares pinned older readers with documented exposure.


def _detr(fr: FaceRead) -> None:
    """NSCALE=detr: DETR_DIR set explicitly, holding detector output; which output (from its files, I-118) and the
    sparse re-detection's record (always on since I-338; a legacy override reads plain boxes only)."""
    if fr.mode != "detr":
        fr.DETR_INPUTS = None
        return
    if not os.environ.get("DETR_DIR", ""):     # no default directory: tb_ob's boxes once scaled any set's read (I-229)
        raise ConfigError(reason="NSCALE=detr needs DETR_DIR set explicitly (the eBL-DETR boxes of the faces read)",
                          setting="DETR_DIR")
    dd = Path(os.environ["DETR_DIR"])
    if not dd.is_dir() or not any(dd.glob("*.json")):
        raise MissingInputError(reason=f"NSCALE=detr but {dd} holds no detector output: run the detector on the crops "
                                       "first (scripts/ext/sparse_redetect.py full)", path=str(dd))
    try:                                      # which detector output this read uses, from the files (I-118)
        fr.DETR_INPUTS = DI.summarize(dd)
    except DI.DetrInputError as e:
        raise CuneiformError(reason=str(e)) from e
    print(f"DETR_DIR {dd}: {DI.describe(fr.DETR_INPUTS)}", flush=True)     # with a checkpoint UNKNOWN stamp's line
    if FF.on("sparse_redetect") and not fr.DETR_INPUTS["sparse_redetect"]:
        up = Path(f"{dd}_up2")
        raise ConfigError(reason=f"DETR_DIR {dd} holds plain detector output (no {DI.RECORD}): the sparse faces are "
                                 f"re-detected at 2x in every read since IDEAS I-338 (scripts/ext/sparse_redetect.py "
                                 f"run <crops> {dd}, then DETR_DIR={up}"
                                 + (", which exists" if (up / DI.RECORD).exists() else "") + "); a paired "
                                 f"comparison with a plain-box read names a declared legacy override ({FF.LEGACY_ENV}, "
                                 "cuneiform.settings.feature_flags.LEGACY)",
                          setting="DETR_DIR")
    if not FF.on("sparse_redetect") and fr.DETR_INPUTS["sparse_redetect"]:
        raise ConfigError(reason=f"{FF.LEGACY_ENV} turns the sparse re-detection off (a plain-box read), but DETR_DIR "
                                 f"{dd} holds re-detected boxes ({DI.RECORD}): give the plain detector output, "
                                 f"{fr.DETR_INPUTS['redetect']['base_dir']}", setting="DETR_DIR")


def _inputs_only(fr: FaceRead, verified: Callable[[FaceRead], Path | None] | None = None) -> None:
    """Every detector file at its face's size (the live cut's too under INPUTS_ONLY); INPUTS_ONLY then exits 0."""
    if fr.mode == "detr":
        crops = verified(fr) if fr.INPUTS_ONLY and verified else None
        check_detr_sizes(fr, sorted(fr.pids()), live=fr.INPUTS_ONLY, verified_crops=crops)
    if fr.INPUTS_ONLY:
        print(f"INPUTS OK: runs/{fr.src} ({len(list((RU.run_dir(fr.src, "runs") / 'tablets').iterdir()))} tablets): faces "
              f"{fr.FACES_DIR or 'cut live'}, edges {','.join(fr.EDGES) or 'none'}"
              f"{' from ' + str(fr.EDGES_DIR) if fr.EDGES_DIR not in (None, "") else ''}, envelope candidates {len(fr.ENVELOPE_CANDIDATES)}"
              f"{' from ' + str(fr.ENVELOPE_DIR) if fr.ENVELOPE_DIR not in (None, "") else ''}, DETR_DIR {os.environ.get('DETR_DIR') or 'none'} "
              f"(the model's lineage guard is the job's; nothing read or written)", flush=True)
        sys.exit(0)


def _model(fr: FaceRead) -> None:
    """The engine (IDEAS I-546): PyTorch on face.pt, or with READER_ONNX=<file> that ONNX export of face.pt run by
    onnxruntime on the cpu with OMP_NUM_THREADS threads (a missing file, an export of other weights or LOGP_CACHE
    stops); a label prior stops (I-259). Then the decoding's settings and the sign LM."""
    fr.vocab = Vocab.load(fr.mdir / "vocab.json")
    fr.net = FO.load_engine(fr.mdir, len(fr.vocab), fr.DEV, fr.READER_ONNX, fr.ENGINE_CPU)   # face.pt, or READER_SHA1 (I-586)
    fr.line_net = None
    fr.LM_ALPHA = FF.get("LM_ALPHA")
    fr.LM_BETA = FF.get("LM_BETA")
    if fr.LM_ALPHA is not None and not FF.get("LM_PATH"):   # no default: a forgotten LM_PATH once meant the Ur III LM
        raise ConfigError(reason="LM_ALPHA is set but LM_PATH is not: name the sign LM for this period explicitly",
                          setting="LM_PATH")
    # blank penalty in nats (decode.beam_lines). No default with the LM beam (owner, 2026-11-28, I-261): each period has
    # its own (OB .5 adopted, §82; MB 1, NB 1; Ur III 0), and a job that forgot it decoded at 0 silently.
    if fr.LM_ALPHA is not None and FF.get("LM_BLANK") is None:
        raise ConfigError(reason="LM_ALPHA is set but LM_BLANK is not: give the blank penalty explicitly (0 for none; "
                                 "OB .5, MB 1, NB 1)", setting="LM_BLANK")
    fr.LM_BLANK = FF.get("LM_BLANK") if fr.LM_ALPHA is not None else 0.0   # greedy decoding has no blank penalty
    fr.lm = D.SignLM.load(FF.get("LM_PATH")) if fr.LM_ALPHA is not None else None


def _lm_guard(fr: FaceRead) -> None:
    """The LM guard (a portable read runs none, PORTABLE_READ, I-586): the LM's recorded source texts go to the check
    (I-261 row 3), so NEAR_COPIES=v2/v3 and LM_SAME_OBJECT=v4 can pass an LM that could not have read a tablet's other
    records; an LM without a recorded recipe gets the stricter check. The pool comes from the LM's <stem>.sources.json
    (I-269); without one the guard stops unless LM_SOURCES_FROM_SNAPSHOT=1 (recorded in config.json env), which
    rebuilds it from the CDLI snapshot. The stamp (I-309, I-506): an unset NEAR_COPIES or LM_SAME_OBJECT reads the
    version in force, set here so config.json records which (an unset one in a config means the version before its
    flip, v1 / none: cuneiform.nearcopyflip); the guard's line prints it."""
    if fr.lm is None or not fr.GUARDS:
        return
    from cuneiform import lmbuild as _LB
    try:
        why, how = E.lm_read_problem(fr.lm, fr.pids(),
                                     FF.get("LM_PATH"), bool(FF.get("LM_UNRECORDED")),
                                     near_copies=os.environ.setdefault("NEAR_COPIES", E.near_copies_version()),
                                     same_object=os.environ.setdefault("LM_SAME_OBJECT", E.same_object_version()))
    except ValueError as e:
        raise GuardError(subject="LM guard", reason=str(e), guard="lm") from e
    print(how, _LB.class_parse_report(fr.vocab.itos, FF.get("LM_PATH"), fr.lm), sep="\n", flush=True)   # I-541: the LM parse
    if why not in (None, ""):
        sys.exit(why)


def _line_model(fr: FaceRead) -> None:
    """NSCALE=nsel: the period's line model (LINE_MODEL, no default; the Ur III one once counted any period's lines,
    I-229), lineage-checked (it picks line counts from the photo: it reads too); PyTorch only."""
    if fr.mode != "nsel":
        return
    if not os.environ.get("LINE_MODEL", ""):
        raise ConfigError(reason=f"NSCALE={fr.mode} needs LINE_MODEL (the period's line model, e.g. "
                                 "data/models/ob-crnn-02)", setting="LINE_MODEL")
    lm_dir = Path(os.environ["LINE_MODEL"])
    lineage_check(fr, lm_dir)
    if fr.READER_ONNX is not None:
        raise ConfigError(subject=f"NSCALE={fr.mode}", reason="the line model runs in PyTorch, and READER_ONNX reads "
                                                              "without it (NSCALE=detr)", setting="READER_ONNX")
    from cuneiform.reader import line_crnn as R
    lv = Vocab.load(lm_dir / "vocab.json")
    fr.line_net = R.load_model(lm_dir / "crnn.pt", len(lv), fr.DEV)


def _decoding(fr: FaceRead) -> None:
    """The scale multiplier, the input contrast, the n-best dump, the posterior cache and the reader's identity."""
    fr.NSCALE_MULT = FF.get("NSCALE_MULT")   # scale-sensitivity sweeps (FINDINGS §73); 1 = off
    # test-time contrast (IDEAS I-041(a), §77): the CLAHE clip limit, 0 = raw grey. Default: the training clip
    fr.FACE_CLAHE = F.CLIP if FF.get("FACE_CLAHE") is None else FF.get("FACE_CLAHE")
    fr.NBEST_DUMP = os.environ.get("NBEST_DUMP")   # dir: save each face's LM-beam n-best (16) as JSON (I-030 oracle study)
    # dir: each region's model output, written by the first read and decoded again by later reads of the same model and
    # inputs (evaluation only: LM arms re-decoded on CPU without the model's cost, I-360; recorded in config.json env)
    fr.LOGP_CACHE = os.environ.get("LOGP_CACHE")
    # the reader's identity, always (I-584: it was computed only with LOGP_CACHE, so every other read recorded a null
    # in its unread records and none of their rows was marked): the weights and the vocabulary the posteriors index
    fr.MODEL_SHA1 = UR.read_identity(fr.mdir, portable_onnx=not fr.GUARDS and fr.READER_ONNX is not None,
                                    recorded=os.environ.get("READER_WITH_VOCAB_SHA1"))
    fr.LOGP_CACHE_DEVICE = LC.device_env(fr.LOGP_CACHE)   # the cached entries' device when not this process's (I-453)


def _columns(fr: FaceRead) -> None:
    """RESUME, and COLUMNS=detector's record (COLUMN_DIR/coldet.json): not a smoke model, its detector's weights still
    there as recorded, its lineage checked on every frozen set (I-349, I-384); COLUMN_DIR only with it."""
    fr.RESUME = os.environ.get("RESUME") == "1"
    if fr.RESUME and fr.photos.is_absolute() and RU.pred_pids(fr.dst, "runs"):
        check_resume_photos(RU.run_dir(fr.dst, "runs"), fr.photos)
    fr.COLUMNS = FF.get("COLUMNS") or ""   # "width": sign-width column count; "oracle": gold count, equal widths
    if fr.COLUMNS == "detector":
        if not os.environ.get("COLUMN_DIR", ""):
            raise ConfigError(reason="COLUMNS=detector needs COLUMN_DIR (python -m cuneiform.column_files's files for "
                                     "these crops)", setting="COLUMN_DIR")
        cr = Path(os.environ["COLUMN_DIR"]) / "coldet.json"
        if not cr.is_file():
            raise MissingInputError(subject="COLUMNS=detector", reason=f"{cr} missing: run python -m "
                                                                       "cuneiform.column_files on these crops first",
                                    path=str(cr))
        fr.DETECTOR_REC = json.loads(cr.read_text(encoding="utf-8"))
        if fr.DETECTOR_REC.get("smoke"):
            raise ConfigError(subject="COLUMNS=detector", reason=f"{cr}: made by a smoke model (never read)",
                              setting="COLUMN_DIR")
        cdm = E.repo_path(fr.DETECTOR_REC["model"])      # the detector reads the tablets: its lineage guard (I-384)
        cdw = cdm / "model.safetensors"
        if not cdw.is_file() or hashlib.sha1(cdw.read_bytes()).hexdigest() != fr.DETECTOR_REC["weights_sha1"]:
            raise StaleArtifactError(subject="COLUMNS=detector",
                                     reason=f"{cr} was made by {fr.DETECTOR_REC['model']}, whose weights are "
                                            + ("gone" if not cdw.is_file() else "not the ones it records")
                                            + ": its lineage cannot be checked",
                                     path=str(cr))
        lineage_check(fr, cdm, every_frozen=True)
    elif os.environ.get("COLUMN_DIR", ""):
        raise ConfigError(reason="COLUMN_DIR is read only with COLUMNS=detector", setting="COLUMN_DIR")


def setup(argv: list[str], code_dir: Path, *, i472: bool = False,
          verified: Callable[[FaceRead], Path | None] | None = None,
          historical: HistoricalCheck | None = None) -> FaceRead:
    """Every setting and input gate of the read, in face_infer.py's order; a failed gate stops the run (rule 4)."""
    fr = FaceRead(argv, code_dir)
    _route(fr)
    _edges(fr, i472=i472)
    _envelope(fr)
    _local_inputs(fr, historical)
    _detr(fr)
    _inputs_only(fr, verified)
    _model(fr)
    _lm_guard(fr)
    _line_model(fr)
    _decoding(fr)
    _columns(fr)
    fr.MAX_CELLS = FF.get("FACE_MAX_CELLS")   # largest scaled sample read in one pass (GPU memory); lower only in tests
    return fr


def note_input(fr: FaceRead, pid: str, slot: tuple[str, str], sha256: str) -> None:
    """Record in PID's prediction (photo_identity.INPUTS_KEY, I-705) that its read used, for SLOT (kind: PI.CROPS or
    PI.DETECTOR, surface), the saved file whose bytes, as used, have SHA256: the viewer draws the read's marks on a
    saved crop, and a detector's boxes, only when the file at hand has those bytes. The same file read again with
    other bytes stops (StaleArtifactError: it changed during the read)."""
    kind, surface = slot
    files = fr.INPUTS.setdefault(pid, {}).setdefault(kind, {})
    if files.setdefault(surface, sha256) != sha256:
        raise StaleArtifactError(subject=f"{pid} {surface} {kind} file", ids=(pid,),
                                 reason=f"its SHA-256 changed during the read ({files[surface][:10]}, now {sha256[:10]})")


def read_detector(fr: FaceRead, pid: str, surface: str, jf: str | Path) -> dict[str, Any]:
    """The detector box file JF of PID's SURFACE, parsed from the bytes whose SHA-256 the prediction records
    (note_input, PI.DETECTOR)."""
    b = Path(jf).read_bytes()
    note_input(fr, pid, (PI.DETECTOR, surface), hashlib.sha256(b).hexdigest())
    return json.loads(b.decode("utf-8"))


def load_crop(fr: FaceRead, pid: str, surface: str, f: str | Path) -> Any:
    """The saved crop F of PID's SURFACE, decoded as imaging.load decodes it, from the bytes whose SHA-256 the
    prediction records (note_input, PI.CROPS)."""
    im, rec = I.load_photo(f)                     # the hash of the very buffer decoded
    note_input(fr, pid, (PI.CROPS, surface), str(rec["sha256"]))
    return im
