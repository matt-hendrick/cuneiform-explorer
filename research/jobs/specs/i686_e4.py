"""I-686. Native E4 recognition on the 297 q95 OA and LB validation objects.

Requires the reviewed export pin in i713_validate. Leave the two B79 controls
and the archived I-713 comparison untouched. B79 ran with edges v2 (OA via
the OB study wrapper). Only the pinned evidence below establishes recognition
parity with v3 on these inputs. Neither old config is a native v3 artifact.
No scoring here. Review registry differences before comparing predictions.
"""

from dataclasses import replace

from cuneiform import edges, envelope, evalsets, idaliases, ondisk, records, runs, viewfilter
from cuneiform.jobs import gpufree, profilejob
from cuneiform.paths import code_state, repo_files
from cuneiform.reader import decode, paired_seeds
from jobs.specs import i686_ed3_read as base, i686_lb_read as lb, i686_oa_read as oa
from jobs.specs import i713_inputs as frozen, i713_validate as pair
from jobs.specs.i686_lb_detr import require
from jobs.specs.i713_inputs import digest, local, signature

SOURCES = {"oa": oa, "lb": lb}
# From logs/openai-parity686/oa-lb (check.py and ready.py). Includes the
# candidate LM and sources, every selected strip and both envelope inputs.
INPUTS = {
    "oa": "2c08727f14340e5010f33bb666a5b211c6df24961c5c6f5646b46ab68374cc9d",
    "lb": "c2b03e2de0f4532524f72920f0e64d6bb35b3c64c4a5140cc849656a6d98c908",
}
CONTROLS = {
    "oa": "635bdb15149d702d8e3ec834de612d914f95b8285828ade95631530070be305b",
    "lb": "3e926242c9acd346a216b1f4e37989c5f1ae4d54502cea9c8be2563ba8de0900",
}
LAYOUTS = {
    "oa": "2ee7aa51446e61d2849e506d83678a4c74839f7fcf69e25d9c514d9e7ff4e3c6",
    "lb": "0b537eb6f1c28a99ed7c20a2e06812742d89c8ad056fbdc5845c0ee9a7dffda5",
}
UNSET = base.UNSET + ("OBJECT_TYPES",)


def command(period):
    src = SOURCES[period].SRC
    dst = f"i686-{src.removeprefix('_i686_')}-e4.{pair.FINAL.name}.sign"
    return [base.SCRIPT, pair.FINAL.as_posix(), src, dst]


def settings(root, period, boxes):
    read = frozen.read_settings(root, period)
    read.update(FACES_DIR=SOURCES[period].D.FACES.as_posix(), DETR_DIR=boxes)
    if period == "oa":
        read["EDGES_DIR"] = oa.STRIPS.as_posix()
    return read


def inventory(root, period):
    source = SOURCES[period]
    merged = source.detector(root)  # pins verified.json, ids.txt, crops and sparse winners
    ids = sorted((root / source.D.PREP / "ids.txt").read_text(encoding="utf8").split())
    read = settings(root, period, merged["dir"])
    items = {pid: dict(crops={}, detector={}) for pid in ids}
    paths = tuple(local(root, read[k]) for k in ("FACES_DIR", "DETR_DIR"))
    summary = frozen.add_faces(items, paths, ids)
    extras = frozen.oa_inputs(root, read, items) if period == "oa" else []
    lm = local(root, read["LM_PATH"])
    key = signature([read, items, digest(paths[0] / "faces.json"), summary, extras,
                     digest(lm), digest(lm.with_suffix(".sources.json"))])
    require(key == INPUTS[period], f"{period} q95 inputs")
    return read, items


def layout(pid, row, item, period, reader):
    pair.check_row(pid, row, item, period, reader)
    require(not row.get("faces_absent"), "missing face")
    if pid == "P452756":
        # read_column appends two disjoint bands top to bottom, carrying the last label across the cut.
        labels = [line["label"] for line in row["lines"] if line["surface"] == "obverse"]
        require(period == "lb" and row.get("faces_banded") == ["obverse:0:2"]
                and labels == [str(i + 1) for i in range(len(labels))], "LB band assembly")
    return dict(bands=row.get("faces_banded", []), fallback=row["scale_fallback"],
                **{k: row.get(k) for k in ("edges_read", "edges_absent", "edges_unread", "envelope")})


def predictions(folder, items, period, reader):
    ids = runs.pred_pids(folder)
    require(len(ids) == len(set(ids)) and set(ids) <= items.keys(), "unexpected prediction roster")
    rows = runs.preds(folder, pids=ids) if ids else {}
    require(set(rows) == set(ids), "missing prediction")
    return {i: layout(i, rows[i], items[i], period, reader) for i in ids}


def control(ctx, period, items):
    path = repo_files.log_file(f"i686_{period}_read.verdict.json", ctx.root)
    require(digest(path) == CONTROLS[period], "B79 verdict changed")
    old = ondisk.JobVerdict.read(path).as_dict()
    folder = ctx.run_dir(SOURCES[period].DST)
    require(old["verdict"] == "READ" and old["n"] == len(items)
            and digest(folder / "config.json") == old["config_sha"]
            and digest(folder / "preds.parquet") == old["preds_sha"], "B79 control changed")
    expected = predictions(folder, items, period, base.B79)
    require(expected.keys() == items.keys() and signature(expected) == LAYOUTS[period], "B79 layout")
    return expected


def guarded(ctx, period, readers):
    read, items = inventory(ctx.root, period)
    ids = sorted(items)
    _, _, src, dst = command(period)
    blocked = {paired_seeds.LB_HELD_OUT, "P363858", "P364062"}
    objects = idaliases.close(ids)
    require(not objects & idaliases.close(blocked) and len(objects) == sum(len(idaliases.close([i])) for i in ids),
            "alias or excluded object")
    source = ctx.run_dir(src)
    folder = source / "tablets"
    require(not source.is_symlink() and not source.is_junction() and not folder.is_symlink() and not folder.is_junction()
            and sorted(x.name for x in folder.iterdir()) == ids, "source roster")
    require(all(x.is_dir() and not x.is_symlink() and not x.is_junction() and not any(x.iterdir())
                for x in folder.iterdir()), "source data")
    require(records.read_set_code(ids, src, dst)[0] == f"{period}-val"
            and edges.read_period(ids, period, names=(src, dst))[0] == period, "period")
    require(edges.version() == "v3" and viewfilter.version() == "v0" and envelope.version() == "v0"
            and edges.record(period, "v3")["surfaces"] == (oa.SURFACES if period == "oa" else [])
            and len(envelope.candidates(ids)) == (5 if period == "oa" else 0), "native surfaces")
    path = str(local(ctx.root, read["LM_PATH"]))
    problem, _ = evalsets.lm_read_problem(decode.load_lm(path), ids, path, near_copies="v6", same_object="v6")
    require(problem is None, problem)
    for reader in readers.values():
        reason = evalsets.lineage_problem(local(ctx.root, reader.model.as_posix()), ids, every_frozen=True, unknown_ok=False)
        require(reason is None, reason)
    return read, items, control(ctx, period, items)


def check_config(root, cfg, read, reader, *, argv=None):
    p = read["READ_PERIOD"]
    script, model, src, _ = command(p) if argv is None else argv
    require(cfg["script"] == script and cfg["source_run"] == src and cfg["set_code"] == p + "-val"
            and cfg["code_state"]["commit"] == code_state.commit(root, short=False)
            and cfg["code_state"]["dirty"] is False, "native source")
    require(cfg["model"] == model and cfg["model_sha1"] == reader.weights
            and cfg["weights_vocab_sha1"] == reader.combined, "E4 model")
    pipeline = cfg["pipeline"]
    require(not pipeline["legacy"] and not pipeline["flags"] and pipeline["behaviour"] == dict(
        view_filter="v0", envelope="v0", sparse_redetect="v0", edges="v3", decode_witness="v1"), "pipeline")
    require(cfg["device"] == "cuda" and cfg["env"] == read and cfg["scale"] == "detr", "native settings")
    lm = read["LM_PATH"]
    require(cfg["decoding"] == "beam + sign LM"
            and cfg["lm"] == dict(path=lm, sha1=pair.sha1(local(root, lm)), alpha=.3, beta=1, blank=1), "LM")
    require(cfg["crop_route"]["route"] == "saved" and cfg["crop_route"]["jpeg_quality"] == 95
            and cfg["faces_manifest_sha1"] == pair.sha1(local(root, read["FACES_DIR"]) / "faces.json"), "q95")
    boxes = read["DETR_DIR"]
    require(cfg["detr_inputs"] == dict(frozen.di.summarize(local(root, boxes)), dir=boxes), "detector")
    edge, env = cfg["edges"], cfg["envelope"]
    require(edge["period"] == p and edge["version"] == "v3" and "i472_neighbour" not in edge
            and edge["surfaces"] == (oa.SURFACES if p == "oa" else []), "native edges")
    require(env["version"] == "v0" and env["candidates"] == (5 if p == "oa" else 0), "envelopes")
    if p == "oa":
        require(edge["manifest_sha1"] == pair.sha1(local(root, read["EDGES_DIR"]) / "edges.json")
                and env["manifest_sha1"] == pair.sha1(local(root, read["ENVELOPE_DIR"]) / "faces.json")
                and env["detr_checkpoint_sha1"] == frozen.di.CKPT_SHA1, "OA extra inputs")


def progress(ctx, reader, read, items, expected):
    p = read["READ_PERIOD"]
    folder = ctx.run_dir(command(p)[-1])
    require(not folder.is_symlink() and not folder.is_junction(), "linked output")
    if not folder.exists():
        return 0
    check_config(ctx.root, ondisk.RunConfig.read(folder / "config.json").as_dict(), read, reader)
    done = predictions(folder, items, p, reader)
    require(all(value == expected[i] for i, value in done.items()), "E4 layout differs from B79")
    return len(done)


def run_period(ctx, period, readers, preflight):
    read, items, expected = guarded(ctx, period, readers)
    argv = command(period)
    count = progress(ctx, readers["e4"], read, items, expected)
    env = dict(read, **base.VERSION)
    if preflight:
        rc, text = ctx.run(argv, dict(env, INPUTS_ONLY="1", CUDA_VISIBLE_DEVICES="-1"), UNSET, capture=True)
        if ctx.mode != "plan":
            require(rc == 0 and "INPUTS OK:" in text and f"({len(items)} tablets)" in text, "inputs")
        return None
    dst = argv[-1]
    if count < len(items):
        gpufree.check(ctx)
        if ctx.run_dir(dst).exists():
            env["RESUME"] = "1"
        ctx.run(argv, env, UNSET, writes=dst)
    if not ctx.live:
        return None
    require(progress(ctx, readers["e4"], read, items, expected) == len(items), "incomplete E4 read")
    inventory(ctx.root, period)
    control(ctx, period, items)
    folder = ctx.run_dir(dst)
    return dict(run=dst, n=len(items), reused=count, config_sha=digest(folder / "config.json"),
                preds_sha=digest(folder / "preds.parquet"), control=SOURCES[period].DST, layout=LAYOUTS[period])


def decide(results):
    verdict = "READ" if results else "REHEARSED"
    return dict(verdict=verdict, line=f"VERDICT I-686: {verdict}", inputs=INPUTS, controls=CONTROLS,
                final=pair.EXPORT_SHA256, periods=results)


def screen(profile, ctx, _src, _done):
    try:
        require(bool(pair.EXPORT_SHA256), "I-713 E4 export not pinned")
        readers = pair.readers(ctx.root)
        for period in SOURCES:
            run_period(ctx, period, readers, True)
        if ctx.preflight_only:
            raise profilejob.Preflight
        results = {}
        for period in SOURCES:
            result = run_period(ctx, period, readers, False)
            if ctx.live:
                results[period] = result
        require(pair.readers(ctx.root) == readers, "reader drift")
        return profile.decide(results)
    except (OSError, ValueError, KeyError, frozen.di.DetrInputError, frozen.fc.FaceSetError) as exc:
        ctx.stop(str(exc))
        return profile.decide({})


PROFILE = replace(
    base.PROFILE,
    title="E4 q95 OA and LB validation",
    question="Can E4 read the 297 matched validation layouts under native v3?",
    rule="Pin both historical controls and require identical surfaces, bands and fallbacks. No scoring.",
    arms=tuple(profilejob.Arm(f"_i686_e4_{p}", ()) for p in SOURCES),
    screen=screen,
    decide=decide,
)
