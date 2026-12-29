"""I-717. Joint E24 on F-0712's matched added-period inputs, using its native decoder.

Only OAkk and whole ED III have parity with the archived panel. Use the
corrected Ach75 and q95 OA150/LB147 sources directly. No archived LB reads.
"""

from dataclasses import replace
from pathlib import PurePosixPath

from cuneiform import idaliases, ondisk, runs
from cuneiform.jobs import gpufree, profilejob
from cuneiform.paths import repo_files
from jobs.specs import i686_ach75 as ach, i686_e4 as live, i713_inputs as frozen, i713_validate as pair
from jobs.specs import i717_original as joint
from jobs.specs.i686_wlive import pinned
from jobs.specs.i713_inputs import digest, require, signature

SIZES = dict(ach=75, ed3=150, lb=147, oa=150, oakk=150)
ROSTERS = dict(frozen.ROSTERS, lb="38a238b2268403da36bdcd51cfc48bf24f323c35e885682dd7b32f3ae81e8348")
CONTROLS = {
    "i686_ach75": "fd5d26b2596e25ef9b217d4566d9dc9a04ca0909f2c855b472282736fd77064a",
    "i686_e4": "e60e4658f1629529c3b3a92b54a3d8ec2f9f01366204fba59f933c40392a7a09",
    "i713_validate": "f02b9048584e6fc1a19b841125f23eed0a07c4ec37bab9a71078e9fdb1d7dd07",
}
PARITY = {
    "oakk": "c68923fdc05fb8d62bbca5c1f84452d11929d77aefd7099ac7269025bcade8a5",
    "ed3": "d857188c32dbcac9ad232d30b05afb56eec73d628972c1714bc4f6190aff613a",
}


def command(p):
    source = live.SOURCES[p].SRC if p in live.SOURCES else frozen.pilot.command(p, "b")["argv"][2]
    return [live.base.SCRIPT, joint.MODEL, source, f"i717-{p}-e24.{PurePosixPath(joint.MODEL).name}.sign"]


def layout(p, folder, items, reader, ledger):
    if p not in PARITY:
        return live.predictions(folder, items, p, reader)
    ids = runs.pred_pids(folder)
    require(len(ids) == len(set(ids)) and set(ids) <= items.keys(), "parity roster")
    rows = runs.preds(folder, pids=ids) if ids else {}
    require(set(rows) == set(ids), "missing predictions")
    out = {}
    for i, row in rows.items():
        rec = ledger[i]
        faces = rec["faces"]
        expected = dict(crops={s: r["crop"] for s, r in faces.items()},
                        detector={s: r["winner"] for s, r in faces.items()})
        require(expected == items[i] and row.get("faces_absent", {}) == rec["absent_saved"]
                and row["scale_fallback"] == {s: r["fallback"] for s, r in faces.items() if r["fallback"]}
                and row.get("faces_banded", []) == [band for s in rec["order"] for band in faces[s]["bands"]],
                "parity layout drift")
        out[i] = pair.check_row(i, row, expected, p, reader)
    return out


def controls(ctx, p, items, readers, ledger):
    job = "i713_validate" if p in PARITY else "i686_ach75" if p == "ach" else "i686_e4"
    receipt = pinned(repo_files.log_file(f"{job}.verdict.json", ctx.root), CONTROLS[job])
    require(receipt["verdict"] == "READ" and receipt["final"] == pair.EXPORT_SHA256, "reference verdict")
    if p in live.SOURCES:
        refs = {"e4": receipt["periods"][p]}  # live.guarded already verifies B79
        expected = live.LAYOUTS[p]
    elif p == "ach":
        refs, expected = receipt["arms"], receipt["layout"]
    else:
        refs, expected = receipt["periods"][p], None
    result = {}
    for arm, ref in refs.items():
        folder = ctx.run_dir(ref["run"])
        require(ref["n"] == len(items) and digest(folder / "config.json") == ref["config_sha"]
                and digest(folder / "preds.parquet") == ref["preds_sha"], "reference drift")
        rows = layout(p, folder, items, readers[arm], ledger)
        require(rows.keys() == items.keys() and (not result or result == rows), "reference layout mismatch")
        result = rows
    require(expected is None or signature(result) == expected, "layout signature")
    return result


def prepare(ctx, p, reader, readers):
    ledger = {}
    candidates = {"e24": reader}
    if p in live.SOURCES:
        read, items, _ = live.guarded(ctx, p, candidates)
    elif p == "ach":
        read, items, _ = ach.inventory(ctx)
        ach.guard(ctx.root, sorted(items), candidates, read)
    else:
        rec = pinned(ctx.root / f"logs/openai-parity686/{p}.json", PARITY[p])
        read, items = pair.guarded(ctx, p, candidates)
        ledger = rec["rows"]
        require(rec["inputs"] == frozen.PINS[p] and ledger.keys() == items.keys(), "parity receipts")
    require(len(items) == SIZES[p] and signature(sorted(items)) == ROSTERS[p], "unexpected roster")
    return read, items, ledger, controls(ctx, p, items, readers, ledger)


def progress(ctx, argv, evidence, reader):
    read, items, ledger, expected = evidence
    p = evidence[0]["READ_PERIOD"]
    folder = ctx.run_dir(argv[-1])
    require(not folder.is_symlink() and not folder.is_junction(), "linked output")
    if not folder.exists():
        return 0
    cfg = ondisk.RunConfig.read(folder / "config.json").as_dict()
    live.check_config(ctx.root, cfg, read, reader, argv=argv)
    rows = layout(p, folder, items, reader, ledger)
    require(all(row == expected[i] for i, row in rows.items()), "validation layout drift")
    return len(rows)


def run(ctx, argv, evidence, reader, preflight):
    p = evidence[0]["READ_PERIOD"]
    count = progress(ctx, argv, evidence, reader)
    env = dict(evidence[0], **live.base.VERSION)
    if preflight:
        rc, text = ctx.run(argv, dict(env, INPUTS_ONLY="1", CUDA_VISIBLE_DEVICES="-1"), live.UNSET, capture=True)
        if ctx.mode != "plan":
            require(rc == 0 and "INPUTS OK:" in text and f"({SIZES[p]} tablets)" in text, "inputs")
        return None
    dst = argv[-1]
    folder = ctx.run_dir(dst)
    if count < SIZES[p]:
        gpufree.check(ctx)
        if folder.exists():
            env["RESUME"] = "1"
        ctx.run(argv, env, live.UNSET, writes=dst)
    if not ctx.live:
        return None
    require(progress(ctx, argv, evidence, reader) == SIZES[p], "incomplete validation read")
    return dict(run=dst, n=SIZES[p], reused=count, config_sha=digest(folder / "config.json"),
                preds_sha=digest(folder / "preds.parquet"), layout=signature(evidence[3]))


def decide(results):
    require(not results or results.keys() == SIZES.keys(), "missing period")
    verdict = "READ" if results else "REHEARSED"
    return dict(verdict=verdict, line="VERDICT I-717: " + verdict, periods=results, controls=CONTROLS,
                training=joint.TRAIN_COMMIT, export=joint.EXPORT_SHA256, rosters=ROSTERS, parity=PARITY)


def screen(profile, ctx, _src, _done, *, candidate=None, command_for=None):
    candidate = candidate or joint.candidate
    command_for = command_for or (lambda p, _arm: command(p))
    try:
        arm = candidate(ctx.root)
        reader = live.base.Reader(PurePosixPath(arm.model), arm.weights, arm.reader)
        readers = pair.readers(ctx.root)
        evidence = {p: prepare(ctx, p, reader, readers) for p in SIZES}
        seen = {frozen.seeds.LB_HELD_OUT, "P363858", "P364062"}
        for p, data in evidence.items():
            for i in data[1]:
                group = idaliases.close([i])
                require(group.isdisjoint(seen), "excluded or overlapping object")
                seen.update(group)
            run(ctx, command_for(p, arm), data, reader, True)
        if ctx.preflight_only:
            raise profilejob.Preflight
        results = {}
        for p, data in evidence.items():
            result = run(ctx, command_for(p, arm), data, reader, False)
            if ctx.live:
                require(data == prepare(ctx, p, reader, readers), "input drift")
                results[p] = result
        require(candidate(ctx.root) == arm and pair.readers(ctx.root) == readers, "reader drift")
        return profile.decide(results)
    except (OSError, ValueError, KeyError, frozen.di.DetrInputError, frozen.fc.FaceSetError) as exc:
        ctx.stop(str(exc))
        return profile.decide({})


PROFILE = replace(
    live.PROFILE,
    card="I-717",
    title="Joint E24 on the 672 matched added-period validation objects",
    question="Can the joint candidate reproduce the native F-0712 layouts?",
    rule="Require both control receipts and matched geometry. No scoring or selection.",
    arms=tuple(profilejob.Arm(f"_i717_added_{p}", ()) for p in SIZES),
    screen=screen,
    decide=decide,
)
