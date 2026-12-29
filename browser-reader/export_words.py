"""Compile optional browser word assets from the pinned Reader 1.0 ONNX ZIP.

Run with the sibling Reader package and its portable dependencies installed.
The graph inputs, vocabulary and all label spellings come from verified files.
The conversion can take several minutes. No model inference or network is used.
"""

import argparse
import base64
import hashlib
import io
import json
import tempfile
import zipfile
from functools import cache
from pathlib import Path

from cuneiform import (
    atf,
    edition,
    plainstate,
    reading,
    rootswitch,
    word_abstention,
    writing,
)

from export_periods import RELEASE_SHA256, read_manifest


def verified(archive, entry):
    name = entry["name"]
    if archive.getinfo(name).file_size != entry["size"]:
        raise ValueError(f"Wrong size for {name}")
    raw = archive.read(name)
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"Wrong hash for {name}")
    return raw


def encode(data):
    return (
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def publish(dest, name, data):
    path = dest / name
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflict at {name}. Build into a fresh directory.")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return {
        "file": name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


@cache
def spell(sign, value, det):
    """The public v7 display spelling, with a distinct state for a literal sign fallback."""
    try:
        raw = reading.sign_words([sign], [(value, det, True)])
        display = word_abstention.abstain_v7([sign], raw)
    except ValueError:
        return None
    return display.words[0]["w"], det, bool(display.withheld_signs)


def tables(model, indices):
    """Compile both backoff searches, retaining separate hits for labels and word ends."""
    forms, codes, tables = [], {}, []
    base = len(indices)
    if base**5 >= 2**53:
        raise ValueError("Sign vocabulary exceeds exact lookup key range")

    def form(text):
        if text not in codes:
            codes[text] = len(forms)
            forms.append(text)
        return codes[text]

    for i, (labels, ends) in enumerate(zip(model.label, model.end, strict=True)):
        rows = []
        for context in sorted(labels.keys() | ends.keys()):
            if any(s not in indices for s in context):
                continue
            label, count = labels.get(context, (None, 0))
            end, occurrences = ends.get(context, (None, 0))
            if i < 4:
                if count < 2:
                    label = None
                if occurrences < 2:
                    end = None
            if label is None and end is None:
                continue
            key = 0
            for s in context:
                key = key * base + indices[s]
            sign = context[reading.CENTRE[i]]
            index = form(spell(sign, *label)) if label is not None else -1
            # 0 for no word-end hit, 1 for continue, 2 for end of word.
            code = 3 * (index + 1) + (0 if end is None else 1 + int(end))
            rows.append((key, code))
        flat = []
        for key, code in sorted(rows):
            flat.extend((key, code))
        tables.append(flat)
    defaults = [-1 if s == "#" else form(spell(s, s.lower(), False)) for s in indices]
    return {"tables": tables, "defaults": defaults, "forms": forms}


@cache
def bare_sign(value):
    token = writing.catf_sign(value) if value.startswith("|") else value
    lines = atf.parse("1. " + token, **atf.gold_parse_options("v7")).lines
    if len(lines) == 1 and lines[0].raw == token and len(lines[0].tokens) == 1:
        obj = lines[0].tokens[0]
        if isinstance(obj, atf.Sign) and obj == atf.Sign(value, obj.sign):
            return obj.sign
    return None


@cache
def may_withhold(value):
    try:
        word_abstention._literal("AN", value)
    except ValueError:
        return False
    return True


@cache
def qualified(sign, value):
    token = writing.catf_sign(value) if value.startswith("|") else value
    q = f"{token}({writing.catf_sign(sign)})"
    rows = atf.parse("1. " + q, **atf.gold_parse_options("v7")).lines
    return (
        len(rows) == 1
        and rows[0].raw == q
        and rows[0].tokens == [atf.Sign(value, sign)]
    )


def neural_spellings(meta, indices):
    """Compile the parser's spelling decision for every reachable network output.

    Codes: 0 unsupported, 1 bare value, 2 value with sign qualifier, 3 withheld.
    No lexical assumptions or score-based filtering at inference time.
    """
    known = {s: i for i, s in enumerate(meta["signs"]) if s in indices}
    if meta["signs"][:2] != ["<pad>", "<unk>"]:
        raise ValueError("Unexpected word input vocabulary")
    labels = [
        (writing.catf_sign(v) if v.startswith("|") else v, det)
        for v, det in meta["labels"]
    ]
    rows = {}
    for s, i in known.items():
        raw = writing.catf_sign(s)
        try:
            literal = word_abstention._sign_literal(s)
            literal = writing.strict_written_value(literal, s, gold_parse="v7")
        except ValueError:
            literal = None
        decisions = bytearray()
        for v, _det in meta["labels"]:
            value = edition._export_label(v, s, "v7")
            if bare_sign(value) == s:
                code = 1
            elif qualified(s, value):
                code = 2
            elif literal and may_withhold(v):
                code = 3
            else:
                code = 0
            decisions.append(code)
        rows[indices[s]] = [
            i,
            raw,
            literal,
            base64.b64encode(decisions).decode("ascii"),
        ]
    return {"labels": labels, "rows": rows}


def compile_period(archive, files, manifest, dest, period, indices):
    paths = manifest["paths"]
    entry = files[paths.get("onnx_words", paths["words"])]
    raw = verified(archive, entry)
    record = {"source": entry["sha256"]}
    if "onnx_words" in paths:
        import onnxruntime as ort

        config = ort.SessionOptions()
        config.intra_op_num_threads = 1
        config.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        graph = ort.InferenceSession(raw, config, providers=["CPUExecutionProvider"])
        meta = json.loads(graph.get_modelmeta().custom_metadata_map[reading.TAGGER_KEY])
        model = reading.ReadingModel(
            *(reading._tables_of(meta["backoff"][key]) for key in ("label", "end"))
        )
        payload = tables(model, indices)
        payload["neural"] = neural_spellings(meta, indices)
        record["network"] = publish(dest, f"words-{period}.onnx", raw)
    else:
        # Hash verified, no global names or class constructors allowed.
        model = reading.ReadingModel(*plainstate._Plain(io.BytesIO(raw)).load())
        payload = tables(model, indices)
    record["table"] = publish(dest, f"words-{period}.json", encode(payload))
    return record


def export(archive, dest, selected, work):
    release = read_manifest(archive, "release.json", RELEASE_SHA256)
    periods = {}
    common = None
    for code, key in release["periods"].items():
        if code == "ed3" or (selected and code not in selected):
            continue
        man = read_manifest(archive, key, release["manifests"][key])
        if man["reader_parse"]["version"] != "v7":
            raise ValueError(f"Unsupported parser for {code}")
        files = {f["install"]: f for f in man["files"]}
        ref = files["ref/ogsl/ogsl/ogsl-sl.json"]
        vocab = files[man["paths"]["model"] + "/vocab.json"]
        if common is None:
            common = ref, vocab
            target = work / "ogsl" / "ogsl" / "ogsl-sl.json"
            target.parent.mkdir(parents=True)
            target.write_bytes(verified(archive, ref))
            rootswitch.use_ref(work)
            tokens = json.loads(verified(archive, vocab))
            mapping = {t: edition.line_signs(t, gold_parse="v7") for t in tokens}
            flat = [s for row in mapping.values() for s in row]
            if (
                flat != edition.line_signs(" ".join(tokens), gold_parse="v7")
                or "#" in flat
            ):
                raise ValueError(
                    "Cannot decompose the Reader vocabulary token by token"
                )
            indices = {s: i for i, s in enumerate(["#", *sorted(set(flat))])}
            translations = {t: [indices[s] for s in row] for t, row in mapping.items()}
            lookup = publish(
                dest,
                "words-vocab.json",
                encode({"tokens": translations, "signs": list(indices)}),
            )
        if common != (ref, vocab):
            raise ValueError("Vocabularies differ")
        periods[code] = compile_period(archive, files, man, dest, code, indices)
        print(code, periods[code]["table"]["bytes"], flush=True)
    if not periods or (selected and set(periods) != set(selected)):
        raise ValueError("Unknown or missing word models")
    publish(
        dest,
        "words.json",
        encode({"version": release["version"], "vocab": lookup, "periods": periods}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--periods", nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(args.archive) as source,
        tempfile.TemporaryDirectory(dir=args.output) as scratch,
    ):
        export(source, args.output, args.periods, Path(scratch))
