"""Which engine runs a network (IDEAS I-546): PyTorch on the weights, or onnxruntime on an ONNX file exported from them.

ONE PIPELINE: every script calls its network through one switch (the detector, cuneiform.detr_hf.Detector; the reader,
cuneiform.reader.face_onnx.load_engine in face_infer.py; the word tagger, cuneiform.reading.load_word_model), and
everything around the call (preprocessing, cell flattening, decoding, the files written) is the same code for both
engines. Research reads stay on PyTorch; the portable read can run the ONNX files, so a reader install needs
onnxruntime (~50 MB) for the networks instead of PyTorch.

Export (export()), by one of two ROUTES, opset OPSET:
  dynamo       torch.export.export(strict=False) first, because torch.onnx.export's own fallback (draft export)
               silently specialises a dynamic size to the example's (I-546 step 1, F-0217), then
               torch.onnx.export(dynamo=True) of that program, unoptimised (onnxscript 0.7.2's optimiser drops
               initialisers a Clip reads, a graph onnx.checker rejects; onnxruntime optimises the graph when it loads
               it). The detector (its export patch makes its sizes symbolic).
  torchscript  torch.onnx.export(dynamo=False) with dynamic_axes: nn.LSTM becomes ONNX's LSTM op. torch.export
               specialises an LSTM's sequence length (its decomposition loops over the time steps), so the networks
               with BiLSTMs (the face reader, the word tagger) take this route.
Every axis declared dynamic must come out symbolic in the ONNX input, and the file must run at each of CHECK's inputs
(other sizes than the example's) with PyTorch's output shapes: a graph whose inside kept the example's size fails there
instead of shipping (a symbolic input alone does not show it). The file carries metadata (metadata_props): the
network, the route, the source weights' file name and SHA-1 (what the pipeline already records of each model), the
exporter versions and the caller's own entries; a reader checks the source SHA-1 against the weights it was asked for
(check_source). Value parity is the gate's (scripts/release/onnx_gate.py), not the export's.

Running (session(), CPU): onnxruntime's CPU provider, intra-op threads, inter-op 1; arena: onnxruntime's CPU memory arena
(on by default in onnxruntime; it keeps freed blocks). A missing file stops (EngineError): an ONNX engine never falls
back to PyTorch, and PyTorch never to ONNX (rule 4)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from os import PathLike

    StrPath = str | PathLike[str]

ENGINES = ("torch", "onnx")
ROUTES = ("dynamo", "torchscript")
OPSET = 18
NETWORK_KEY = "cuneiform.network"
ROUTE_KEY = "cuneiform.route"
SOURCE_KEY = "cuneiform.source"
SOURCE_SHA1_KEY = "cuneiform.source_sha1"
EXPORTER_KEY = "cuneiform.exporter"
_TORCH_TRACE = "pkg.torch.onnx.stack_trace"


class EngineError(Exception):
    pass


def sha1_file(p: StrPath) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_file(p: StrPath) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def versions() -> dict[str, str]:
    from importlib.metadata import version
    return {p: version(p) for p in ("torch", "onnx", "onnxruntime", "onnxscript")}


@dataclass(frozen=True)
class Graph:
    """A network as export() writes it. MODULE (eval mode) is called as module(*EXAMPLE). DYNAMIC: per input (forward
    argument name, in INPUTS' order) its dynamic axes: {axis: torch.export.Dim} for dynamo, {axis: name} for
    torchscript; each must be symbolic in the written file. INPUTS, OUTPUTS: the graph's names. NETWORK: what the file
    holds (check_source). ROUTE: one of ROUTES. CHECK: inputs at other sizes the file must run with PyTorch's output
    shapes. PROPS: the caller's own metadata. PATCH: a context manager on while exporting (detr_hf.export_patch)."""
    module: Any
    example: tuple[Any, ...]
    dynamic: Mapping[str, Mapping[int, Any]]
    inputs: Sequence[str]
    outputs: Sequence[str]
    network: str
    route: str
    check: Sequence[tuple[Any, ...]] = ()
    props: Mapping[str, str] = field(default_factory=dict)
    patch: Callable[[], Any] = contextlib.nullcontext


@dataclass(frozen=True)
class CPU:
    """How onnxruntime runs a session: intra-op THREADS, and ARENA its CPU memory arena."""
    threads: int = 1
    arena: bool = True


def _torch_traces(model: Any) -> Iterator[tuple[Any, int]]:
    """Node metadata entries in inference graphs, local functions and nested subgraphs, in safe deletion order."""
    pending = [model.graph, *model.functions]
    while pending:
        for node in pending.pop().node:
            props = node.metadata_props
            for i in reversed(range(len(props))):
                if props[i].key == _TORCH_TRACE:
                    yield props, i
            for attr in node.attribute:
                if attr.HasField("g"):
                    pending.append(attr.g)
                pending.extend(attr.graphs)


def check_export_traces(path: Path) -> None:
    """Refuse an old export even if it passed numerical parity. Never rewrite a previously gated file."""
    import mmap

    # Avoid decoding another copy of a large network for each period sharing it. Only parse a possible match.
    if not path.is_file() or not path.stat().st_size:
        return  # session() diagnoses missing or invalid files
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data.find(_TORCH_TRACE.encode()) < 0:
            return
    import onnx
    if next(_torch_traces(onnx.load(path, load_external_data=False)), None) is not None:
        raise EngineError(f"{path} contains Torch stack traces with local paths. Run onnx_gate.py export "
                          "in a fresh directory and repeat the raw gate.")


def export(g: Graph, path: StrPath, source: StrPath) -> dict[str, Any]:
    """Export the network G to PATH (Graph). SOURCE: the weights file it was loaded from (its name and SHA-1 go into
    the metadata). Returns the export record: route, opset, the inputs' dims (a symbolic one by its name), seconds,
    size, SHA-256 and SHA-1, the ops, any custom domain, the checked inputs and the metadata."""
    import onnx
    import torch
    module, example, dynamic, input_names, output_names = g.module, g.example, g.dynamic, g.inputs, g.outputs
    network, route, check = g.network, g.route, g.check
    if route not in ROUTES:
        raise ValueError(f"route {route!r}: one of {ROUTES}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with g.patch(), torch.no_grad():
        if route == "dynamo":
            ep = torch.export.export(module, example, dynamic_shapes=dict(dynamic), strict=False)
            torch.onnx.export(ep, f=str(path), dynamo=True, opset_version=OPSET, input_names=list(input_names),
                              output_names=list(output_names), external_data=False, optimize=False)
        else:
            axes = {n: dict(a) for n, a in zip(input_names, dynamic.values(), strict=True)}
            torch.onnx.export(module, example, str(path), dynamo=False, opset_version=OPSET,
                              input_names=list(input_names), output_names=list(output_names), dynamic_axes=axes)
    m = onnx.load(str(path))
    for props, index in _torch_traces(m):
        del props[index]
    dims = {i.name: [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim] for i in m.graph.input}
    for name, axes in zip(input_names, dynamic.values(), strict=True):
        fixed = [a for a in axes if not isinstance(dims[name][a], str)]
        if fixed:
            path.unlink()
            raise EngineError(f"export of {network}: input {name} axes {fixed} came out fixed ({dims[name]})")
    onnx.checker.check_model(m)
    meta = {NETWORK_KEY: network, ROUTE_KEY: route, SOURCE_KEY: Path(source).name,
            SOURCE_SHA1_KEY: sha1_file(source), EXPORTER_KEY: json.dumps(versions()), **g.props}
    onnx.helper.set_model_props(m, meta)
    onnx.save(m, str(path))
    sess = session(path, CPU())
    for args in check:
        with torch.no_grad():
            want = module(*args)
        want = [w.shape for w in (want if isinstance(want, tuple) else (want,))]
        got = sess.run(list(output_names), {n: a.numpy() for n, a in zip(input_names, args, strict=True)})
        if [tuple(g.shape) for g in got] != [tuple(w) for w in want]:
            path.unlink()
            raise EngineError(f"export of {network}: at input {[tuple(a.shape) for a in args]} the ONNX file gives "
                              f"{[g.shape for g in got]}, PyTorch {want} (a size fixed inside the graph)")
    return {"network": network, "route": route, "opset": OPSET, "inputs": dims, "seconds": round(time.time() - t, 1),
            "bytes": path.stat().st_size, "sha256": sha256_file(path), "sha1": sha1_file(path),
            "ops": sorted({n.op_type for n in m.graph.node}),
            "custom_domains": sorted({n.domain for n in m.graph.node if n.domain not in ("", "ai.onnx")}),
            "checked_inputs": [[list(a.shape) for a in args] for args in check], "metadata": meta}


def session(path: StrPath, cpu: CPU) -> Any:
    """An onnxruntime CPU session of the ONNX file PATH (intra-op cpu.threads, inter-op 1, cpu.arena its memory
    arena)."""
    p = Path(path)
    if not p.is_file():
        raise EngineError(f"{p} missing: the ONNX file of this network (export it, or install a release that has it)")
    from onnxruntime import InferenceSession, SessionOptions
    so = SessionOptions()
    so.intra_op_num_threads = cpu.threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = cpu.arena
    return InferenceSession(str(p), so, providers=["CPUExecutionProvider"])


def metadata(sess: Any) -> dict[str, str]:
    return dict(sess.get_modelmeta().custom_metadata_map)


def check_source(sess: Any, path: StrPath, network: str, sha1: str | None) -> dict[str, str]:
    """The metadata of SESS (the ONNX file PATH), checked: it holds NETWORK, exported from weights of SHA-1 SHA1 (None:
    the caller has no weights file to compare; the metadata's SHA-1 is then what the run records)."""
    m = metadata(sess)
    if m.get(NETWORK_KEY) != network:
        raise EngineError(f"{path}: an ONNX file of {m.get(NETWORK_KEY)!r}, not {network!r}")
    if sha1 is not None and m.get(SOURCE_SHA1_KEY) != sha1:
        raise EngineError(f"{path} was exported from {m.get(SOURCE_KEY)} SHA-1 {str(m.get(SOURCE_SHA1_KEY))[:10]}, "
                          f"not the weights asked for (SHA-1 {sha1[:10]}): export it again")
    return m


def record(path: StrPath, sess: Any) -> dict[str, Any]:
    """What a run records of an ONNX engine: the file, its SHA-1 and the weights it was exported from."""
    m = metadata(sess)
    return {"engine": "onnx", "onnx": Path(path).as_posix(), "onnx_sha1": sha1_file(path),
            "source": m.get(SOURCE_KEY), "source_sha1": m.get(SOURCE_SHA1_KEY)}
