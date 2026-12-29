"""I-454, an optional training-only CTC branch. Never attach it to the exported reader.

Both probe arms preserve the persistent loader's python and numpy streams over a restart. A new
multi-worker iterator also discards its first sampler draw, so defer that draw on resume (a fresh
run must keep it for batch_memory). Without INTERMEDIATE_CTC, Probe hands the loader to
loader_streams.Streams (I-636), which also keeps the MASKING, AUGMENT and LINE_CUT generators.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median
from typing import Any, TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterator

import torch
from torch import nn

from cuneiform.errors import CheckFailedError, ConfigError, StaleArtifactError
from cuneiform.reader import face_ctc as F, loader_streams as LS
from cuneiform.reader.convnext_trunk import CnxTrunk
from cuneiform.reader.loader_streams import Collate, Deferred, worker_state  # noqa: F401 - I-454's names

WEIGHT = 0.1
WATCH = 32
KEY = "intermediate_ctc"


def local_head(net: F.FaceCTC, prior: float) -> nn.Conv2d:
    with torch.random.fork_rng(devices=[]):
        head = nn.Conv2d(net.hrnn.input_size, net.fc.out_features, (1, 3), padding=(0, 1))
    F.init_blank_bias(head, prior)
    return F.channels_last(head.to(net.fc.weight.device))


def gradient(loss: torch.Tensor, projection: list[nn.Parameter]) -> torch.Tensor:
    pieces = torch.autograd.grad(loss, projection, retain_graph=True)
    return torch.cat([p.flatten() for p in pieces])


@dataclass
class WorkerStreams:
    workers: int
    states: dict[int, Any]

    def restore(self, index: int) -> None:
        if index in self.states:
            py, numpy_state = self.states[index]
            LS.set_python(py)
            LS.set_numpy(numpy_state)


class Probe:
    def __init__(self, mode: str | None, net: F.FaceCTC, prior: float | None, workers: int) -> None:
        self.mode = mode
        self.streams = WorkerStreams(workers, {})
        self.ordinary = LS.Streams(workers)
        self.history: list[dict[str, float]] = []
        self.head = None
        self.trainable: nn.Module = net
        if mode is not None:
            if prior is None or not isinstance(net.cnn, CnxTrunk):
                raise ConfigError(reason="INTERMEDIATE_CTC needs fresh ConvNeXt heads with BLANK_INIT=prior and plain CTC",
                                  setting="INTERMEDIATE_CTC")
            self.projection = net.cnn.new_params()
            if mode == "aux":
                self.head = local_head(net, prior)
                self.trainable = nn.ModuleList([net, self.head])

    def record(self) -> dict[str, Any]:
        return {KEY: {"mode": self.mode, "weight": WEIGHT if self.head else 0.0, "steps": self.history,
                      "workers": self.streams.workers}} if self.mode is not None else {}

    def state(self) -> dict[str, Any]:
        if self.mode is None:
            return self.ordinary.state()
        if not self.streams.workers:
            self.streams.states[0] = worker_state()
        return {**self.record(), "intermediate_rng": self.streams.states,
                "intermediate_head": self.head.state_dict() if self.head else None}

    def resume(self, state: dict[str, Any]) -> None:
        if (state.get(KEY) or {}).get("mode") != self.mode:
            raise StaleArtifactError(reason="state.pt was written with another INTERMEDIATE_CTC")
        if self.mode is None:
            self.ordinary.resume(state)
        else:
            self.history = state[KEY]["steps"]
            if self.record()[KEY] != state[KEY]:
                raise StaleArtifactError(reason="INTERMEDIATE_CTC weight or worker count changed")
            if self.head:
                self.head.load_state_dict(state["intermediate_head"])
            self.streams.states = state["intermediate_rng"]
            if not self.streams.workers:
                self.streams.restore(0)

    def loader(self, dataset: Any, sampler: Any, collate: Any, start: int) -> dict[str, Any]:
        if self.mode is None:
            return self.ordinary.loader(dataset, sampler, collate, start)
        if not self.streams.workers:
            return {"batch_sampler": sampler, "collate_fn": collate}
        return {"batch_sampler": Deferred(sampler) if start else sampler,
                "collate_fn": Collate(collate), "worker_init_fn": self.streams.restore}

    def batches(self, loader: Any) -> Iterator[Any]:
        if self.mode is None:
            yield from self.ordinary.batches(loader)
            return
        if not self.streams.workers:
            yield from loader
            return
        for x, sizes, targets, worker, rng in loader:
            self.streams.states[worker] = rng
            yield x, sizes, targets

    def forward(self, net: F.FaceCTC, x: torch.Tensor, sizes: list[tuple[int, int]]
                ) -> tuple[tuple[torch.Tensor, list[int]], torch.Tensor | None]:
        if self.head is None:
            return cast("tuple[torch.Tensor, list[int]]", net(x, sizes)), None
        grid = net.cnn(x)
        main = F.flatten_cells(net.cells(grid), sizes)
        aux, _ = F.flatten_cells(self.head(grid).permute(0, 2, 3, 1), sizes)
        return main, aux

    def loss(self, log_probs: torch.Tensor, logits: torch.Tensor | None, ctc: nn.CTCLoss,
             args: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        main = cast("torch.Tensor", ctc(log_probs.permute(1, 0, 2), *args))
        aux = None if logits is None else cast("torch.Tensor", ctc(logits.float().log_softmax(-1).transpose(0, 1), *args))
        if self.mode is not None and len(self.history) < WATCH:
            self.observe(main, aux)
        return main if aux is None else main + WEIGHT * aux

    def observe(self, main: torch.Tensor, aux: torch.Tensor | None) -> None:
        g = gradient(main, self.projection)
        step = {"main": float(main.detach()), "main_norm": float(g.norm())}
        if aux is not None:
            a = gradient(WEIGHT * aux, self.projection)
            step.update(aux=float(aux.detach()), weighted_norm=float(a.norm()),
                        cosine=float(nn.functional.cosine_similarity(a, g, dim=0)))
        self.history.append(step)
        print(f"INTERMEDIATE_CTC {len(self.history)} {step}", flush=True)
        if not all(map(math.isfinite, step.values())) or not step["main_norm"]:
            raise CheckFailedError(reason="INTERMEDIATE_CTC nonfinite diagnostic or zero main gradient", check="invariant")
        if (len(self.history) == WATCH and aux is not None
                and median(s["weighted_norm"] / s["main_norm"] for s in self.history) > 1):
            raise CheckFailedError(reason="INTERMEDIATE_CTC weighted auxiliary gradient dominates the shared projection",
                                   check="invariant")


def initialize(net: F.FaceCTC, tr: list[dict[str, Any]], blank_rule: str, setting: str | None
               ) -> tuple[dict[str, Any], float | None]:
    prior = None
    blank_st: dict[str, Any] = {"rule": blank_rule}
    if blank_rule == "prior":                         # fresh heads only; no random draw (streams unchanged)
        p_b = F.blank_frame_share(tr)
        prior = p_b
        b0 = F.init_blank_bias(net.fc, p_b)
        blank_st = {"rule": blank_rule, "p_blank": round(p_b, 6), "bias": round(b0, 4)}
        print(f"BLANK_INIT=prior{'' if setting not in (None, "") else ' (BLANK_INIT unset: the default for a fresh head)'}: "
              f"expected blank frame share {p_b:.4f} of the training faces; blank bias {b0:.3f}", flush=True)
    return blank_st, prior


class LossSum:
    """The epoch's summed training loss: a float64 tensor on the device adding the float32 losses in order, read when
    printed (the same IEEE double sums as Python floats of loss.item())."""
    def __init__(self) -> None:
        self.v = 0

    def add(self, loss: torch.Tensor) -> None:
        self.v = self.v + loss.detach().double()

    def value(self) -> float:
        return float(self.v)
