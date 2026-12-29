"""Train a word model (sign names -> values, determinatives, word ends; cuneiform.reading, FINDINGS §63) on CPU from a
period's training pairs (cuneiform.wordpairs, python -m cuneiform.word_pairs_build; IDEAS I-293).
  --kind bilstm   the BiLSTM tagger (reading.TaggerNet, 2 x 256 bidirectional over 128-d sign embeddings), on the pairs
                  less a seeded 2% of their texts (split seed 0, whatever --seed), which picks the epoch (best share
                  of signs with label and word end both right). Labels seen < 2 times are not trained (the tagger never
                  outputs them); the backoff model, fitted on the same training texts and saved inside the .pt,
                  labels the signs the tagger has no embedding for (seen < 2 times).
  --kind backoff  the backoff model (reading.ReadingModel) on every pair (no parameter is tuned), saved as a .pkl.
  --noise P       (bilstm) replace each input sign with probability P by a sign drawn from the training sign
                  frequencies, the label unchanged: the tagger learns to read a value from its context when the sign
                  reader got the sign wrong (the scorer compares values, not sign names). Off (0) by default.
  --source S      train on the pair texts of one source only (cdli or ebl: one edition convention, e.g. NA's eBL
                  {gisz} against CDLI's {gesz}; IDEAS I-548); the held-out split is drawn from those texts, the guards
                  stay the whole pair file's. Every source by default.
Beside OUT it writes OUT's stem + .meta.json: the pairs file and sidecar with their SHA-1s, the arguments, the held-out
split, the score per epoch and the model file's SHA-1, so a reader's guard (wordpairs.tablet_problem) can check a run's
tablets against the training texts. Old models (data/models/reading/tagger_*.pt, before 2026-11-29) were trained by
this script's earlier form straight from the CDLI 2022 corpus and record no meta.json.
usage: python -m cuneiform.word_model_train CODE OUT [--kind bilstm|backoff] [--epochs 4] [--threads 2] [--seed 0] [--noise 0]
       [--source cdli|ebl]
       (CODE: ur3 | ob | mb | nb | na, the pairs of wordpairs.pairs_path(CODE); or --pairs FILE)"""
from collections.abc import Callable, Iterable, Iterator
from typing import Any
import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

from cuneiform.errors import ConfigError, CuneiformError, GuardError
from cuneiform import reading as Rd, wordpairs as W
from cuneiform.paths import code_state as CS
from cuneiform import ondisk_files as ODF
from cuneiform.paths.data_root import REPO as HERE

HELD_FRAC, HELD_MIN, SPLIT_SEED = 50, 50, 0       # 1/50 of the texts, at least 50


def heldout(pids: Iterable[str]) -> set[str]:
    """The held-out texts: a seeded 2% (at least HELD_MIN) of the pair file's texts, the same for every --seed."""
    pids = sorted(pids)
    random.Random(SPLIT_SEED).shuffle(pids)
    return set(pids[:max(HELD_MIN, len(pids) // HELD_FRAC)])


def rows(pairs: Path, source: str | None) -> Iterator[dict[str, Any]]:
    """The pair file's rows, only those of SOURCE (cdli or ebl) when given."""
    return (r for r in W.read_pairs(pairs) if source is None or r["src"] == source)


def split_lines(pairs: Path, held: set[str], source: str | None = None) -> tuple[list[Any], list[Any]]:
    """(training lines, held-out lines) as line_tokens tuples, streamed from the pair file (no row is kept)."""
    tr, va = [], []
    for r in rows(pairs, source):
        (va if r["pid"] in held else tr).extend([tuple(t) for t in ln] for ln in r["lines"] if ln)
    return tr, va


def batches(data: list[Any], size: int, rng: random.Random | None = None) -> Iterator[Any]:
    """Length-sorted batches of DATA, in a shuffled order when RNG is given."""
    import torch
    idx = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    bs = [idx[i:i + size] for i in range(0, len(idx), size)]
    if rng is not None:
        rng.shuffle(bs)
    for b in bs:
        L = max(len(data[i][0]) for i in b)
        x = torch.zeros(len(b), L, dtype=torch.long); yl = torch.full((len(b), L), -100); ye = torch.full((len(b), L), -100)
        for j, i in enumerate(b):
            s, lab, end = data[i]
            x[j, :len(s)] = torch.tensor(s); yl[j, :len(s)] = torch.tensor(lab); ye[j, :len(s)] = torch.tensor(end)
        yield x, yl, ye


def recorded_path(pairs: Path) -> str:
    """PAIRS as the meta.json records it: data/... under the data root (evalsets.repo_path resolves it there), else
    absolute. Relative to the data root's parent, a file elsewhere in that tree (a worktree's own pairs, inside the
    main checkout) would resolve against the reading checkout instead."""
    data = W.E.data_dir().resolve()
    p = pairs.resolve()
    return "data/" + p.relative_to(data).as_posix() if p.is_relative_to(data) else str(p)


def commit() -> str:
    return CS.commit(HERE)      # stops with git's reason when there is none (I-446)


def train_bilstm(tr: list[Any], va: list[Any], out: Path, epochs: int, seed: int, noise: float,
                 log: Callable[[str], object]) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = random.Random(seed)
    sc = Counter(t[0] for ln in tr for t in ln); lc = Counter((t[1], t[3]) for ln in tr for t in ln)
    backoff = Rd.ReadingModel.fit(tr)
    tagger = Rd.TaggerNet(sorted(s for s, c in sc.items() if c >= 2), sorted(lab for lab, c in lc.items() if c >= 2), backoff)
    enc = lambda ln: (tagger.encode([t[0] for t in ln]), [tagger.lidx.get((t[1], t[3]), -100) for t in ln],  # noqa: E731
                      [int(t[2]) for t in ln])
    dtr, dva = [enc(ln) for ln in tr], [enc(ln) for ln in va]
    tr.clear(); va.clear()                         # the encoded lines are all training needs from here
    vocab = [tagger.sidx[s] for s in tagger.signs[2:]]
    weights = [sc[s] for s in tagger.signs[2:]]
    log(f"train lines {len(dtr)}, held-out lines {len(dva)}, signs {len(tagger.signs)}, labels {len(tagger.labels)}")
    opt = torch.optim.Adam(tagger.net.parameters(), lr=2e-3); ce = nn.CrossEntropyLoss(ignore_index=-100)
    best, hist = -1.0, []
    for ep in range(epochs):
        t0 = time.time()
        tagger.net.train(); tl = n = 0
        for x, yl, ye in batches(dtr, 64, rng):
            if noise:
                m = (torch.rand(x.shape) < noise) & (x > 0)
                k = int(m.sum())
                if k:
                    x = x.clone(); x[m] = torch.tensor(rng.choices(vocab, weights, k=k))
            lab, end = tagger.net(x)
            loss = ce(lab.flatten(0, 1), yl.flatten()) + ce(end.flatten(0, 1), ye.flatten())
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item(); n += 1
        tagger.net.eval(); ok = tot = 0
        with torch.no_grad():
            for x, yl, ye in batches(dva, 256):
                lab, end = tagger.net(x); m = ye != -100
                ok += ((lab.argmax(-1) == yl) & (end.argmax(-1) == ye) & m).sum().item(); tot += m.sum().item()
        acc = ok / max(1, tot)  # ty: ignore[division-by-zero]  (ty reads ok as 0 past torch.no_grad(); max(1, .) is never 0)
        hist.append({"epoch": ep + 1, "loss": round(tl / max(1, n), 4), "heldout_sign_acc": round(acc, 4),
                     "minutes": round((time.time() - t0) / 60, 1)})
        log(f"ep {ep + 1} loss {tl / max(1, n):.3f} held-out sign acc (label and word end) {acc:.4f} "
            f"({hist[-1]['minutes']} min)")
        if acc > best:
            best = acc; tagger.save(out)
    return {"epochs": hist, "chosen_epoch": max(hist, key=lambda h: h["heldout_sign_acc"])["epoch"],
            "heldout_sign_acc": best, "n_signs": len(tagger.signs), "n_labels": len(tagger.labels)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("code", choices=sorted(W.PERIODS)); ap.add_argument("out")
    ap.add_argument("--pairs", default=None, help="a pair file (default: wordpairs.pairs_path(CODE))")
    ap.add_argument("--kind", choices=("bilstm", "backoff"), required=True)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--source", choices=("cdli", "ebl"), default=None,
                    help="train on the pairs of this source only (an edition convention, IDEAS I-548)")
    a = ap.parse_args()
    pairs = Path(a.pairs) if a.pairs else W.pairs_path(a.code)
    src = W.read_sources(pairs)                      # stops on a sidecar that is not this file's
    if src["code"] != a.code or W.sealed_problem(pairs, src) not in (None, ""):
        sys.exit(f"{pairs} holds the pairs of {src['code']}, not {a.code}" if src["code"] != a.code
                 else W.sealed_problem(pairs, src))
    why, guard = W.relatives_problem(src["ids"]), "relatives"   # the frozen sets' relatives (IDEAS I-474): rebuild
    if why in (None, ""):
        why, guard = W.rescreen_problem(pairs, "train"), "evaluation-text"   # today's guards (IDEAS I-566): rows_of
    if why not in (None, ""):
        raise GuardError(subject=str(pairs), reason=why, guard=guard)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    meta_f = out.with_name(out.stem + ".meta.json")
    log = lambda s: print(f"{a.code} {a.kind}: {s}", flush=True)  # noqa: E731
    rec = {"kind": a.kind, "code": a.code, "period": W.PERIODS[a.code]["name"], "script": "scripts/recog/train_reading_tagger.py",
           "pairs": recorded_path(pairs),
           "pairs_sha1": src["pairs_sha1"], "sources": W.sources_path(pairs).name, "sources_ids_sha1": src["ids_sha1"],
           "guarded_sha1": src["guarded_sha1"], "n_texts": src["n_texts"], "gold_words": src["gold_words"],
           "gold_parse": src["gold_parse"], "args": vars(a), "commit": commit()}
    ids = src["ids"]
    if a.source:                                     # the guards stay the whole file's (a superset of these texts)
        ids = sorted(r["pid"] for r in rows(pairs, a.source))
        if not ids:
            raise ConfigError(subject=str(pairs), reason=f"no text of source {a.source}", setting="--source")
        rec.update(source=a.source, n_texts=len(ids))
    if a.kind == "backoff":
        m = Rd.ReadingModel.fit([tuple(t) for t in ln] for r in rows(pairs, a.source) for ln in r["lines"]); m.save(out)
        rec["trained_on"] = f"every pair of source {a.source}" if a.source else "every pair"
    else:
        import torch
        torch.set_num_threads(a.threads)
        held = heldout(ids)
        if len(held) >= len(ids):
            raise CuneiformError(subject=str(pairs), reason=f"{len(ids)} texts, all held out: too few to train a "
                                                            "tagger")
        log(f"{len(ids) - len(held)} training texts, {len(held)} held out (split seed {SPLIT_SEED})")
        rec["heldout_pids_sha1"] = W.ids_sha(held); rec["n_heldout_texts"] = len(held)
        tr, va = split_lines(pairs, held, a.source)
        rec.update(train_bilstm(tr, va, out, a.epochs, a.seed, a.noise, log))
    rec.update(model=out.name, model_sha1=W.sha1_file(out), written=time.strftime("%Y-%m-%d %H:%M"))
    ODF.WordModelMeta.write(meta_f, rec)
    log(f"-> {out} ({meta_f.name})")


if __name__ == "__main__":
    main()
