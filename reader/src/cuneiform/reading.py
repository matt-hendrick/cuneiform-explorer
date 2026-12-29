"""Sign names -> edition-style transliteration (IDEAS I-028, FINDINGS §63).

The face model reads sign NAMES (KA, AN, 2(ASZ)). Editions write sign VALUES in context, joined into words:
KA may be ka, dug4, inim or zu2; AN before a god's name is the determinative {d}. ReadingModel predicts, per
sign, its (value, determinative) label and whether a word ends after it, from the sign-name context alone:
a backoff over windows (s-2..s+2) -> (s-1..s+1) -> (s, s+1) -> (s-1, s) -> (s), taking the most frequent label
of the first window seen at least twice in training (always for the single sign). Training pairs come free
from any transliteration (atf.tokenize gives value and sign name), so the text side needs no images.
render() writes the words as ATF: signs joined by '-', determinatives in braces."""
from __future__ import annotations

import json
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, override

from cuneiform import atf as A
from cuneiform.writing import written_value

if TYPE_CHECKING:
    from collections.abc import Container, Iterable
    from os import PathLike

    import numpy as np
    import torch

    StrPath = str | PathLike[str]
    Token = tuple[str, str, bool, bool, bool]       # line_tokens: (sign, value, word end, determinative, visible)

Label = tuple[str, bool]                  # (value, is determinative)


def _windows(signs: list[str], k: int) -> list[tuple[str, ...]]:
    g = lambda j: signs[j] if 0 <= j < len(signs) else "#"      # noqa: E731
    return [(g(k - 2), g(k - 1), g(k), g(k + 1), g(k + 2)), (g(k - 1), g(k), g(k + 1)),
            (g(k), g(k + 1)), (g(k - 1), g(k)), (g(k),)]


# How gold words are read (IDEAS I-350), recorded by the scripts that score words against gold (word_measure's
# word-eval command, reading_eval.py) so that word scores under two readings are never compared unknowingly. v1 (until 2026-12-06):
# each space-separated piece of the raw line re-tokenized on its own under today's parse defaults, so a bracket
# spanning words marked its restored signs visible, an inline comment ("($ blank space $)") became words, and a
# line whose bracketed and bracket-free pieces disagreed had every sign marked invisible. v2: the words of the
# line's own parse (atf.Sign.word, from the tokenize walk under the parse's version), their signs the parse's.
GOLD_WORDS = "v2"


def line_words(L: A.Line) -> list[list[A.Sign]]:
    """The signs of each word of a parsed line L, in order: the signs of one word share their atf.Sign.word, the
    word tokenize's walk read them in (IDEAS I-350). A sign with no word (not made by atf.tokenize: a line built
    from other tokens) stops (rule 4): its words would be guessed."""
    out: list[list[A.Sign]] = []
    for s in L.signs:
        if s.word is None:
            raise ValueError(f"line {L.key} ({L.raw!r}): sign {s.reading!r} has no word (not tokenized by "
                             "atf.tokenize), so the line's words are unknown")
        if out and out[-1][-1].word == s.word:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def line_tokens(L: A.Line) -> list[tuple[str, str, bool, bool, bool]]:
    """(sign name, value, word ends here, determinative, visible) for each sign of a parsed line L, in its parse's
    words (line_words); `visible` is False for a sign restored, omitted or read x."""
    return [(s.sign, s.reading, i == len(w) - 1, s.det, s.visible and s.reading != "x")
            for w in line_words(L) for i, s in enumerate(w)]


def gapped_words(L: A.Line) -> set[int]:
    """The words (atf.Sign.word) of a parsed line L with a gap written in them (`a-...-ta`, `[...]-mesz`, a merged
    gap counting in each word it was written in): partly broken, so not visible words however clear their signs. A
    gap with no word stops (rule 4), as in line_words."""
    out: set[int] = set()
    for g in L.tokens:
        if isinstance(g, A.Gap):
            if g.word is None:
                raise ValueError(f"line {L.key} ({L.raw!r}): a gap has no word (not tokenized by atf.tokenize)")
            out.update(range(g.word, (g.word if g.last_word is None else g.last_word) + 1))
    return out


def written_word(w: list[A.Sign]) -> tuple[str, str]:
    """(the word written with the parse's marks, the word as words() writes it) of a word's signs W (line_words):
    restored signs in [...], omitted ones in <...>, a damaged sign with '#' (the viewer's gold words)."""
    parts = word_parts([(s.reading, s.det, i == len(w) - 1) for i, s in enumerate(w)])[0]
    t, open_ = "", None
    for sep, v, det, k in parts:
        st = w[k].status
        mark = "[" if st == "restored" else "<" if st == "omitted" else None
        if open_ and mark != open_:
            t += "]" if open_ == "[" else ">"
        t += sep + (mark if mark and mark != open_ else "") + ("{%s}" % v if det else v) + ("#" if st == "damaged" else "")
        open_ = mark
    return t + ("]" if open_ == "[" else ">" if open_ == "<" else ""), "".join(
        sep + (f"{{{v}}}" if det else v) for sep, v, det, _ in parts)


@dataclass
class ReadingModel:
    label: list[dict] = field(default_factory=list)     # per backoff level: window -> (best label, count)
    end: list[dict] = field(default_factory=list)       # per backoff level: window -> (word ends?, count)

    @classmethod
    def fit(cls, lines: Iterable[list[Token]]) -> ReadingModel:
        """lines: iterable of line_tokens() lists."""
        lab = [defaultdict(Counter) for _ in range(5)]
        end = [defaultdict(Counter) for _ in range(5)]
        for toks in lines:
            signs = [t[0] for t in toks]
            for k, (_, val, e, det, _vis) in enumerate(toks):
                for i, w in enumerate(_windows(signs, k)):
                    lab[i][w][(val, det)] += 1
                    end[i][w][e] += 1
        best = lambda tabs: [{w: (c.most_common(1)[0][0], sum(c.values())) for w, c in t.items()} for t in tabs]  # noqa: E731
        return cls(best(lab), best(end))

    @staticmethod
    def _pick(tabs: list[dict[tuple[str, ...], tuple[Any, int]]], wins: list[tuple[str, ...]]) -> Any:
        for i, w in enumerate(wins):
            hit = tabs[i].get(w)
            if hit and (hit[1] >= 2 or i == 4):
                return hit[0]
        return None

    def predict(self, signs: list[str]) -> list[tuple[str, bool, bool]]:
        """(value, determinative, word ends here) per sign; unseen signs read as their lower-cased name."""
        out = []
        for k, s in enumerate(signs):
            wins = _windows(signs, k)
            val, det = self._pick(self.label, wins) or (s.lower(), False)
            e = self._pick(self.end, wins)
            out.append((val, det, True if e is None else e))
        return out

    def save(self, path: StrPath) -> None:
        with open(path, "wb") as f:
            pickle.dump((self.label, self.end), f)

    @classmethod
    def load(cls, path: StrPath) -> ReadingModel:
        with open(path, "rb") as f:
            return cls(*pickle.load(f))


def word_parts(labels: list[tuple[str, bool, bool]]) -> list[list[tuple[str, str, bool, int]]]:
    """Words as their pieces, (separator before, value, determinative, sign index): '-' between signs,
    determinatives attached without '-' except a prefix determinative inside a word (ezem-{d}szul-gi;
    {d}en-lil2; uri5{ki}). Joining sep + ({value} or value) gives the ATF word."""
    out, cur, prev_det = [], [], True
    for k, (val, det, end) in enumerate(labels):
        if det:
            sep = "-" if (cur and not prev_det and not end) else ""
        else:
            sep = "" if (prev_det or not cur) else "-"
        cur.append((sep, val, det, k)); prev_det = det
        if end:
            out.append(cur); cur, prev_det = [], True
    if cur:
        out.append(cur)
    return out


def word_spans(labels: list[tuple[str, bool, bool]]) -> list[tuple[str, list[int]]]:
    """(ATF word, indices of its signs)."""
    return [("".join(sep + (f"{{{v}}}" if det else v) for sep, v, det, _ in w), [k for *_, k in w])
            for w in word_parts(labels)]


def words(labels: list[tuple[str, bool, bool]]) -> list[str]:
    return [w for w, _ in word_spans(labels)]


def sign_words(signs: list[str], labels: list[tuple[str, bool, bool]]) -> list[dict[str, Any]]:
    """The words of a line of read signs SIGNS (sign names) given their LABELS (a word model's predict): per word,
    'w' the word in C-ATF with each value written as written_value writes it (mu-kux(DU)), 'k' the indices of its
    signs and 'parts' its (separator, value, determinative, sign index), the value bare (word_parts). The one writer
    of words read from signs: add_words.py's words.json (so the release's and the portable read's words) and the
    viewer's words from a run's edition model."""
    out = []
    for w in word_parts(labels):
        text = "".join(sep + ("{%s}" if det else "%s") % written_value(v, signs[k]) for sep, v, det, k in w)
        out.append({"w": text, "k": [k for *_, k in w], "parts": [list(x) for x in w]})
    return out


def gold_words(text: str, pid: str) -> dict[str, tuple[Counter[str], Counter[str]]]:
    """surface -> (all gold words, words with every sign visible), as reading_eval scores them, of a gold text parsed
    under the current gold parse. A script scoring a run passes the run's own parse to gold_words_of instead
    (runs.RunGold, IDEAS I-314)."""
    return gold_words_of(A.parse(text, pid))


def gold_words_of(t: A.Text) -> dict[str, tuple[Counter[str], Counter[str]]]:
    """gold_words of a parsed gold text T: each line's words as its parse reads them (line_words, so under the gold
    parse version T was parsed with; GOLD_WORDS v2). A visible word has every sign visible and no gap written in it
    (gapped_words), as corpus.word_forms."""
    out = {}
    for L in t.lines:
        allw, visw = out.setdefault(L.surface, (Counter(), Counter()))
        gap = gapped_words(L)
        for w in line_words(L):
            word = words([(s.reading, s.det, i == len(w) - 1) for i, s in enumerate(w)])[0]
            allw[word] += 1
            if w[0].word not in gap and all(s.visible and s.reading != "x" for s in w):
                visw[word] += 1
    return out


def visible_part(w: list[A.Sign]) -> str | None:
    """The visible part of a gold word's signs W (line_words; IDEAS I-552): the word written (words()) from its visible
    signs alone, in order, as one word: [a]-na -> na, a-[na]-ke4 -> a-ke4, {d}[en-lil2] -> {d}, x-ra -> ra (x is
    unread), a-...-ta -> a-ta, <a>-na -> na. A sign is visible when atf.Sign.visible holds (ok or damaged: `#` and half
    brackets, which the parse reads as plain signs, count as seen) and it is not x. None when no sign is visible (a
    wholly restored word has no visible part, so it is never a target: an empty part never matches)."""
    vis = [s for s in w if s.visible and s.reading != "x"]
    return words([(s.reading, s.det, i == len(vis) - 1) for i, s in enumerate(vis)])[0] if vis else None


def gold_word_forms_of(t: A.Text) -> dict[str, list[tuple[str, str | None]]]:
    """surface -> [(the word, its visible part or None)] for each gold word of a parsed gold text T, in the words of
    gold_words_of (the word is the one gold_words_of counts; the visible part is visible_part's, equal to the word
    when every sign is visible): the gold of the fragment-aware word score (pooled.fragment_word_prf)."""
    out: dict[str, list[tuple[str, str | None]]] = {}
    for L in t.lines:
        forms = out.setdefault(L.surface, [])
        for w in line_words(L):
            forms.append((words([(s.reading, s.det, i == len(w) - 1) for i, s in enumerate(w)])[0], visible_part(w)))
    return out


def render(signs: list[str], model: ReadingModel | TaggerNet) -> str:
    return " ".join(words(model.predict(signs)))


SEG_MAX_LEN, SEG_EPS = 12, 1e-6       # segment: the longest word it writes (signs), the floor of a probability


def segment(labels: list[Label], p_end: list[float], lex: dict[str, int], lam: float, oov: float) -> list[bool]:
    """The word ends of one line under the segmentation decode (IDEAS I-548 (c); its lexicon was built by
    6fbb59613d:src/cuneiform/wordseg.py): the cuts of the whole line chosen together (Viterbi over its segmentations,
    words of at most SEG_MAX_LEN signs), each word scored sum over its inner signs of log(1 - p_k) + log(p_last) + lam
    * (log(count + 1) of the word (words of its LABELS) in LEX, or -oov when it is not there). lam 0 writes the tagger's own words (p > 1/2 at each sign);
    the last sign always ends a word."""
    import math
    n = len(labels)
    le = [math.log(max(p, SEG_EPS)) for p in p_end]
    ln = [math.log(max(1 - p, SEG_EPS)) for p in p_end]
    best = [0.0] + [-math.inf] * n
    back = [0] * (n + 1)
    for j in range(1, n + 1):
        inner = 0.0                                     # sum of log(1 - p) over signs i .. j-2
        for i in range(j - 1, max(-1, j - 1 - SEG_MAX_LEN), -1):
            if i < j - 1:
                inner += ln[i]
            if best[i] == -math.inf:
                continue
            s = best[i] + inner + le[j - 1]
            if lam:
                c = lex.get(words([(v, d, k == j - 1) for k, (v, d) in enumerate(labels[i:j], start=i)])[0], 0)
                s += lam * (math.log(c + 1) if c else -oov)
            if s > best[j]:
                best[j], back[j] = s, i
    ends = [False] * n
    j = n
    while j > 0:
        ends[j - 1] = True
        j = back[j]
    return ends


class TaggerNet:
    """BiLSTM sign tagger (FINDINGS §63): sign-name embeddings -> 2-layer BiLSTM -> (value, determinative) label
    and word-end heads. Same predict() interface as ReadingModel; labels unseen in training fall back to it."""

    def __init__(self, signs: list[str], labels: list[Label], backoff: ReadingModel, dim: int = 128,
                 hidden: int = 256) -> None:
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self, ns: int, nl: int) -> None:
                super().__init__()
                self.emb = nn.Embedding(ns, dim, padding_idx=0)
                self.rnn = nn.LSTM(dim, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
                self.lab = nn.Linear(2 * hidden, nl)
                self.end = nn.Linear(2 * hidden, 2)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                h, _ = self.rnn(self.emb(x))
                return self.lab(h), self.end(h)

        self.signs, self.labels, self.backoff = ["<pad>", "<unk>"] + signs, labels, backoff
        self.sidx = {s: i for i, s in enumerate(self.signs)}
        self.lidx = {lab: i for i, lab in enumerate(labels)}
        self.net = Net(len(self.signs), len(labels))
        # the word-segmentation decode (IDEAS I-548): {"lam", "oov", "lexicon": {word: count}}
        # when the model file carries one (fee9c038fc:scripts/recog/add_word_segmentation.py), and then predict's word ends are
        # segment's; None: each word end is the word-end head's own
        self.segmentation: dict[str, Any] | None = None

    def encode(self, signs: list[str]) -> list[int]:
        return [self.sidx.get(s, 1) for s in signs]

    def scores(self, signs: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """The network's (label logits (n, labels), word-end logits (n, 2)) of one line's signs, float32 numpy."""
        import torch
        self.net.eval()
        with torch.no_grad():
            lab, end = self.net(torch.tensor([self.encode(signs)]))
        return lab[0].numpy(), end[0].numpy()

    def predict(self, signs: list[str]) -> list[tuple[str, bool, bool]]:
        if not signs:
            return []
        if self.segmentation is not None:
            return self.predict_segmented(signs, self.segmentation)
        lab, end = self.scores(signs)
        fb = self.backoff.predict(signs)
        out = []
        for k, s in enumerate(signs):
            val, det = self.labels[int(lab[k].argmax())] if s in self.sidx else fb[k][:2]
            out.append((val, det, bool(end[k].argmax())))
        return out

    def export_onnx(self, path: StrPath, source: StrPath) -> dict[str, Any]:
        """The network as an ONNX file at PATH (cuneiform.engines.export, the torchscript route: the BiLSTM as ONNX's
        LSTM op; the line length dynamic, checked at 1 and 9 signs), with the signs,
        labels and backoff tables in its metadata (TAGGER_KEY), so OnnxTagger needs only the file. SOURCE: the .pt
        this tagger was loaded from."""
        if self.segmentation is not None:      # IDEAS I-548: the export does not carry the decode; refuse, no silent change
            raise ValueError(f"{source}: this tagger carries a segmentation decode, which the ONNX export does not carry")
        import torch

        from cuneiform import engines as EN
        meta = {"signs": self.signs, "labels": [list(lab) for lab in self.labels],
                "backoff": {"label": _tables_json(self.backoff.label), "end": _tables_json(self.backoff.end)}}
        k = len(self.signs)                       # ids of this vocabulary: an example line of 6, checks of 1 and 9
        check = [(torch.tensor([[i % k for i in range(1, 1 + m)]]),) for m in (1, 9)]
        x = torch.tensor([[i % k for i in range(2, 8)]])
        g = EN.Graph(self.net.eval(), (x,), {"x": {1: "n"}}, ["signs"], ["labels", "ends"], TAGGER_NETWORK,
                     "torchscript", check=check, props={TAGGER_KEY: json.dumps(meta, ensure_ascii=False)})
        return EN.export(g, path, source)

    def predict_ends(self, signs: list[str]) -> tuple[list[Label], list[float]]:
        """(the (value, determinative) label of each sign, as predict gives it; the probability that a word ends
        after each sign: the word-end logits' softmax, whose larger side is predict's word end; IDEAS I-548)."""
        import numpy as np
        if not signs:
            return [], []
        lab, end = self.scores(signs)
        fb = self.backoff.predict(signs)
        x = np.exp(end - end.max(axis=1, keepdims=True))
        p = x[:, 1] / x.sum(axis=1)
        return [self.labels[int(lab[k].argmax())] if s in self.sidx else fb[k][:2]
                for k, s in enumerate(signs)], [float(v) for v in p]

    def predict_segmented(self, signs: list[str], seg: dict[str, Any]) -> list[tuple[str, bool, bool]]:
        """predict under the segmentation decode SEG ({"lam", "oov", "lexicon"}; segment): the tagger's labels, the
        word ends segment chooses. predict uses the model's own (self.segmentation); a study's grid passes its own."""
        labels, p_end = self.predict_ends(signs)
        ends = segment(labels, p_end, seg["lexicon"], seg["lam"], seg["oov"])
        return [(v, d, e) for (v, d), e in zip(labels, ends)]

    def save(self, path: StrPath) -> None:
        import torch
        d = {"signs": self.signs[2:], "labels": self.labels, "state": self.net.state_dict(),
             "backoff": (self.backoff.label, self.backoff.end)}
        if self.segmentation is not None:
            d["segmentation"] = self.segmentation
        torch.save(d, path)

    @classmethod
    def load(cls, path: StrPath) -> TaggerNet:
        import torch
        d = torch.load(path, weights_only=False)
        t = cls(d["signs"], d["labels"], ReadingModel(*d["backoff"]))
        t.net.load_state_dict(d["state"])
        t.segmentation = d.get("segmentation")      # absent: a model without the decode (every one before I-548)
        return t


TAGGER_NETWORK = "word-tagger"          # the ONNX file's network (cuneiform.engines.NETWORK_KEY), IDEAS I-546
TAGGER_KEY = "cuneiform.tagger"          # its metadata entry: signs, labels and backoff tables, as JSON


def _tables_json(tabs: list[dict[tuple[str, ...], tuple[Any, int]]]) -> list[list[Any]]:
    """Backoff tables (per level: window tuple -> (label or word end, count)) as JSON lists, in their order."""
    return [[[list(w), [list(v) if isinstance(v, tuple) else v, c]] for w, (v, c) in t.items()] for t in tabs]


def _tables_of(js: list[list[Any]]) -> list[dict[tuple[str, ...], tuple[Any, int]]]:
    return [{tuple(w): (tuple(v) if isinstance(v, list) else v, c) for w, (v, c) in t} for t in js]


class OnnxTagger(TaggerNet):
    """The ONNX engine of a TaggerNet (IDEAS I-546): the same predict() (the backoff for signs outside the tagger's
    vocabulary), the network run by onnxruntime from the ONNX file alone, which also holds the signs, labels and
    backoff (TaggerNet.export_onnx). No PyTorch."""

    def __init__(self, path: StrPath, threads: int = 1) -> None:   # not TaggerNet's: it builds the torch network
        from cuneiform import engines as EN
        self.sess = EN.session(path, EN.CPU(threads))
        self.segmentation = None   # never a decode: export_onnx refuses a tagger carrying one (IDEAS I-548)
        meta = EN.check_source(self.sess, path, TAGGER_NETWORK, None)
        d = json.loads(meta[TAGGER_KEY])
        self.signs, self.labels = d["signs"], [tuple(lab) for lab in d["labels"]]
        self.backoff = ReadingModel(_tables_of(d["backoff"]["label"]), _tables_of(d["backoff"]["end"]))
        self.sidx = {s: i for i, s in enumerate(self.signs)}
        self.lidx = {lab: i for i, lab in enumerate(self.labels)}
        self.info = EN.record(path, self.sess)

    def scores(self, signs: list[str]) -> tuple[np.ndarray, np.ndarray]:
        import numpy as np
        lab, end = self.sess.run(["labels", "ends"], {"signs": np.asarray([self.encode(signs)], np.int64)})
        return lab[0], end[0]

    @override
    def save(self, path: StrPath) -> None:
        raise TypeError(f"an ONNX tagger is written by TaggerNet.export_onnx from its .pt, not saved to {path}")


# The position of the sign being labelled in each backoff level's window (_windows: s-2..s+2, s-1..s+1, (s, s+1),
# (s-1, s), (s)).
CENTRE = (2, 1, 0, 1, 0)
SLIM_HOW = ("kept only the backoff entries predict() can return: a window seen once outside the one-sign level is "
            "never picked (_pick needs a count of 2), so it is dropped; in a BiLSTM tagger (.pt) the backoff gives "
            "only the labels of signs outside the tagger's vocabulary, so the label entries whose centre sign the "
            "tagger knows and all the word-end tables (the tagger's own head gives the ends) are dropped too; the "
            "tagger's weights, signs and labels are unchanged")


def _used(tabs: list[dict[tuple[str, ...], tuple[Any, int]]], known: Container[str] | None = None
          ) -> list[dict[tuple[str, ...], tuple[Any, int]]]:
    """The entries of backoff tables TABS that ReadingModel._pick can return; KNOWN: a tagger's vocabulary, whose
    signs the backoff is never asked to label (TaggerNet.predict)."""
    return [{w: v for w, v in t.items() if (v[1] >= 2 or i == 4) and (known is None or w[CENTRE[i]] not in known)}
            for i, t in enumerate(tabs)]


def slim_word_model(src: StrPath, dst: StrPath) -> dict[str, Any]:
    """Write a copy of the word model SRC to DST (same suffix) holding only what its predict() uses, for a release
    (IDEAS I-383): every prediction is the same (tests/portable/test_portable.py checks words.json on the val reads of record).
    Returns the derivation record (the source's name and SHA-1, how) that the copy's meta.json carries."""
    import hashlib
    from pathlib import Path
    src, dst = Path(src), Path(dst)
    if src.suffix != dst.suffix:
        raise ValueError(f"{dst}: a slim copy keeps its model's suffix ({src.suffix})")
    if src.suffix == ".pkl":
        with open(src, "rb") as f:
            label, end = pickle.load(f)
        with open(dst, "wb") as f:
            pickle.dump((_used(label), _used(end)), f)
    elif src.suffix == ".pt":
        import torch
        d = torch.load(src, weights_only=False)
        known = {"<pad>", "<unk>", *d["signs"]}                  # TaggerNet.sidx
        label, _end = d["backoff"]
        d["backoff"] = (_used(label, known), [{} for _ in CENTRE])
        torch.save(d, dst)
    else:
        raise ValueError(f"{src}: not a word model (.pt tagger or .pkl backoff)")
    return {"from": src.name, "from_sha1": hashlib.sha1(src.read_bytes()).hexdigest(),
            "by": "cuneiform.reading.slim_word_model", "how": SLIM_HOW}


def load_word_model(path: StrPath) -> TaggerNet | ReadingModel:
    """A word model by its file: a BiLSTM tagger (.pt, TaggerNet; .onnx, its ONNX engine OnnxTagger) or a backoff
    model (.pkl, ReadingModel)."""
    from pathlib import Path
    p = Path(path)
    if p.suffix == ".pt":
        return TaggerNet.load(p)
    if p.suffix == ".onnx":                           # a tagger's ONNX engine (IDEAS I-546)
        return OnnxTagger(p)
    if p.suffix == ".pkl":
        return ReadingModel.load(p)
    raise ValueError(f"{p}: not a word model (.pt tagger or .pkl backoff)")


def word_model_meta(path: StrPath) -> dict[str, Any]:
    """The meta.json beside a word model (python -m cuneiform.word_model_train): its pairs, their sidecar and SHA-1s.
    A missing one, or one written for other model bytes, stops the caller: the model's training texts are unknown."""
    import hashlib
    from pathlib import Path

    from . import ondisk_files as ODF
    p = Path(path)
    f = p.with_name(p.stem + ".meta.json")
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: the word model's training texts are unknown (train it with "
                                "python -m cuneiform.word_model_train, or pass it as --legacy)")
    d = ODF.WordModelMeta.read(f).as_dict()
    if p.suffix == ".onnx":     # an ONNX engine (I-546) shares its .pt's meta.json: held to the SHA-1 it was exported from
        from . import engines as EN
        got = EN.metadata(EN.session(p, EN.CPU())).get(EN.SOURCE_SHA1_KEY)
        if got != d["model_sha1"]:
            raise ValueError(f"{f} belongs to model SHA-1 {d['model_sha1'][:10]}; {p.name} was exported from "
                             f"{str(got)[:10]}")
        return d
    if hashlib.sha1(p.read_bytes()).hexdigest() != d["model_sha1"]:
        raise ValueError(f"{f} belongs to model SHA-1 {d['model_sha1'][:10]}, not {p.name}'s bytes")
    return d
