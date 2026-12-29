"""Face-level CTC recogniser: shapes, flattened lengths, padding behaviour, line splitting."""
from collections.abc import Sequence
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from cuneiform.reader import face_ctc as F  # noqa: E402
from cuneiform.reader import face_arrays as FA  # noqa: E402


def test_forward_lengths_match_valid_cells() -> None:
    net = F.FaceCTC(10, w=16, hid=8, vhid=8).eval()
    imgs = [np.full((128, 200), 120, np.uint8), np.full((64, 96), 120, np.uint8)]
    x, sizes = F.batch(imgs)
    assert x.shape == (2, 1, 128, 200)
    assert sizes == [(128, 200), (64, 96)]
    with torch.no_grad():
        y, lens = net(x, sizes)
    assert lens == [(128 // 16) * (200 // 4), (64 // 16) * (96 // 4)]
    assert y.shape == (2, max(lens), 10)
    # padding frames beyond an item's length are forced to blank
    assert int(y[1, lens[1]:].argmax(-1).unique().item()) == 0


def test_batch_crops_to_stride_multiples() -> None:
    _x, sizes = F.batch([np.zeros((70, 103), np.uint8)])
    assert sizes == [(64, 100)]


def test_decode_lines_splits_on_nl_and_collapses() -> None:
    itos = ["<blank>", "<unk>", "A", "B", FA.NL]
    seq = [2, 2, 0, 3, 0, 4, 4, 0, 2, 0, 0]          # A A _ B _ NL NL _ A _ _
    logits = torch.full((len(seq), len(itos)), -10.0)
    for t, k in enumerate(seq):
        logits[t, k] = 10.0
    lines = F.decode_lines(logits, len(seq), itos)
    assert [[s for s, _ in l] for l in lines] == [["A", "B"], ["A"]]
    assert all(0.99 < c <= 1.0 for l in lines for _, c in l)


def test_backbone_matches_line_crnn_keys() -> None:
    from cuneiform.reader import line_crnn as R
    crnn_keys = {k[4:] for k in R.CRNN(10).state_dict() if k.startswith("cnn.")}
    assert crnn_keys == set(F.FaceCTC(10).cnn.state_dict())


def test_beam_lines_matches_greedy_without_lm_and_splits_on_nl() -> None:
    import numpy as np
    from cuneiform.reader import decode as D
    itos = ["<blank>", "<unk>", "A", "B", FA.NL]
    seq = [2, 2, 0, 3, 0, 0, 4, 0, 2, 0]                # A A _ B _ _ NL _ A _
    lp = np.full((len(seq), len(itos)), -12.0)
    for t, k in enumerate(seq):
        lp[t, k] = -0.0001
    out = D.beam_lines(lp, itos, None, alpha=0.0, beta=0.0)
    assert [[s for s, _ in l] for l in out] == [["A", "B"], ["A"]]
    greedy = F.decode_lines(torch.from_numpy(lp).float(), len(seq), itos)
    assert [[s for s, _ in l] for l in out] == [[s for s, _ in l] for l in greedy]


def test_beam_lines_lm_context_resets_per_line() -> None:
    import numpy as np
    from cuneiform.reader import decode as D

    class LM:                                           # records the histories it is asked about
        def __init__(self) -> None:
            self.seen = []

        def lp(self, h: Sequence[str], w: str) -> float:
            self.seen.append((h, w)); return -1.0
    itos = ["<blank>", "<unk>", "A", "B", FA.NL]
    seq = [2, 0, 4, 0, 3, 0]                             # A NL B
    lp = np.full((len(seq), len(itos)), -12.0)
    for t, k in enumerate(seq):
        lp[t, k] = -0.0001
    lm = LM()
    out = D.beam_lines(lp, itos, lm, alpha=0.3, beta=1.0)
    assert [[s for s, _ in l] for l in out] == [["A"], ["B"]]
    assert (("<s>",), "B") in lm.seen                   # B is scored as the first sign of a new line
    assert (("<s>", "A"), "</s>") in lm.seen            # NL scores end-of-line after A


def test_beam_lines_positions_match_greedy() -> None:
    import numpy as np
    from cuneiform.reader import decode as D
    itos = ["<blank>", "<unk>", "A", "B", FA.NL]
    seq = [0, 2, 0, 0, 3, 4, 0, 2, 0]
    lp = np.full((len(seq), len(itos)), -12.0)
    for t, k in enumerate(seq):
        lp[t, k] = -0.0001
    b = D.beam_lines(lp, itos, None, alpha=0.0, beta=0.0, with_t=True)
    g = F.decode_lines(torch.from_numpy(lp).float(), len(seq), itos, with_t=True)
    assert [[(s, t) for s, _, t in l] for l in b] == [[(s, t) for s, _, t in l] for l in g]


def test_beam_lines_blank_penalty_recovers_a_weak_sign() -> None:
    import numpy as np
    from cuneiform.reader import decode as D
    itos = ["<blank>", "<unk>", "A", "B", FA.NL]
    lp = np.full((3, len(itos)), -12.0)
    lp[0, 2] = -0.0001
    lp[1, 0], lp[1, 3] = np.log(0.6), np.log(0.4)       # B is the minority hypothesis at t=1
    lp[2, 0] = -0.0001
    signs = lambda out: [[s for s, _ in l] for l in out]   # noqa: E731
    assert signs(D.beam_lines(lp, itos, None, alpha=0.0, beta=0.0)) == [["A"]]
    assert signs(D.beam_lines(lp, itos, None, alpha=0.0, beta=0.0, blank_penalty=1.0)) == [["A", "B"]]


def test_batch_of_multichannel_samples_and_grey_batch_unchanged() -> None:
    im = np.random.default_rng(0).integers(0, 255, (70, 103, 3)).astype(np.uint8)
    x, sizes = F.batch([im, im[:40, :50]])
    assert x.shape == (2, 3, 64, 100) and sizes == [(64, 100), (32, 48)]
    xg, _ = F.batch([np.ascontiguousarray(im[:, :, 0])])
    assert torch.equal(xg[0, 0], x[0, 0])
    with pytest.raises(ValueError):
        F.batch([im, im[:, :, 0]])
