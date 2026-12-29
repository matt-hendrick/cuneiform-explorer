"""I-717. A fresh W-style reader on the guarded joint inventory. No pilot weights."""

import torch

from cuneiform.reader import convnext_trunk as cx
from cuneiform.reader import face_ctc as face
from cuneiform.reader import intermediate_ctc as ic
from cuneiform.reader import paired_checkpoint as pc
from cuneiform.reader import shared_vocab

# Pilot digest binds every filtered row and the ordered 1,357-class vocabulary.
TRAIN = "9c3a2e064d88e367d5319214bbb49ca04ee53423429de2f1ea23bf41ed3bc84a"
ARCH = {"encoder": "cnxt", "encoder_size": "s"}
PEAKS = (cx.ENCODER_LR, 5e-4, 5e-4)


def setup(rows, vocab, *, seed, steps, device):
    """Initialize once on CPU before transfer, with the same input prior as train_face.

    Pass the complete, unsampled training rows and total schedule steps including
    the 50-step cushion. The pilot supplies class order only. The returned digest
    pins the starting network independently of any saved checkpoint container.
    """
    if pc.input_digest(rows, vocab) != TRAIN:
        raise ValueError("I-717 training inventory or vocabulary drift")
    torch.manual_seed(seed)
    net = face.FaceCTC(len(vocab), encoder=ARCH["encoder"], encoder_size=ARCH["encoder_size"])
    trunk = net.cnn
    if not isinstance(trunk, cx.CnxTrunk):
        raise ValueError("expected ConvNeXt trunk")
    cx.load_pretrained(trunk, cx.default_weights("s"))
    blank, _ = ic.initialize(net, rows, "prior", "prior")
    initial = shared_vocab.state_digest(net.state_dict())
    net = face.channels_last(net.to(device)).train()
    blocks = (
        trunk.pretrained_params(),
        trunk.new_params(),
        [p for name, p in net.named_parameters() if not name.startswith("cnn.")],
    )
    groups = [{"params": ps, "lr": rate} for ps, rate in zip(blocks, PEAKS, strict=True)]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    cycle = torch.optim.lr_scheduler.OneCycleLR(opt, list(PEAKS), total_steps=steps, pct_start=0.1)
    record = dict(state_sha256=initial, blank=blank, seed=seed, steps=steps, peaks=list(PEAKS),
                  encoder_sha256=cx.SIZES["s"].weights["sha256"], arch=dict(ARCH))
    return (net, opt, cycle), record
