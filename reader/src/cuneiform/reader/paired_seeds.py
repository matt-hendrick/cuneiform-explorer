"""Frozen draw identities for the I-472 screening pair and its two conditional repeats."""

COUNTS = {79: (40085, 40115), 80: (40150, 40175), 81: (40096, 40006)}
HASHES = {
    79: (
        "b44dcb109702f417462065fe352a022430faaa969bfae4dc3417b731cedd6ca3",
        "e2ab8d6646a03a6baf6d681403623d534d550761f6f4a2489690f9857e6e67c1",
    ),
    80: (
        "0867dda4dc2fe44072e8b37c692ba8e2ecb044b72ff9d31957384d978d6292d7",
        "c91dadfcde2bc2aedcef2ee022c2655b8d70341cd6b2c9cb4013b787041036b8",
    ),
    81: (
        "9ccfda4f997fd2fc629d7d9e9dbf25a2fe5dac5c026151b217c6ff181eb9ab83",
        "f56f2f26e04307364e5757d1cbbaf30717b023ff208de0629b2b60ce5dcb52b5",
    ),
}


def check_epoch(seed: int, epoch: int, count: int, digest: str) -> None:
    if seed not in COUNTS or epoch not in (1, 2):
        raise ValueError("unknown paired schedule")
    if count != COUNTS[seed][epoch - 1] or digest != HASHES[seed][epoch - 1]:
        raise ValueError(f"pilot draw drift for seed {seed} epoch {epoch}")


# P304918 was moved to LB from the sealed NB set (F-0202). No pilot reader has
# a sealed-read attestation. Keep the exclusion identical across seeds and arms.
LB_HELD_OUT = "P304918"
LB_SAMPLE = "lb-val-pilot149"


def lb_sample(ids: list[str]) -> list[str]:
    if len(ids) != 150 or len(set(ids)) != 150 or LB_HELD_OUT not in ids:
        raise ValueError("changed LB validation roster")
    return [pid for pid in ids if pid != LB_HELD_OUT]
