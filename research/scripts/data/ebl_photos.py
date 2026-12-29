"""Download eBL photos of in-period transliterated fragments, for weakly supervised training faces (FINDINGS §64).
Run from the repository root. The command of cuneiform.ebl_photo_fetch (IDEAS I-527), whose docstring says what it
selects, downloads and writes.

usage: ebl_photos.py [--periods "Old Babylonian,Middle Babylonian,Middle Assyrian"] [--pause 2] [--max N]
                     [--out data/ext/ebl_photos] [--first SPLIT.json]"""
import sys

sys.path.insert(0, "src")
from cuneiform.ebl_photo_fetch import API, MAX_SIDE, UA, get_photo, main  # noqa: E402,F401  (period_sets_freeze, sealed_freeze, new_pairs_fetch and i541_v7_candidates read these here)

if __name__ == "__main__":
    main()
