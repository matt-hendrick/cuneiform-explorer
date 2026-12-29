"""Build the sign n-gram LM used by CTC beam decoding (recog_infer.py LM_PATH). The command of cuneiform.sign_lm_fit
(IDEAS I-527), whose docstring says which texts it reads, what it leaves out and what it records.

usage: CDLI_SNAPSHOT=2022|2026 build_signlm.py OUT.pkl --period "Ur III" --genre Administrative|all --near-copies v1|v2|v3"""
import sys

sys.path.insert(0, "src")
from cuneiform.sign_lm_fit import main  # noqa: E402

if __name__ == "__main__":
    main()
