"""I-472 D6 validation only. Same arguments and input checks as scripts/recog/face_infer.py."""
import sys
from pathlib import Path

sys.path.insert(0, "src")
from cuneiform.face_read import main  # noqa: E402

if __name__ == "__main__":
    main(Path(__file__).parent, i472=True)
