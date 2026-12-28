# -----------
# entry point
# -----------
"""Start `train-diagnosis`; the work is in cli.py."""

import sys

from scripts.train_diagnosis.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
