# -----------
# entry point
# -----------
"""Make the diagnosis model: `python -m ml.diagnosis`; the options are in cli.py."""

import sys

from ml.diagnosis.cli import run

if __name__ == "__main__":
    sys.exit(run())
