# -----------
# entry point
# -----------
"""Start historian: `python -m historian`; its options are in cli.py."""

import sys

from historian.cli import run

if __name__ == "__main__":
    sys.exit(run())
