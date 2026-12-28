# -----------
# entry point
# -----------
"""Start insight: `python -m insight`; its options are in cli.py."""

import sys

from insight.cli import run

if __name__ == "__main__":
    sys.exit(run())
