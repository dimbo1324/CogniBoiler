# -----------
# entry point
# -----------
"""Start `backup`; the work is in cli.py."""

import sys

from scripts.backup.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
