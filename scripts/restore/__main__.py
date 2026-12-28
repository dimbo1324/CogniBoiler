# -----------
# entry point
# -----------
"""Start `restore`; the work is in cli.py."""

import sys

from scripts.restore.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
