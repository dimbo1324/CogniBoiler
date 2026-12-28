# -----------
# entry point
# -----------
"""Start `ci`; the work is in cli.py."""

import sys

from scripts.local_ci.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
