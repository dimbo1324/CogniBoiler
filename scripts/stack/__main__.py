# -----------
# entry point
# -----------
"""Start `stack`; the work is in cli.py."""

import sys

from scripts.stack.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
