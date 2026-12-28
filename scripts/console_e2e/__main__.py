# -----------
# entry point
# -----------
"""Start `console-e2e`; the work is in cli.py."""

import sys

from scripts.console_e2e.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
