# -----------
# entry point
# -----------
"""Start `format-code`; the work is in cli.py."""

import sys

from scripts.format_code.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
