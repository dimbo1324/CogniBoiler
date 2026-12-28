# -----------
# entry point
# -----------
"""Start `language`; the work is in cli.py."""

import sys

from scripts.check_language.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
