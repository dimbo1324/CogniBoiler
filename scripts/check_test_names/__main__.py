# -----------
# entry point
# -----------
"""Start `test-names`; the work is in cli.py."""

import sys

from scripts.check_test_names.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
