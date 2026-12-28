# -----------
# entry point
# -----------
"""Start `clean-caches`; the work is in cli.py."""

import sys

from scripts.clean_caches.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
