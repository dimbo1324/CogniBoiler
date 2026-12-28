# -----------
# entry point
# -----------
"""Start `security-scan`; the work is in cli.py."""

import sys

from scripts.security_scan.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
