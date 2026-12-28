# -----------
# entry point
# -----------
"""Start `dev-secrets`; the work is in cli.py."""

import sys

from scripts.dev_secrets.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
