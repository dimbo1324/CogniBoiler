# -----------
# entry point
# -----------
"""Start `generate-openapi`; the work is in cli.py."""

import sys

from scripts.generate_openapi.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
