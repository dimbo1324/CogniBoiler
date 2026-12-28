# -----------
# entry point
# -----------
"""Start `generate-proto`; the work is in cli.py."""

import sys

from scripts.generate_proto.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
