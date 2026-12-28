# -----------
# entry point
# -----------
"""Start `quality-gate`; the work is in cli.py."""

import sys

from scripts.quality_gate.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
