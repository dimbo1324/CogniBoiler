# -----------
# entry point
# -----------
"""Start physics-engine: `python -m physics_engine`; its options are in cli.py."""

import sys

from physics_engine.cli import run

if __name__ == "__main__":
    sys.exit(run())
