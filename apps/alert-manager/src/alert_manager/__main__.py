# -----------
# entry point
# -----------
"""Start alert-manager: `python -m alert_manager`; its options are in cli.py."""

import sys

from alert_manager.cli import run

if __name__ == "__main__":
    sys.exit(run())
