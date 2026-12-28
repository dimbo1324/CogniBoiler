# -----------
# entry point
# -----------
"""Start plc-controller: `python -m plc_controller`; its options are in cli.py."""

import sys

from plc_controller.cli import run

if __name__ == "__main__":
    sys.exit(run())
