# -----------
# entry point
# -----------
"""Start `install-hooks`; the work is in cli.py."""

import sys

from scripts.install_hooks.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
