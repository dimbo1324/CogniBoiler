# -----------
# entry point
# -----------
"""Start `sync-agents`; the work is in cli.py."""

import sys

from scripts.sync_agents.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
