# -----------
# entry point
# -----------
"""Start opcua-server: `python -m opcua_server`; its options are in cli.py."""

import sys

from opcua_server.cli import run

if __name__ == "__main__":
    sys.exit(run())
