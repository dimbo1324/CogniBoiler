# -----------
# entry point
# -----------
"""Start api-gateway: `python -m api_gateway`; its options are in cli.py."""

import sys

from api_gateway.cli import run

if __name__ == "__main__":
    sys.exit(run())
