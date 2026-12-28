# -----------
# entry point
# -----------
"""Give the application roles their passwords: `python -m api_gateway.db_roles`."""

import sys

from api_gateway.db_roles import main

if __name__ == "__main__":
    sys.exit(main())
