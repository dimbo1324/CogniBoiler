# -----------
# entry point
# -----------
"""The container healthcheck: `python -m cogniboiler_runtime.liveness <path>`."""

import sys

from cogniboiler_runtime.liveness import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
