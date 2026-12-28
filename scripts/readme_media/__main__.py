# -----------
# entry point
# -----------
"""Start `readme-media`; the work is in cli.py."""

import sys

from scripts.readme_media.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
