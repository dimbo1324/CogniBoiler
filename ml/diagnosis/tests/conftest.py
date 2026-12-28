"""The tests of the training share the hand-made unit of the service's own tests."""

import sys
from pathlib import Path

SERVICE_TESTS = Path(__file__).parents[3] / "apps" / "insight" / "tests"

if str(SERVICE_TESTS) not in sys.path:
    sys.path.insert(0, str(SERVICE_TESTS))
