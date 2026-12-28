"""
Root conftest.py — runs before any test collection.

Adds shared/generated (protobuf stubs) to sys.path so that `import cogniboiler_pb2` works in
all test modules, and keeps the linear algebra of NumPy on one thread.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent
GENERATED = REPO_ROOT / "shared" / "generated"

if str(GENERATED) not in sys.path:
    sys.path.insert(0, str(GENERATED))

# The suites run side by side already. On matrices as small as ours OpenBLAS spends its time
# waking threads: solving 459 equations takes 60 times longer on 22 threads than on one.
# It reads the variable when NumPy is first imported, so this has to come first.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
