"""Makes tests/fixtures.py importable as `from fixtures import ...` from
any test module in this directory, without each test file needing its
own sys.path manipulation."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
