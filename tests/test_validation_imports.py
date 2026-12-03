"""The scripts in validation/ import: a cheap check that they follow the
package's interface, without running their comparisons. Each is imported
in its own interpreter (they set up sys.path and matplotlib's backend);
their dependencies are in the dev group, so a missing module fails."""

import glob
import os
import subprocess
import sys

import pytest

VALIDATION = os.path.join(os.path.dirname(__file__), "..", "validation")
MODULES = sorted(
    os.path.splitext(os.path.basename(p))[0]
    for p in glob.glob(os.path.join(VALIDATION, "*.py"))
)


@pytest.mark.parametrize("module", MODULES)
def test_validation_module_imports(module):
    r = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        cwd=VALIDATION,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        pytest.fail(r.stderr.strip().splitlines()[-1] if r.stderr else module)
