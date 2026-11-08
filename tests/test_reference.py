"""
Regression against the reference data of tests/reference (generated with
tests/reference/generate.py): the results must not change beyond rounding
unless a change of results is intended.
"""

import importlib.util
import os

import numpy as np
import pytest

REFERENCE = os.path.join(os.path.dirname(__file__), "reference")
_spec = importlib.util.spec_from_file_location(
    "reference_generate", os.path.join(REFERENCE, "generate.py")
)
generate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generate)

# Relative to each quantity's largest magnitude: rounding level. The
# results are sensitive to rounding-level changes (g at an energy next to a
# van Hove point, the dense-sample fallback next to critical points), so a
# change that only reorders arithmetic can need a re-baseline too, after
# checking it (see generate.py).
RTOL = 1e-9


@pytest.mark.parametrize("case", sorted(generate.CASES))
def test_reference(case):
    path = os.path.join(REFERENCE, f"{case}.npz")
    if not os.path.exists(path):
        pytest.skip(f"no reference data for {case}")
    ref = np.load(path)
    try:
        got = generate.CASES[case]()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    assert np.array_equal(got["W_query"], ref["W_query"])
    for key in ("N", "dos", "Re_G"):
        want = ref[key]
        scale = np.abs(want).max()
        err = np.abs(np.asarray(got[key]) - want).max() / scale
        assert err < RTOL, f"{case} {key}: relative deviation {err:.2e}"
