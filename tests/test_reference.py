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

# Relative to each quantity's largest magnitude. By default rounding level,
# which holds only on the machine that generated the data: the results are
# sensitive to rounding (silicon's g and Re G move by up to 2.3e-4 when
# the grid data change by a few ulps; another BLAS kernel or thread count
# moves nothing beyond rounding), so a change that only reorders
# arithmetic can need a re-baseline too, after checking it (see
# generate.py). Other machines (the CI) set TRES_SEROLS_REFERENCE_RTOL to
# the cross-machine level, 1e-2 (ten times that, rounded up).
RTOL = float(os.environ.get("TRES_SEROLS_REFERENCE_RTOL", "1e-9"))


@pytest.mark.parametrize("case", sorted(generate.CASES))
def test_reference(case):
    path = os.path.join(REFERENCE, f"{case}.npz")
    if not os.path.exists(path):
        pytest.skip(f"no reference data for {case}")
    ref = np.load(path)
    try:
        got = generate.CASES[case](ref["W_query"])
    except FileNotFoundError as e:
        pytest.skip(str(e))
    report = []
    for key in ("N", "dos", "Re_G"):
        want = ref[key]
        err = np.abs(np.asarray(got[key]) - want)
        i = np.unravel_index(np.argmax(err), err.shape)  # energy last
        report.append(
            (key, err[i] / np.abs(want).max(), float(ref["W_query"][i[-1]]))
        )
    # printed on every run (the CI shows it with -rP): the margins
    text = f"{case}: " + "; ".join(
        f"{key} {r:.2e} at W = {W:.4g}" for key, r, W in report
    )
    print(text)
    assert all(r < RTOL for _, r, _ in report), text
