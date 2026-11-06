"""The C++ oracle and the library against the closed forms (single-leaf
cubes): errors of N, g and Re G relative to their largest magnitude over
the energies, and the oracle's lines per energy."""

import sys

import numpy as np
from check_adaptive import N_EXACT
from check_closed_forms import CASES
from oracle_io import run

if __name__ == "__main__":
    tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
    work = sys.argv[2] if len(sys.argv) > 2 else "/tmp/oracle_check"
    names = list(CASES)
    patches = [
        (k, 6, CASES[n][0][0], CASES[n][1]) for k, n in enumerate(names)
    ]
    out = run(patches, work, tol=tol)
    for k, name in enumerate(names):
        (c, reg_x, g_x), W = CASES[name]
        sel = out["id"] == k
        assert np.allclose(out["W"][sel], W)
        exact = np.array([[N_EXACT[name](w), g_x(w), reg_x(w)] for w in W])
        s = np.abs(exact).max(axis=0)
        print(
            f"{name}: lines/W mean {out['lines'][sel].mean():.0f}, "
            f"max {out['lines'][sel].max():.0f}"
        )
        for label, cols in (
            ("oracle", ("N", "g", "reg")),
            ("library", ("N_lib", "g_lib", "reg_lib")),
        ):
            v = np.stack([out[cname][sel] for cname in cols], axis=1)
            e = np.abs(v - exact).max(axis=0) / s
            print(f"  {label:8s} N {e[0]:.1e}  g {e[1]:.1e}  Re G {e[2]:.1e}")
