"""g and Re G with and without resolve_conflicts, on 12^3 grids, against
phonopy's tetrahedron method on 64^3 (Re G by the Hilbert transform of its
g), as in validation/phonopy_silicon_demo.py; and the runtimes.

usage: compare.py silicon|bas|tinisn ..."""

import os
import sys
import time

import numpy as np
from harness import LOADERS, ROOT

sys.path.insert(0, os.path.join(ROOT, "validation"))
from phonopy_silicon_demo import tetrahedron_dos  # noqa: E402

from tres_serols import (  # noqa: E402
    BlockOptions,
    hilbert_transform_re,
    phonon_greens,
    phonopy_grid,
)


def rel(a, b, x):
    """Relative L2 deviation of a from b over x."""
    return np.sqrt(np.trapezoid((a - b) ** 2, x) / np.trapezoid(b**2, x))


def main(name, n_W=400):
    ph = LOADERS[name]()
    grid = phonopy_grid(ph, 12)
    W_max = 1.05 * grid.values.max()
    W = np.linspace(0.0, W_max, n_W + 1)[1:]
    t0 = time.perf_counter()
    W_fine = np.linspace(0.0, W_max, 6000)
    g_fine = tetrahedron_dos(ph, 64, W_fine)
    g_ref = np.interp(W, W_fine, g_fine)
    re_ref = np.interp(W, W_fine, hilbert_transform_re(W_fine, g_fine))
    print(
        f"\n=== {name}: reference (tetrahedron 64^3) "
        f"{time.perf_counter() - t0:.0f} s"
    )
    results = {}
    for flag in (False, True):
        t0 = time.perf_counter()
        r = phonon_greens(
            grid,
            W,
            max_depth=3,
            gamma_acoustic_radius=2,
            blocks=BlockOptions(resolve_conflicts=flag),
        )
        dt = time.perf_counter() - t0
        g, re = -r.im_g.total / np.pi, r.re_g.total
        results[flag] = (g, re)
        label = "resolve_conflicts" if flag else "per band"
        print(
            f"  {label:>17}: g {100 * rel(g, g_ref, W):.3f} %, Re G "
            f"{100 * rel(re, re_ref, W):.3f} % off the reference; "
            f"{dt:.1f} s"
        )
    (g0, re0), (g1, re1) = results[False], results[True]
    print(
        f"  the two differ by g {100 * rel(g1, g0, W):.3f} %, Re G "
        f"{100 * rel(re1, re0, W):.3f} %"
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
