"""g and Re G on 12^3 with and without resolve_conflicts, against
TresSerols itself on 24^3 (computed with both settings: their difference
shows how far the reference depends on the rule). Errors over the whole
range and separately below and above the gap between the acoustic bands
(0-2) and the rest.

usage: compare24.py bas|tinisn|silicon ..."""

import sys
import time

import numpy as np
from harness import LOADERS

from tres_serols import BlockOptions, phonon_greens, phonopy_grid


def rel(a, b, x, where):
    """Relative L2 deviation of a from b over x[where]."""
    x, a, b = x[where], a[where], b[where]
    return np.sqrt(np.trapezoid((a - b) ** 2, x) / np.trapezoid(b**2, x))


def run(grid, W, flag):
    t0 = time.perf_counter()
    r = phonon_greens(
        grid,
        W,
        max_depth=3,
        gamma_acoustic_radius=2,
        blocks=BlockOptions(resolve_conflicts=flag),
    )
    return -r.im_g.total / np.pi, r.re_g.total, time.perf_counter() - t0


def main(name, n_W=400):
    ph = LOADERS[name]()
    coarse = phonopy_grid(ph, 12)
    W_max = 1.05 * coarse.values.max()
    W = np.linspace(0.0, W_max, n_W + 1)[1:]
    top_acoustic = coarse.values[2].max()
    bottom_optical = coarse.values[3].min()
    windows = {
        "all": np.ones(len(W), bool),
        "acoustic": W <= top_acoustic,
        "optical": W >= bottom_optical,
    }
    print(
        f"\n=== {name}: acoustic bands up to {top_acoustic:.0f}, the "
        f"rest from {bottom_optical:.0f} (rad/ps)^2"
    )
    fine = phonopy_grid(ph, 24)
    ref = {}
    for flag in (False, True):
        g, re, dt = run(fine, W, flag)
        ref[flag] = (g, re)
        print(f"  reference 24^3, rule {'on ' if flag else 'off'}: {dt:.0f} s")
    for key, w in windows.items():
        print(
            f"  references differ, {key:>8}: g "
            f"{100 * rel(ref[True][0], ref[False][0], W, w):.3f} %, Re G "
            f"{100 * rel(ref[True][1], ref[False][1], W, w):.3f} %"
        )
    for flag in (False, True):
        g, re, dt = run(coarse, W, flag)
        label = "rule on " if flag else "rule off"
        for key, w in windows.items():
            parts = []
            for rflag in (False, True):
                gr, rr = ref[rflag]
                parts.append(
                    f"g {100 * rel(g, gr, W, w):6.3f} %, Re G "
                    f"{100 * rel(re, rr, W, w):6.3f} %"
                )
            print(
                f"  12^3 {label}, {key:>8}: vs ref off {parts[0]} | "
                f"vs ref on {parts[1]}"
            )
        print(f"  12^3 {label}: {dt:.1f} s")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
