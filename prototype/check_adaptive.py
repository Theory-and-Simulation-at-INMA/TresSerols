"""The error-controlled prototype (adaptive) against closed forms, next to
the same rule without refinement and the library: errors of N, g and Re G
relative to their largest magnitude over the energies, and the lines per
energy."""

import sys

import numpy as np
from adaptive import AdaptiveLeaf
from check_closed_forms import CASES as RE_G_CASES
from scipy import integrate

from tres_serols import _core


def face_n(x0, sign):
    """N of E = sign (x - x0)^2 + (z - 1/2)^2 + 0.3 y: per x, the z
    integral of clip((a - u^2) / 0.3, 0, 1), a = W - sign (x - x0)^2."""

    def per_x(x, W):
        a = W - sign * (x - x0) ** 2
        u1 = min(0.5, np.sqrt(max(a - 0.3, 0.0)))
        u2 = min(0.5, np.sqrt(max(a, 0.0)))
        return 2 * (u1 + ((a * u2 - u2**3 / 3) - (a * u1 - u1**3 / 3)) / 0.3)

    def N(W):
        pts = (
            sorted(
                {
                    x0 + s * np.sqrt(sign * t)
                    for t in (W, W - 0.3, W - 0.25, W - 0.55)
                    if sign * t > 0
                    for s in (-1, 1)
                    if 0 < x0 + s * np.sqrt(sign * t) < 1
                }
            )
            or None
        )
        return integrate.quad(
            per_x,
            0,
            1,
            args=(W,),
            points=pts,
            limit=1000,
            epsabs=1e-14,
            epsrel=1e-13,
        )[0]

    return N


def edge_n(W):
    def f(x):
        A = (W - (x - 0.5) ** 2) / 0.3
        z1, z2 = np.clip(3 * (A - 1), 0, 1), np.clip(3 * A, 0, 1)
        return z1 + A * (z2 - z1) - (z2**2 - z1**2) / 6

    pts = (
        sorted(
            {
                0.5 + s * np.sqrt(W - k)
                for k in (0, 0.1, 0.3, 0.4)
                for s in (-1, 1)
                if 0 < W - k < 0.25
            }
        )
        or None
    )
    return integrate.quad(
        f, 0, 1, points=pts, limit=1000, epsabs=1e-14, epsrel=1e-13
    )[0]


N_EXACT = {
    "edge minimum": edge_n,
    "face minimum": face_n(0.5, 1.0),
    "saddle face": face_n(0.6, -1.0),
    "minimum outside": face_n(-0.1, 1.0),
}


def run(name, c, W, exact, tol):
    leaves = _core.build_leaf_decomposition(c, 6)
    assert len(leaves) == 1, leaves
    lo, hi, axis, inner = leaves[0]
    out = {}
    for label, t in (("adaptive", tol), ("no refinement", np.inf)):
        leaf = AdaptiveLeaf(c, lo, hi, axis, inner, tol=t)
        res = [leaf.integrate(w) for w in W]
        out[label] = (
            np.array([r[0] for r in res]),
            np.array([r[1] for r in res]),
        )
    lib = np.stack(
        [np.asarray(v) for v in _core.integrate_patches(c[None], W, 6)], axis=1
    )
    lib = lib[:, [0, 2, 1]]  # (N, Re G, g) -> (N, g, Re G)
    s = np.abs(exact).max(axis=0)
    print(f"{name}:")
    for label, (v, lines) in out.items():
        e = np.abs(v - exact).max(axis=0) / s
        print(
            f"  {label:14s} N {e[0]:.1e}  g {e[1]:.1e}  Re G {e[2]:.1e}"
            f"   lines/W mean {lines.mean():.0f} max {lines.max()}"
        )
    e = np.abs(lib - exact).max(axis=0) / s
    print(f"  {'library':14s} N {e[0]:.1e}  g {e[1]:.1e}  Re G {e[2]:.1e}")


if __name__ == "__main__":
    tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-9
    for name, ((c, reg_x, g_x), W) in RE_G_CASES.items():
        exact = np.array([[N_EXACT[name](w), g_x(w), reg_x(w)] for w in W])
        run(name, c, W, exact, tol)
