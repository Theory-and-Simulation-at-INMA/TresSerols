"""Data for the section on the triangle method (chapter 21): the linear
triangle method in two dimensions, implemented here from its closed forms.

Writes to math/data/:
  alt_tri_check.dat    one triangle: N, g and Re G in closed form; prints
                       a check of Re G against a direct principal value
  alt_tri_square.dat   n; RMS errors of N, g and Re G of the square lattice
                       E = -2 (cos 2 pi u + cos 2 pi v) by triangles
  alt_tri_low.dat      omega / omega_1; the triangle method's g(omega) on a
                       linear isotropic branch near Gamma, over the exact

Run from the repository root:

    uv run --no-sync python math/scripts/lowdim/triangles.py
"""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import REPO, write_table  # noqa: E402
from scipy import integrate  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "tests"))
import test_two_dimensional as t2  # noqa: E402

TRIANGLES = (((0, 0), (1, 0), (1, 1)), ((0, 0), (0, 1), (1, 1)))


def triangle_values(values):
    """(2 n^2, 3) sorted vertex values of the triangles of an n x n
    periodic grid (each square split along its diagonal (0,0)-(1,1))."""
    out = []
    for tri in TRIANGLES:
        out.append(
            np.stack(
                [np.roll(values, (-a, -b), (0, 1)) for a, b in tri], -1
            ).reshape(-1, 3)
        )
    return np.sort(np.concatenate(out), axis=1)


def tri_n_g(e, W):
    """N and g per unit area of triangles with sorted vertex values e."""
    e1, e2, e3 = e.T
    N = np.zeros(len(e))
    g = np.zeros(len(e))
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (e1 < W) & (W <= e2)
        d = (e2 - e1) * (e3 - e1)
        N[m] = ((W - e1) ** 2 / d)[m]
        g[m] = (2 * (W - e1) / d)[m]
        m = (e2 < W) & (W < e3)
        d = (e3 - e1) * (e3 - e2)
        N[m] = (1 - (e3 - W) ** 2 / d)[m]
        g[m] = (2 * (e3 - W) / d)[m]
    N[W >= e3] = 1.0
    return N.mean(), g.mean()


def tri_reg(e, W):
    """Re G per unit area of triangles with sorted, distinct vertex values:
    2 sum_k (W - e_k) ln|W - e_k| / prod_{j != k} (e_k - e_j)."""
    s = np.zeros(len(e))
    for k in range(3):
        p = np.ones(len(e))
        for j in range(3):
            if j != k:
                p *= e[:, k] - e[:, j]
        d = W - e[:, k]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(d != 0, d * np.log(np.abs(d)), 0.0)
        s += 2 * t / p
    return s.mean()


def triangle_check():
    e = np.array([[0.0, 1.0, 2.5]])
    W = np.linspace(-0.5, 3.0, 351)
    rows = [(tri_n_g(e, w) + (tri_reg(e, w),)) for w in W]
    write_table(
        "alt_tri_check",
        {
            "W": W,
            "N": [r[0] for r in rows],
            "g": [r[1] for r in rows],
            "reg": [r[2] for r in rows],
        },
        "one triangle, vertex values 0, 1, 2.5: N, g and Re G per unit area",
    )

    def g_of(x):
        return tri_n_g(e, x)[1]

    for w in (0.4, 1.7, 3.5, -1.0):
        gw = g_of(w) if 0 < w < 2.5 else 0.0
        pts = [p for p in (1.0, w) if 0 < p < 2.5]
        reg = integrate.quad(
            lambda x: (g_of(x) - gw) / (w - x) if x != w else 0.0,
            0.0,
            2.5,
            points=pts,
            limit=200,
        )[0]
        direct = reg + (
            gw * np.log(abs(w / (w - 2.5))) if 0 < w < 2.5 else 0.0
        )
        print(
            f"triangle Re G at W = {w}: closed {tri_reg(e, w):.12f}, "
            f"direct {direct:.12f}",
            file=sys.stderr,
        )


def triangle_square():
    e = np.linspace(-3.95, 3.95, 159)
    e = e[np.abs(e) > 0.05]
    u = (np.arange(200000) + 0.5) / 200000
    N_ex = np.array(
        [
            np.mean(
                np.arccos(np.clip(-x / 2 - np.cos(2 * np.pi * u), -1, 1))
                / np.pi
            )
            for x in e
        ]
    )
    g_ex, re_ex = t2.exact(e.copy())
    cols = {k: [] for k in ("n", "N", "g", "reg")}
    for n in (8, 12, 16, 24, 32, 48, 64):
        E, _ = t2.square(n)
        # break the exact ties of the symmetric grid for the closed-form Re G
        tv = triangle_values(
            E[0] + 1e-9 * np.random.default_rng(1).random((n, n))
        )
        Ng = np.array([tri_n_g(tv, x) for x in e])
        rg = np.array([tri_reg(tv, x) for x in e])

        def rms(a, b):
            return np.sqrt(np.mean((a - b) ** 2))

        cols["n"].append(n)
        cols["N"].append(rms(Ng[:, 0], N_ex))
        cols["g"].append(rms(Ng[:, 1], g_ex))
        cols["reg"].append(rms(rg, re_ex))
        print(
            f"triangles {n}: {[cols[k][-1] for k in ('N', 'g', 'reg')]}",
            file=sys.stderr,
        )
    write_table(
        "alt_tri_square",
        cols,
        "square lattice by the linear triangle method on n x n: RMS errors of\n"
        "N, g and Re G over |E| in [0.05, 3.95]",
    )


def triangle_low():
    # the in-plane branch of the layer model, W = 3 s, s = 4 - 2 cos x - 2
    # cos y ~ (2 pi |u|)^2: omega ~ sqrt(3) 2 pi |u|, N = omega^2 / (12 pi),
    # g(omega) = omega / (6 pi)
    cols = {}
    for n in (16, 32):
        u = np.arange(n) / n
        x, y = np.meshgrid(2 * np.pi * u, 2 * np.pi * u, indexing="ij")
        omega_nodes = np.sqrt(3 * (4 - 2 * np.cos(x) - 2 * np.cos(y)))
        tv = triangle_values(omega_nodes)
        om1 = np.sqrt(3 * (2 - 2 * np.cos(2 * np.pi / n)))
        om = np.linspace(0, 1.2 * om1, 121)[1:]
        g = np.array([tri_n_g(tv, w)[1] for w in om])
        cols[f"x{n}"] = om / om1
        cols[f"r{n}"] = g / (om / (6 * np.pi))
    write_table(
        "alt_tri_low",
        cols,
        "linear isotropic branch near Gamma: the triangle method's g(omega)\n"
        "(interpolating omega) over the exact omega / (6 pi), against omega\n"
        "over the frequency omega_1 of the nodes next to Gamma",
    )


def main():
    triangle_check()
    triangle_square()
    triangle_low()


if __name__ == "__main__":
    main()
