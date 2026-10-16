"""Data for the interpolation chapter (chapter 6).

Writes to math/data/:
  interp_1d.dat      n; max errors of piecewise-linear and cubic Hermite
                     interpolation of the chain band 4 sin^2(pi u) on n
                     nodes (values and derivatives)
  interp_runge.dat   x; 1/(1 + 25 x^2) on [-1, 1] and its interpolating
                     polynomials of degree 10 on equispaced nodes and on
                     Chebyshev nodes
  interp_3d.dat      n; max errors over random points of trilinear
                     interpolation, of the library's tricubic patches
                     (mixed partials by finite differences) and of tricubic
                     patches with exact mixed partials, for the test band
                     below on n^3 grids; and of the tricubic gradients
  interp_c1.dat      the largest jumps of the library's patches and of
                     their gradients across cube faces (one row)

The test band is not separable, so that its mixed partials are nonzero:
  W(u) = 3 - (c1 c2 + c2 c3 + c3 c1) + (1 - c1 c2 c3) / 2,
  c_a = cos 2 pi u_a  (range [0, 4.5]).
"""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import write_table  # noqa: E402

from tres_serols import BandGrid, band_patches  # noqa: E402

TWO_PI = 2.0 * np.pi


def band(u):
    c = np.cos(TWO_PI * u)
    c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2]
    return 3.0 - (c1 * c2 + c2 * c3 + c3 * c1) + 0.5 * (1.0 - c1 * c2 * c3)


def band_derivatives(u):
    """Value, gradient (3), mixed partials (uv, vw, wu) and uvw."""
    c = np.cos(TWO_PI * u)
    s = np.sin(TWO_PI * u)
    pi = np.pi
    W = band(u)
    grad = []
    for a in range(3):
        b, d = (a + 1) % 3, (a + 2) % 3
        grad.append(
            TWO_PI * s[..., a] * (c[..., b] + c[..., d])
            + pi * s[..., a] * c[..., b] * c[..., d]
        )
    mixed = []
    for a in range(3):
        b, d = (a + 1) % 3, (a + 2) % 3
        mixed.append(
            -4 * pi**2 * s[..., a] * s[..., b]
            - 2 * pi**2 * s[..., a] * s[..., b] * c[..., d]
        )
    uvw = 4 * pi**3 * s[..., 0] * s[..., 1] * s[..., 2]
    return W, np.stack(grad, -1), np.stack(mixed, -1), uvw


def hermite_matrix_inverse():
    """The inverse of the 64 x 64 matrix of Hermite conditions (8 corners x
    f, fx, fy, fz, fxy, fyz, fzx, fxyz) on the power basis x^i y^j z^k."""
    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    ders = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 1),
    ]

    def mono(p, d, x):
        if d > p:
            return 0.0
        f = 1.0
        for q in range(p - d + 1, p + 1):
            f *= q
        return f * x ** (p - d)

    A = np.zeros((64, 64))
    row = 0
    for cn in corners:
        for d in ders:
            col = 0
            for i in range(4):
                for j in range(4):
                    for k in range(4):
                        A[row, col] = (
                            mono(i, d[0], cn[0])
                            * mono(j, d[1], cn[1])
                            * mono(k, d[2], cn[2])
                        )
                        col += 1
            row += 1
    return corners, np.linalg.inv(A)


CORNERS, AINV = hermite_matrix_inverse()


def exact_patch(n, cube):
    """Tricubic coefficients c[i, j, k] of the cube with lowest node `cube`
    from the exact derivatives (mixed ones included)."""
    h = 1.0 / n
    data = []
    for cn in CORNERS:
        u = (np.array(cube) + np.array(cn)) * h
        W, g, m, t = band_derivatives(u)
        data += [
            W,
            *(g * h),
            m[0] * h * h,
            m[1] * h * h,
            m[2] * h * h,
            t * h**3,
        ]
    return (AINV @ np.array(data)).reshape(4, 4, 4)


def eval_patch(c, x):
    """Value and local gradient of the patch c at local x (3,)."""
    p = [x[a] ** np.arange(4) for a in range(3)]
    dp = [np.array([0.0, 1.0, 2 * x[a], 3 * x[a] ** 2]) for a in range(3)]
    v = np.einsum("ijk,i,j,k", c, p[0], p[1], p[2])
    g = np.array(
        [
            np.einsum("ijk,i,j,k", c, dp[0], p[1], p[2]),
            np.einsum("ijk,i,j,k", c, p[0], dp[1], p[2]),
            np.einsum("ijk,i,j,k", c, p[0], p[1], dp[2]),
        ]
    )
    return v, g


def grid_of(n):
    u = np.stack(np.meshgrid(*(np.arange(n) / n,) * 3, indexing="ij"), -1)
    W, g, _, _ = band_derivatives(u)
    return BandGrid(W[None], g[None]), W


def trilinear(Wn, n, cube, x):
    i, j, k = cube
    v = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (x[0] if a else 1 - x[0]) * (x[1] if b else 1 - x[1])
                w *= x[2] if c else 1 - x[2]
                v += w * Wn[(i + a) % n, (j + b) % n, (k + c) % n]
    return v


def errors_3d():
    rng = np.random.default_rng(7)
    ns = [4, 6, 8, 12, 16, 24, 32]
    cols = {
        k: [] for k in ("n", "trilinear", "tricubic", "exact_mixed", "grad")
    }
    for n in ns:
        grid, Wn = grid_of(n)
        m = 400
        cubes = rng.integers(0, n, size=(m, 3))
        xs = rng.random((m, 3))
        patches = band_patches(
            grid, np.column_stack([np.zeros(m, int), cubes])
        )
        e_tl = e_tc = e_ex = e_g = 0.0
        for c, cube, x in zip(patches, cubes, xs):
            u = (cube + x) / n
            W, g, _, _ = band_derivatives(u)
            v, gl = eval_patch(c, x)
            e_tc = max(e_tc, abs(v - W))
            e_g = max(e_g, np.max(np.abs(gl * n - g)))
            e_tl = max(e_tl, abs(trilinear(Wn, n, cube, x) - W))
            v_ex, _ = eval_patch(exact_patch(n, cube), x)
            e_ex = max(e_ex, abs(v_ex - W))
        for k, val in zip(cols, (n, e_tl, e_tc, e_ex, e_g)):
            cols[k].append(val)
        print(
            f"n = {n}: {e_tl:.2e} {e_tc:.2e} {e_ex:.2e} {e_g:.2e}",
            file=sys.stderr,
        )
    write_table(
        "interp_3d",
        cols,
        "test band, max errors over 400 random points: trilinear values,\n"
        "library tricubic values, tricubic with exact mixed partials,\n"
        "library tricubic gradients (reduced)",
    )


def continuity():
    n = 8
    grid, _ = grid_of(n)
    P = band_patches(grid)[0]
    rng = np.random.default_rng(3)
    jv = jg = 0.0
    for _ in range(300):
        i, j, k = rng.integers(0, n, 3)
        a = rng.integers(0, 3)
        y = rng.random(3)
        lo = (i, j, k)
        hi = list(lo)
        hi[a] = (hi[a] + 1) % n
        x_lo = y.copy()
        x_lo[a] = 1.0
        x_hi = y.copy()
        x_hi[a] = 0.0
        v1, g1 = eval_patch(P[lo], x_lo)
        v2, g2 = eval_patch(P[tuple(hi)], x_hi)
        jv = max(jv, abs(v1 - v2))
        jg = max(jg, np.max(np.abs(g1 - g2)) * n)
    print(f"face jumps: value {jv:.2e}, gradient {jg:.2e}", file=sys.stderr)
    write_table(
        "interp_c1",
        {"value_jump": [jv], "gradient_jump": [jg]},
        "largest jumps across cube faces of the library's patches (8^3)",
    )


def errors_1d():
    ns = [4, 6, 8, 12, 16, 24, 32, 48, 64]
    x = np.linspace(0, 1, 20001)[:-1]
    f = 4 * np.sin(np.pi * x) ** 2
    fp = 4 * np.pi * np.sin(2 * np.pi * x)
    cols = {k: [] for k in ("n", "linear", "hermite", "linear_d", "hermite_d")}
    for n in ns:
        h = 1.0 / n
        j = np.minimum((x / h).astype(int), n - 1)
        t = x / h - j
        u0, u1 = j * h, (j + 1) * h
        f0, f1 = 4 * np.sin(np.pi * u0) ** 2, 4 * np.sin(np.pi * u1) ** 2
        d0 = 4 * np.pi * np.sin(2 * np.pi * u0) * h
        d1 = 4 * np.pi * np.sin(2 * np.pi * u1) * h
        lin = (1 - t) * f0 + t * f1
        h00 = 2 * t**3 - 3 * t**2 + 1
        h10 = t**3 - 2 * t**2 + t
        h01 = -2 * t**3 + 3 * t**2
        h11 = t**3 - t**2
        her = h00 * f0 + h10 * d0 + h01 * f1 + h11 * d1
        dher = (
            (6 * t**2 - 6 * t) * f0
            + (3 * t**2 - 4 * t + 1) * d0
            + (-6 * t**2 + 6 * t) * f1
            + (3 * t**2 - 2 * t) * d1
        ) / h
        dlin = (f1 - f0) / h
        for k, val in zip(
            cols,
            (
                n,
                np.max(np.abs(lin - f)),
                np.max(np.abs(her - f)),
                np.max(np.abs(dlin - fp)),
                np.max(np.abs(dher - fp)),
            ),
        ):
            cols[k].append(val)
    write_table(
        "interp_1d",
        cols,
        "chain band 4 sin^2(pi u) on n nodes: max errors of piecewise-linear\n"
        "and cubic Hermite interpolation, values and derivatives (_d)",
    )


def runge():
    x = np.linspace(-1, 1, 801)
    f = 1 / (1 + 25 * x**2)
    deg = 10
    xe = np.linspace(-1, 1, deg + 1)
    xc = np.cos(np.pi * (np.arange(deg + 1) + 0.5) / (deg + 1))

    def lagrange(nodes):
        y = 1 / (1 + 25 * nodes**2)
        out = np.zeros_like(x)
        for i, xi in enumerate(nodes):
            li = np.ones_like(x)
            for j, xj in enumerate(nodes):
                if j != i:
                    li *= (x - xj) / (xi - xj)
            out += y[i] * li
        return out

    write_table(
        "interp_runge",
        {"x": x, "f": f, "equi": lagrange(xe), "cheb": lagrange(xc)},
        "1/(1 + 25 x^2) and its degree-10 interpolants on equispaced and\n"
        "Chebyshev nodes",
    )


def main():
    errors_1d()
    runge()
    errors_3d()
    continuity()


if __name__ == "__main__":
    main()
