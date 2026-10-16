"""Data for the tetrahedron-method chapter (chapter 5): a plain linear
tetrahedron method (six tetrahedra per cube around the main diagonal, the
band interpolated linearly in each) applied to the simple-cubic band.

Writes to math/data/:
  tetra_single.dat       W; N, g and Re G of one tetrahedron with vertex
                         energies 0, 1, 2.5, 4 (per unit volume)
  tetra_sc.dat           W; g of the simple-cubic band by the tetrahedron
                         method on 8^3 and 16^3 grids, and exact
  tetra_convergence.dat  n; errors of N and g at W = 2 and of g over the
                         whole band, for n^3 grids
  tetra_lowfreq.dat      omega; g(omega) near omega = 0 from the tetrahedron
                         method interpolating W, interpolating omega, and
                         exact, on 8^3 and 16^3 grids, divided by the exact
                         Debye law omega^2 / (2 pi^2), against omega over
                         the frequency of the nodes next to Gamma

Also prints a check of the closed-form Re G of one tetrahedron against a
direct numerical principal value.
"""

import itertools
import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import write_table  # noqa: E402
from model_bands import g3_scalar  # noqa: E402
from scipy import integrate  # noqa: E402

# the six tetrahedra of the unit cube around the diagonal 0 -> (1, 1, 1):
# for each order of the axes, the path 0, e_i, e_i + e_j, (1, 1, 1)
TETRAHEDRA = []
for perm in itertools.permutations(range(3)):
    v = np.zeros(3, int)
    path = [v.copy()]
    for a in perm:
        v[a] += 1
        path.append(v.copy())
    TETRAHEDRA.append(path)


def vertex_values(values):
    """values: (n, n, n) at the nodes, periodic. Returns (6 n^3, 4) arrays
    of the values at the vertices of every tetrahedron, sorted."""
    n = values.shape[0]
    out = []
    for path in TETRAHEDRA:
        out.append(
            np.stack(
                [
                    np.roll(values, (-p[0], -p[1], -p[2]), (0, 1, 2))
                    for p in path
                ],
                axis=-1,
            ).reshape(n**3, 4)
        )
    return np.sort(np.concatenate(out), axis=1)


def tetra_n_g(e, W):
    """N and g per unit volume of the tetrahedra with sorted vertex values
    e (T, 4), at the energy W, averaged over the tetrahedra."""
    e1, e2, e3, e4 = e.T
    N = np.zeros(len(e))
    g = np.zeros(len(e))
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (e1 < W) & (W <= e2)
        d = (e2 - e1) * (e3 - e1) * (e4 - e1)
        x = W - e1
        N[m] = (x**3 / d)[m]
        g[m] = (3 * x**2 / d)[m]
        m = (e2 < W) & (W <= e3)
        x = W - e2
        a = (e3 - e1) * (e4 - e1)
        b = (e3 - e2) * (e4 - e2)
        e21 = e2 - e1
        N[m] = (
            (e21**2 + 3 * e21 * x + 3 * x**2 - (e3 - e1 + e4 - e2) * x**3 / b)
            / a
        )[m]
        g[m] = ((3 * e21 + 6 * x - 3 * (e3 - e1 + e4 - e2) * x**2 / b) / a)[m]
        m = (e3 < W) & (W < e4)
        x = e4 - W
        d = (e4 - e1) * (e4 - e2) * (e4 - e3)
        N[m] = (1 - x**3 / d)[m]
        g[m] = (3 * x**2 / d)[m]
    N[W >= e4] = 1.0
    return N.mean(), g.mean()


def tetra_reg(e, W):
    """Closed-form Re G per unit volume of one tetrahedron with distinct
    vertex values e (4,): 3 sum_k (W - e_k)^2 ln|W - e_k| / prod_{j!=k}
    (e_j - e_k)."""
    s = 0.0
    for k in range(4):
        p = np.prod([e[j] - e[k] for j in range(4) if j != k])
        d = W - e[k]
        s += 3 * d * d * np.log(abs(d)) / p if d != 0 else 0.0
    return s


def sc_values(n):
    u = np.arange(n) / n
    s = 4.0 * np.sin(np.pi * u) ** 2
    return s[:, None, None] + s[None, :, None] + s[None, None, :]


def single_tetrahedron():
    e = np.array([0.0, 1.0, 2.5, 4.0])
    W = np.linspace(-1.0, 5.0, 601)
    N, g, reg = [], [], []
    for w in W:
        n_, g_ = tetra_n_g(e[None, :], w)
        N.append(n_)
        g.append(g_)
        reg.append(tetra_reg(e, w))
    write_table(
        "tetra_single",
        {"W": W, "N": N, "g": g, "reg": reg},
        "one tetrahedron, vertex values 0, 1, 2.5, 4; per unit volume",
    )

    # check Re G against a direct principal value of the Hilbert transform
    # of the piecewise-quadratic g (singularity subtraction)
    def g_of(x):
        return tetra_n_g(e[None, :], x)[1]

    for w in (0.5, 1.7, 3.2, 6.0, -2.0):
        gw = g_of(w) if 0 < w < 4 else 0.0
        pts = [p for p in (1.0, 2.5, w) if 0 < p < 4]
        reg_part, _ = integrate.quad(
            lambda x: (g_of(x) - gw) / (w - x) if x != w else 0.0,
            0.0,
            4.0,
            points=pts,
            limit=200,
        )
        direct = reg_part + (
            gw * np.log(abs(w / (w - 4.0))) if 0 < w < 4 else 0.0
        )
        print(
            f"Re G check at W = {w}: closed form {tetra_reg(e, w):.12f},"
            f" direct {direct:.12f}",
            file=sys.stderr,
        )


def sc_dos():
    W = np.linspace(-0.5, 12.5, 651)
    exact = np.array([g3_scalar(w) for w in W])
    cols = {"W": W, "exact": exact}
    for n in (8, 16):
        e = vertex_values(sc_values(n))
        cols[f"g{n}"] = [tetra_n_g(e, w)[1] for w in W]
    write_table(
        "tetra_sc",
        cols,
        "simple-cubic band: exact DOS and the linear tetrahedron method on\n"
        "n^3 grids (gn)",
    )


def convergence():
    W0 = 2.0
    N_exact = integrate.quad(g3_scalar, 0.0, W0, limit=200)[0]
    g_exact = g3_scalar(W0)
    W_all = np.linspace(0.0, 12.0, 241)[1:-1]
    g_all = np.array([g3_scalar(w) for w in W_all])
    ns = [4, 6, 8, 12, 16, 24, 32, 48, 64]
    eN, eg, eL1 = [], [], []
    for n in ns:
        e = vertex_values(sc_values(n))
        N_t, g_t = tetra_n_g(e, W0)
        eN.append(abs(N_t - N_exact))
        eg.append(abs(g_t - g_exact))
        g_t_all = np.array([tetra_n_g(e, w)[1] for w in W_all])
        eL1.append(np.mean(np.abs(g_t_all - g_all)) * 12.0)
        print(
            f"n = {n}: {eN[-1]:.3e} {eg[-1]:.3e} {eL1[-1]:.3e}",
            file=sys.stderr,
        )
    write_table(
        "tetra_convergence",
        {"n": ns, "err_N": eN, "err_g": eg, "err_g_L1": eL1},
        "simple-cubic band, linear tetrahedron method on n^3 grids:\n"
        "|N - N_exact| and |g - g_exact| at W = 2, and the integral of\n"
        "|g - g_exact| over the band",
    )


def low_frequency():
    # near Gamma: W = 4 pi^2 |u|^2, omega = 2 pi |u|, N(omega) = omega^3 /
    # (6 pi^2), g(omega) = omega^2 / (2 pi^2)
    cols = {}
    for n in (8, 16):
        W = sc_values(n)
        eW = vertex_values(W)
        eo = vertex_values(np.sqrt(W))
        omega_max = 2.0 * np.sin(np.pi / n) * 1.2
        omega = np.linspace(0.0, omega_max, 121)[1:]
        debye = omega**2 / (2 * np.pi**2)
        gW = np.array([2 * o * tetra_n_g(eW, o * o)[1] for o in omega])
        go = np.array([tetra_n_g(eo, o)[1] for o in omega])
        # the exact g(omega) = 2 omega g3(omega^2)
        ex = np.array([2 * o * g3_scalar(o * o) for o in omega])
        # omega_1: the frequency at the nodes next to Gamma
        cols[f"x{n}"] = omega / (2.0 * np.sin(np.pi / n))
        cols[f"inW{n}"] = gW / debye
        cols[f"inomega{n}"] = go / debye
        cols[f"exact{n}"] = ex / debye
    write_table(
        "tetra_lowfreq",
        cols,
        "simple-cubic band near omega = 0: g(omega) / (omega^2 / 2 pi^2)\n"
        "from the tetrahedron method interpolating W (inW) or omega\n"
        "(inomega), and exact; x = omega / omega_1, omega_1 = 2 sin(pi/n)\n"
        "the frequency at the nodes next to Gamma",
    )


def main():
    single_tetrahedron()
    sc_dos()
    convergence()
    low_frequency()


if __name__ == "__main__":
    main()
