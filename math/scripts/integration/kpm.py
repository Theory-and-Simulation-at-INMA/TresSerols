"""Data for the section on the kernel polynomial method (chapter 5):
Chebyshev moments with a stochastic trace and the Jackson kernel, as in
chebyoxa, on real-space supercells of the simple-cubic band and of silicon.

Writes to math/data/:
  alt_kpm_kernel.dat   x; delta(x - 0.3) from 64 Chebyshev moments, plain
                       and with the Jackson and Lorentz kernels
  alt_kpm_sc.dat       W; the simple-cubic band's DOS by the kernel
                       polynomial method (64^3 supercell) with several
                       numbers of moments, and exact; alt_kpm_sc_err.dat
                       the errors against the number of moments
  alt_kpm_si_err.dat   n; relative errors of Si g(W) and Re G(W) on 16^3
                       and 32^3 supercells against the 64^3 tetrahedron
                       reference
  alt_kpm_si.dat       W; the curves at the best number of moments, with
                       the reference; alt_kpm_si_low.dat at low W

Run from the repository root, after math/scripts/problem/si_spectra.py:

    uv run --no-sync python math/scripts/integration/kpm.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import REPO, load_silicon, read_table, write_table  # noqa: E402
from model_bands import g3_scalar  # noqa: E402
from scipy import sparse  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "examples"))
from phonopy_silicon_low_frequency_demo import (  # noqa: E402
    FourierDynamicalMatrix,
)


def jackson(n):
    """The Jackson kernel's damping factors g_0 .. g_{n-1}."""
    k = np.arange(n)
    q = np.pi / (n + 1)
    return ((n - k + 1) * np.cos(k * q) + np.sin(k * q) / np.tan(q)) / (n + 1)


def lorentz(n, lam=4.0):
    """The Lorentz kernel's damping factors g_0 .. g_{n-1}."""
    k = np.arange(n)
    return np.sinh(lam * (1 - k / n)) / np.sinh(lam)


def kpm_kernels():
    """delta(x - 0.3) expanded in 64 Chebyshev moments: truncated, with the
    Jackson kernel and with the Lorentz kernel (lambda = 4)."""
    n, x0 = 64, 0.3
    x = np.linspace(-0.995, 0.995, 399)
    mu = np.cos(np.arange(n) * np.arccos(x0))  # mu_k = T_k(x0)
    cols = {"x": x}
    for name, damp in (
        ("plain", np.ones(n)),
        ("jackson", jackson(n)),
        ("lorentz", lorentz(n)),
    ):
        c = damp * mu
        series = (
            c[0] + 2 * np.cos(np.outer(np.arccos(x), np.arange(1, n))) @ c[1:]
        )
        cols[name] = series / (np.pi * np.sqrt(1 - x * x))
    write_table(
        "alt_kpm_kernel",
        cols,
        "delta(x - 0.3) from 64 Chebyshev moments: truncated series, Jackson\n"
        "kernel, Lorentz kernel (lambda = 4)",
    )


def kpm_moments(H, n_mom, n_vec, seed=0):
    """mu_k = Tr T_k(H) / dim by the stochastic trace with n_vec random
    vectors of +-1 entries (H real symmetric, spectrum in (-1, 1))."""
    rng = np.random.default_rng(seed)
    dim = H.shape[0]
    v0 = rng.choice([-1.0, 1.0], size=(dim, n_vec))
    mu = np.zeros(n_mom)
    t_prev, t_cur = v0, H @ v0
    mu[0] = np.sum(v0 * v0) / (dim * n_vec)
    mu[1] = np.sum(v0 * t_cur) / (dim * n_vec)
    for k in range(2, n_mom):
        t_prev, t_cur = t_cur, 2 * (H @ t_cur) - t_prev
        mu[k] = np.sum(v0 * t_cur) / (dim * n_vec)
    return mu


def kpm_dos_reg(mu, x):
    """rho(x) and Re G(x) (in the scaled variable, x in (-1, 1)) from the
    moments with the Jackson kernel:
    G(x + i0) = -i / sqrt(1 - x^2) [g_0 mu_0 + 2 sum_k g_k mu_k e^{-ik phi}],
    phi = arccos x."""
    n = len(mu)
    gm = jackson(n) * mu
    phi = np.arccos(x)
    k = np.arange(1, n)
    c = gm[0] + 2 * np.cos(np.outer(phi, k)) @ gm[1:]
    s = 2 * np.sin(np.outer(phi, k)) @ gm[1:]
    w = 1 / np.sqrt(1 - x * x)
    return c * w / np.pi, -s * w


def sc_supercell(L):
    """The simple-cubic band W(u) = 6 - 2 sum_a cos(2 pi u_a) as a
    real-space matrix on an L^3 periodic supercell: 6 minus the adjacency
    matrix of the six neighbours."""
    n = L**3
    idx = np.arange(n).reshape(L, L, L)
    rows, cols = [], []
    for a in range(3):
        for s in (1, -1):
            rows.append(idx.ravel())
            cols.append(np.roll(idx, s, axis=a).ravel())
    A = sparse.csr_matrix(
        (np.ones(6 * n), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    return 6 * sparse.identity(n, format="csr") - A


def kpm_sc():
    L = 64
    H = sc_supercell(L)
    lo, hi = -0.05, 12.05
    Hs = (H - 0.5 * (hi + lo) * sparse.identity(H.shape[0])) / (
        0.5 * (hi - lo)
    )
    Hs = Hs.tocsr()
    W = np.linspace(0.02, 11.98, 599)
    x = (W - 0.5 * (hi + lo)) / (0.5 * (hi - lo))
    exact = np.array([g3_scalar(w) for w in W])
    cols = {"W": W, "exact": exact}
    t0 = time.perf_counter()
    mu_all = kpm_moments(Hs, 4096, 8)
    print(
        f"KPM moments sc 64^3, 4096 x 8: {time.perf_counter() - t0:.0f} s",
        file=sys.stderr,
    )
    errs = {"n": [], "L1": [], "at2": []}
    for n in (64, 128, 256, 512, 1024, 2048, 4096):
        rho, _ = kpm_dos_reg(mu_all[:n], x)
        g = rho / (0.5 * (hi - lo))
        if n in (128, 512, 2048):
            cols[f"g{n}"] = g
        errs["n"].append(n)
        errs["L1"].append(np.trapezoid(np.abs(g - exact), W))
        errs["at2"].append(abs(np.interp(2.0, W, g) - g3_scalar(2.0)))
    write_table(
        "alt_kpm_sc",
        cols,
        "simple-cubic band: DOS by the kernel polynomial method (64^3 supercell,\n"
        "8 random vectors, Jackson kernel) with n moments (gN), and exact",
    )
    write_table(
        "alt_kpm_sc_err",
        errs,
        "simple-cubic band, kernel polynomial method: integral of |g - g_exact|\n"
        "over the band and |g - g_exact| at W = 2, against the number of moments",
    )


def si_supercell(ph, L):
    """Si's dynamical matrix in real space on an L^3 periodic supercell of the
    primitive cell, from phonopy's force constants (W in (rad/ps)^2), real
    symmetric: the inverse Fourier transform of FourierDynamicalMatrix."""
    F = FourierDynamicalMatrix(ph)
    n_at = F.n // 3
    pos = ph.primitive.scaled_positions
    cells = np.arange(L**3).reshape(L, L, L)
    rows, cols, vals = [], [], []
    for i, j, R, B in F._groups:
        lat = np.rint(R - (pos[j] - pos[i])).astype(int)  # lattice vectors
        for Lt, Bt in zip(lat, B):
            src = cells.ravel()
            dst = np.roll(cells, tuple(-Lt), axis=(0, 1, 2)).ravel()
            for a in range(3):
                for b in range(3):
                    rows.append(3 * (n_at * src + i) + a)
                    cols.append(3 * (n_at * dst + j) + b)
                    vals.append(np.full(src.size, Bt[a, b].real))
    n = 3 * n_at * L**3
    A = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    return (0.5 * (A + A.T)).tocsr()


def kpm_si():
    """Si by the kernel polynomial method on L^3 supercells: the errors of g
    and Re G against the 64^3 tetrahedron reference (W > 30) for several
    numbers of moments, and the curves of the best setting per supercell."""
    ph = load_silicon()
    ref = read_table("si_spectra_W")
    low = read_table("si_spectra_low")
    W = ref["W"][1:]
    mask = W > 30

    def rel(a, b):
        return np.sqrt(np.sum((a - b)[mask] ** 2) / np.sum(b[mask] ** 2))

    lo, hi = -100.0, 1.06 * ref["W"].max()
    scale, centre = 0.5 * (hi - lo), 0.5 * (hi + lo)
    x = (W - centre) / scale
    xl = (low["W"] - centre) / scale
    errs = {"n": [64, 128, 256, 512, 1024, 2048]}
    curves = {"W": W, "g_ref": ref["g_ref"][1:], "reg_ref": ref["reg_ref"][1:]}
    lows = {"W": low["W"], "g_ref": low["g_ref"], "g_ts": low["g_ts"]}
    for L, n_vec in ((16, 4), (32, 2)):
        t0 = time.perf_counter()
        D = si_supercell(ph, L)
        Ds = ((D - centre * sparse.identity(D.shape[0])) / scale).tocsr()
        mu = kpm_moments(Ds, max(errs["n"]), n_vec)
        print(
            f"KPM Si {L}^3 (dim {D.shape[0]}, nnz {D.nnz}), {max(errs['n'])} "
            f"moments x {n_vec} vectors: {time.perf_counter() - t0:.0f} s",
            file=sys.stderr,
        )
        eg, er = [], []
        best = None
        for n in errs["n"]:
            rho, re = kpm_dos_reg(mu[:n], x)
            g, reg = 6 * rho / scale, 6 * re / scale
            eg.append(rel(g, ref["g_ref"][1:]))
            er.append(rel(reg, ref["reg_ref"][1:]))
            if best is None or eg[-1] < best[0]:
                best = (eg[-1], n, g, reg)
        errs[f"g{L}"] = eg
        errs[f"reg{L}"] = er
        _, n_best, g, reg = best
        curves[f"g{L}"] = g
        curves[f"reg{L}"] = reg
        rl, _ = kpm_dos_reg(mu[:n_best], xl)
        lows[f"g{L}"] = 6 * rl / scale
        print(
            f"KPM Si {L}^3: errors of g {np.round(eg, 4)}, Re G {np.round(er, 4)}; "
            f"best {n_best} moments",
            file=sys.stderr,
        )
        curves_note = f"{L}^3: {n_best} moments"
        errs.setdefault("note", []).append(curves_note)
    notes = errs.pop("note")
    write_table(
        "alt_kpm_si_err",
        errs,
        "Si, kernel polynomial method on L^3 supercells (Jackson kernel): relative\n"
        "L2 errors of g (gL) and Re G (regL) for W > 30 against the 64^3\n"
        "tetrahedron reference, against the number of moments n",
    )
    write_table(
        "alt_kpm_si",
        curves,
        "Si, kernel polynomial method, the best number of moments per supercell\n"
        "("
        + "; ".join(notes)
        + "): g(W), Re G(W); the 64^3 tetrahedron reference",
    )
    write_table(
        "alt_kpm_si_low",
        lows,
        "Si at low W: kernel polynomial method (best settings), tetrahedra 64^3,\n"
        "TresSerols 12^3",
    )


def main():
    kpm_kernels()
    kpm_sc()
    kpm_si()


if __name__ == "__main__":
    main()
