"""Data for the section on decimation (chapter 19): the Green's function of
a quasi-one-dimensional system by the decimation of a chain of layers, as
in the atomistic Green's function method (the implementation used in the
PULGON project's "transmission" code), against the library.

The test system is the WS2 (6,6) nanotube of lowdim_data. The layer blocks
D_0 (within a cell) and D_1 (from a cell to the next) are the Fourier
coefficients of the same periodic-gauge dynamical matrix D(u) that the
library is given, so both methods start from identical input.

Writes to math/data/:
  dec_ws2.dat       W ((rad/ps)^2); Re G and -Im G / pi per cell from the
                    library on 64 nodes and from decimation with
                    eta = 1e-2 W_max, 1e-3 W_max and 1e-4 W_max
  dec_ws2_err.dat   eta / W_max; the mean relative differences of g and
                    Re G between decimation and the library, and the mean
                    number of decimation steps

Run from the repository root:

    uv run --no-sync python math/scripts/lowdim/decimation.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import REPO, write_table  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "examples"))
from lowdim_phonopy import LOWDIM_DATA, Section, load  # noqa: E402

from tres_serols import phonon_greens  # noqa: E402


def decimate(h00, h01, z, tol=1e-13, maxiter=80):
    """The on-site block of the Green's function (z - H)^-1 of the infinite
    chain of layers with blocks h00 (within a layer) and h01 (from a layer
    to the next), by decimation: each step eliminates every other layer and
    doubles the distance the renormalized couplings span. Returns the block
    and the number of steps."""
    one = np.eye(len(h00))
    eps = h00.astype(complex)
    alpha = h01.astype(complex)  # couples layer n to n + 1
    beta = h01.conj().T.astype(complex)  # couples layer n to n - 1
    for step in range(1, maxiter + 1):
        g = np.linalg.inv(z * one - eps)
        ag, bg = alpha @ g, beta @ g
        eps = eps + ag @ beta + bg @ alpha
        alpha, beta = ag @ alpha, bg @ beta
        if (
            max(np.abs(alpha).max(), np.abs(beta).max())
            < tol * np.abs(eps).max()
        ):
            return np.linalg.inv(z * one - eps), step
    raise RuntimeError("decimation did not converge")


def layer_blocks(section, n_fft=16):
    """D_m, the Fourier coefficients of the periodic-gauge D(u) along the
    section, D(u) = sum_m D_m exp(2 pi i m u): the coupling of a cell to the
    m-th next. Checks that only |m| <= 1 is significant."""
    D = []
    for u in np.arange(n_fft) / n_fft:
        W, U, _ = section.at(np.array([0.0, 0.0, u]))
        D.append((U * W) @ U.conj().T)
    Dm = np.fft.fft(np.array(D), axis=0) / n_fft  # D_m at index -m
    blocks = {m: Dm[(-m) % n_fft] for m in range(-n_fft // 2 + 1, n_fft // 2)}
    norm = np.abs(blocks[0]).max()
    beyond = max(np.abs(blocks[m]).max() for m in blocks if abs(m) > 1)
    print(
        f"layer blocks: |D_m| for |m| > 1 at most {beyond / norm:.1e} of |D_0|",
        file=sys.stderr,
    )
    return blocks[0], blocks[1]


def kspace_trace(h00, h01, z, n):
    """tr G(z) per cell as the average over n points of the zone of
    sum_lambda 1 / (z - W_lambda(u)), with D(u) = h00 + h01 e^{2 pi i u} +
    h01^H e^{-2 pi i u}: exponentially accurate for Im z > 0 (the trapezoid
    rule on an analytic periodic integrand)."""
    u = np.arange(n) / n
    W = np.array(
        [
            np.linalg.eigvalsh(
                h00
                + h01 * np.exp(2j * np.pi * x)
                + h01.conj().T * np.exp(-2j * np.pi * x)
            )
            for x in u
        ]
    )  # (n, bands)
    return np.array(
        [np.mean(np.sum(1 / (zz - W), axis=1)) for zz in np.atleast_1d(z)]
    )


def main():
    data = os.path.join(LOWDIM_DATA, "WS2_nanotube_6_6")
    ph = load(
        os.path.join(data, "POSCAR"),
        os.path.join(data, "FORCE_CONSTANTS_pure.continuum"),
        (1, 1, 4),
    )
    section = Section(ph, [0, 0, 0], [[0, 0, 1]], unit="rad/ps")
    h00, h01 = layer_blocks(section)

    t0 = time.perf_counter()
    grid = section.grid(64)
    w_max = float(grid.values.max())
    W = np.linspace(0.002, 1.02, 800) * w_max
    lib = phonon_greens(grid, W, gamma_acoustic_radius=2, n_flexural=2)
    re_lib, g_lib = lib.re_g.total, -lib.im_g.total / np.pi
    print(
        f"library, 64 nodes: {time.perf_counter() - t0:.0f} s", file=sys.stderr
    )

    # decimation is exact for Im z > 0: compare with the k-space average
    for eta, n in ((1e-2, 4096), (1e-3, 32768)):
        z = W[::40] + 1j * eta * w_max
        dec = np.array([np.trace(decimate(h00, h01, zz)[0]) for zz in z])
        ref = kspace_trace(h00, h01, z, n)
        print(
            f"decimation against the k-space sum ({n} points), eta = {eta:g} W_max: "
            f"largest relative difference {np.max(np.abs(dec - ref) / np.abs(ref)):.1e}",
            file=sys.stderr,
        )

    # the library's g broadened by the same Lorentzian against decimation at
    # equal eta: what is left is the library's own error, smoothed
    Wf = np.linspace(-0.01, 1.03, 8000) * w_max
    gf = (
        -phonon_greens(
            grid, Wf, gamma_acoustic_radius=2, n_flexural=2
        ).im_g.total
        / np.pi
    )
    for eta in (1e-2, 1e-3):
        e = eta * w_max
        z = W[::4]
        lor = e / np.pi / ((z[:, None] - Wf[None, :]) ** 2 + e**2)
        g_lor = np.trapezoid(lor * gf[None, :], Wf, axis=1)
        dec = np.array(
            [
                -np.trace(decimate(h00, h01, zz + 1j * e)[0]).imag / np.pi
                for zz in z
            ]
        )
        print(
            f"library g broadened by eta = {eta:g} W_max against decimation: mean "
            f"relative difference {np.mean(np.abs(g_lor - dec)) / np.mean(dec):.1e}",
            file=sys.stderr,
        )

    cols = {"W": W, "reg_lib": re_lib, "g_lib": g_lib}
    errs = {"eta": [], "g": [], "reg": [], "steps": []}
    for k, eta in enumerate((1e-2, 1e-3, 1e-4, 1e-5)):
        t0 = time.perf_counter()
        G, steps = [], []
        for w in W:
            g00, s = decimate(h00, h01, w + 1j * eta * w_max)
            G.append(np.trace(g00))
            steps.append(s)
        G = np.array(G)
        dt = time.perf_counter() - t0
        re_d, g_d = G.real, -G.imag / np.pi
        inside = W < w_max
        errs["eta"].append(eta)
        errs["g"].append(
            np.mean(np.abs(g_d - g_lib)[inside]) / np.mean(g_lib[inside])
        )
        errs["reg"].append(
            np.mean(np.abs(re_d - re_lib)) / np.mean(np.abs(re_lib))
        )
        errs["steps"].append(np.mean(steps))
        print(
            f"decimation, eta = {eta:g} W_max: {dt:.0f} s, steps {np.mean(steps):.1f}, "
            f"relative differences g {errs['g'][-1]:.2e}, Re G {errs['reg'][-1]:.2e}",
            file=sys.stderr,
        )
        if k < 3:
            cols[f"reg_e{k + 2}"] = re_d
            cols[f"g_e{k + 2}"] = g_d
    write_table(
        "dec_ws2",
        cols,
        "WS2 (6,6) nanotube: Re G and g = -Im G / pi per cell (W in (rad/ps)^2),\n"
        "library on 64 nodes (lib) and decimation with eta = 10^-k W_max (ek)",
    )
    write_table(
        "dec_ws2_err",
        errs,
        "WS2 (6,6) nanotube, decimation against the library on 64 nodes: mean\n"
        "relative differences of g (inside the spectrum) and Re G, and the mean\n"
        "number of decimation steps, against eta / W_max",
    )


if __name__ == "__main__":
    main()
