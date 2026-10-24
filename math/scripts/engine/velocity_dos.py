"""Data for the velocity-weighted density of states (chapter 13, section on
electronic bands): two bands that cross, sorted node by node as a band
structure's eigenvalues are, and the transport distribution
Xi(E) = (1/3) sum_n int |dE_n/du|^2 delta(E - E_n) d^3u from the patch
gradient (band_velocity_dos) and from |dE/du|^2 at the nodes contracted
with the trilinear delta-function weights (band_delta_weights).

The bands: a = -sum_a cos(2 pi u_a), b = 0.1 + a(u + e_1 / 2) / 2. Xi does
not depend on the labelling, so the exact value is a's plus b's, each a
one-dimensional integral over the square lattice's DOS. The two cross on a
surface that is not an isosurface, at energies in [-1.27, 1.41].

Writes to math/data/:
  el_vdos.dat   n; root-mean-square relative errors of Xi from the patch
                gradient and from the trilinear numerator, outside the
                crossing window (E = -2.4, -1.8, 1.8, 2.4) and inside it
                (12 energies in [-1.1, 1.25])
"""

import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import ellipkm1

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import write_table  # noqa: E402

from tres_serols import (  # noqa: E402
    BandGrid,
    band_delta_weights,
    band_velocity_dos,
)

SMOOTH = np.array([-2.4, -1.8, 1.8, 2.4])
CROSSING = np.linspace(-1.1, 1.25, 12)
SIZES = (12, 16, 24, 32, 48, 64, 96)


def cosine_band(n, shift=0):
    u = np.arange(n) / n
    U = np.meshgrid(u, u, u, indexing="ij")
    E = -sum(np.cos(2 * np.pi * x) for x in U)
    G = np.stack([2 * np.pi * np.sin(2 * np.pi * x) for x in U], axis=-1)
    return np.roll(E, -shift, axis=0), np.roll(G, -shift, axis=0)


def m00(E):
    """int (dE/du_1)^2 delta(E - E(u)) d^3u of the cosine band: the chain's
    4 pi sqrt(1 - e^2) averaged over the square lattice's DOS."""
    lo, hi = max(-2.0, E - 1), min(2.0, E + 1)
    if lo >= hi:
        return 0.0

    def f(e):
        return (
            ellipkm1(e * e / 4)
            / np.pi
            * 4
            * np.sqrt(max(0.0, 1 - (E - e) ** 2))
        )

    pts = [0.0] if lo < 0 < hi else None
    return quad(f, lo, hi, points=pts, limit=400, epsabs=1e-13, epsrel=1e-13)[
        0
    ]


def exact_xi(E):
    # trace / 3 = M_00 by the cubic symmetry; b(E) = 0.1 + a / 2 has
    # M_b(E) = M_a(2 (E - 0.1)) / 2
    return m00(E) + 0.5 * m00(2 * (E - 0.1))


def crossing_bands(n):
    a, ga = cosine_band(n)
    b, gb = cosine_band(n, n // 2)
    b, gb = 0.1 + b / 2, gb / 2
    low = a <= b
    values = np.stack([np.where(low, a, b), np.where(low, b, a)])
    gradients = np.stack(
        [np.where(low[..., None], ga, gb), np.where(low[..., None], gb, ga)]
    )
    return BandGrid(values, gradients)


def trilinear_xi(grid, energies):
    w = band_delta_weights(grid, energies)
    num = (grid.gradients**2).sum(axis=-1) / 3
    out = np.zeros(len(energies))
    for k in range(len(energies)):
        s = slice(w.start[k], w.start[k + 1])
        i, j, l = w.node[s].T
        out[k] = np.sum(w.value[s] * num[w.band[s], i, j, l])
    return out


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def main():
    energies = np.concatenate([SMOOTH, CROSSING])
    exact = np.array([exact_xi(E) for E in energies])
    smooth = slice(0, len(SMOOTH))
    crossing = slice(len(SMOOTH), None)
    cols = {k: [] for k in ("n", "patch_out", "tri_out", "patch_in", "tri_in")}
    for n in SIZES:
        grid = crossing_bands(n)
        patch = band_velocity_dos(grid, energies).trace.total / 3 / exact - 1
        tri = trilinear_xi(grid, energies) / exact - 1
        cols["n"].append(n)
        cols["patch_out"].append(rms(patch[smooth]))
        cols["tri_out"].append(rms(tri[smooth]))
        cols["patch_in"].append(rms(patch[crossing]))
        cols["tri_in"].append(rms(tri[crossing]))
        print(n, *(f"{cols[k][-1]:.3e}" for k in list(cols)[1:]), flush=True)
    write_table(
        "el_vdos",
        cols,
        "Xi of two crossing cosine bands: RMS relative errors of the patch "
        "gradient and of the trilinear numerator, outside and inside the "
        "crossing window; math/scripts/engine/velocity_dos.py",
    )


if __name__ == "__main__":
    main()
