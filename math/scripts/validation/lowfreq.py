"""Data for chapter 22: the low-frequency reference of
examples/phonopy_silicon_low_frequency_demo.py against the library.

Writes math/data/lf_compare.dat: omega (rad/ps); the reference's Re G and
Im G; the relative deviations of the library's Re G and Im G (Gamma-centred
n^3 grids, pairs with exact gradients, the acoustic block at Gamma within 2
steps); the long-wavelength law A sqrt(W) for Im G / -pi.
Takes several minutes.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import REPO, load_silicon, write_table  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "examples"))
from phonopy_silicon_demo import (  # noqa: E402
    grid_eigenvectors_and_velocity_matrices,
    sample_bands_on_grid,
)
from phonopy_silicon_low_frequency_demo import (  # noqa: E402
    LowFrequencyReference,
)

from tres_serols import PhononGrid, phonon_greens  # noqa: E402


def main():
    ph = load_silicon()
    omega = np.logspace(-2, np.log10(5.0), 31)
    W = omega**2
    t0 = time.perf_counter()
    ref = LowFrequencyReference(ph, W.max())
    G = ref(W)
    print(
        f"reference: {time.perf_counter() - t0:.0f} s, A = {ref.A:.8e}, "
        f"Re G(lowest) = {G.real[0]:.9e}",
        file=sys.stderr,
    )
    cols = {
        "omega": omega,
        "reg_ref": G.real,
        "img_ref": G.imag,
        "img_law": -np.pi * ref.A * np.sqrt(W),
    }
    for n in (12, 16, 24):
        Wg, gW = sample_bands_on_grid(ph, n)
        U, V = grid_eigenvectors_and_velocity_matrices(ph, n)
        grid = PhononGrid(Wg, gW, eigenvectors=U, velocity_matrices=V)
        t0 = time.perf_counter()
        r = phonon_greens(grid, W, max_depth=3, gamma_acoustic_radius=2)
        cols[f"reg{n}"] = r.re_g.total / G.real - 1
        cols[f"img{n}"] = r.im_g.total / G.imag - 1
        print(
            f"library {n}^3: {time.perf_counter() - t0:.0f} s, max |dRe G|/|Re G| "
            f"{np.abs(cols[f'reg{n}']).max():.2e}, max |dIm G|/|Im G| "
            f"{np.abs(cols[f'img{n}']).max():.2e}",
            file=sys.stderr,
        )
    write_table(
        "lf_compare",
        cols,
        "Si: the low-frequency reference (contour integral) and the relative\n"
        "deviations of the library's Re G and Im G on n^3 grids (regN, imgN)",
    )


if __name__ == "__main__":
    main()
