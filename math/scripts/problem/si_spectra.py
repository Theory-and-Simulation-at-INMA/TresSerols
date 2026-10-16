"""Si: N, g and G from TresSerols on a Γ-centred 12³ grid, and phonopy's
tetrahedron method on 12³ and on 64³ (the reference), as in
examples/phonopy_silicon_demo.py.

Writes to math/data/:
  si_spectra_W.dat      W; g and Re G from TresSerols (12³), the
                        tetrahedron method (12³) and the reference (64³);
                        Re G of the tetrahedron curves by the Hilbert
                        transform of their g
  si_spectra_omega.dat  omega; g(omega) and N(omega) from TresSerols (DOS
                        path, 12³) and g(omega) of the reference
  si_spectra_low.dat    the same as si_spectra_W.dat below the first van
                        Hove point of the TA bands, on a finer W grid
Takes several minutes (the 64³ tetrahedron DOS and the 12³ Green's path).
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
    tetrahedron_dos,
)

from tres_serols import PhononGrid, phonon_dos, phonon_greens  # noqa: E402
from tres_serols.validation import hilbert_transform_re  # noqa: E402

N = 12
REFERENCE_MESH = 64
LOW_W_MAX = 450.0


def main():
    ph = load_silicon()
    W, grad_W = sample_bands_on_grid(ph, N)
    U, V = grid_eigenvectors_and_velocity_matrices(ph, N)
    grid = PhononGrid(W, grad_W, eigenvectors=U, velocity_matrices=V)
    W_max = 1.05 * W.max()
    W_full = np.linspace(0.0, W_max, 801)
    W_low = np.linspace(0.0, LOW_W_MAX, 301)[1:]
    omega = np.linspace(0.0, np.sqrt(W_max), 801)

    t0 = time.perf_counter()
    gr = phonon_greens(
        grid,
        np.concatenate([W_full, W_low]),
        max_depth=3,
        gamma_acoustic_radius=2,
    )
    print(f"greens path: {time.perf_counter() - t0:.0f} s", file=sys.stderr)
    t0 = time.perf_counter()
    dos = phonon_dos(grid, omega, max_depth=3, gamma_acoustic_radius=2)
    print(f"DOS path: {time.perf_counter() - t0:.0f} s", file=sys.stderr)
    print(gr.plan.summary(), file=sys.stderr)

    n_full = len(W_full)
    g_ts = -gr.im_g.total / np.pi
    reg_ts = gr.re_g.total

    W_fine = np.union1d(
        np.linspace(0.0, W_max, 6000), np.linspace(0.0, LOW_W_MAX, 1000)
    )
    tetra = {}
    for key, mesh in (("t12", N), ("ref", REFERENCE_MESH)):
        t0 = time.perf_counter()
        g_fine = tetrahedron_dos(ph, mesh, W_fine)
        reg_fine = hilbert_transform_re(W_fine, g_fine)
        tetra[key] = (g_fine, reg_fine)
        print(
            f"tetrahedron {mesh}^3: {time.perf_counter() - t0:.0f} s",
            file=sys.stderr,
        )

    def on(x, key, i):
        return np.interp(x, W_fine, tetra[key][i])

    write_table(
        "si_spectra_W",
        {
            "W": W_full,
            "g_ts": g_ts[:n_full],
            "reg_ts": reg_ts[:n_full],
            "g_t12": on(W_full, "t12", 0),
            "reg_t12": on(W_full, "t12", 1),
            "g_ref": on(W_full, "ref", 0),
            "reg_ref": on(W_full, "ref", 1),
        },
        "Si, W in (rad/ps)^2, g in states per (rad/ps)^2 per cell (6 bands)\n"
        "ts: TresSerols 12^3; t12: tetrahedron 12^3; ref: tetrahedron 64^3",
    )
    write_table(
        "si_spectra_low",
        {
            "W": W_low,
            "g_ts": g_ts[n_full:],
            "reg_ts": reg_ts[n_full:],
            "g_t12": on(W_low, "t12", 0),
            "g_ref": on(W_low, "ref", 0),
        },
        "Si below the first TA van Hove point; as si_spectra_W",
    )
    g_ref_omega = 2.0 * omega * on(omega**2, "ref", 0)
    write_table(
        "si_spectra_omega",
        {
            "omega": omega,
            "g_ts": dos.dos.total,
            "N_ts": dos.N.total,
            "g_ref": g_ref_omega,
        },
        "Si, omega in rad/ps, g(omega) in states per rad/ps per cell",
    )
    print(
        f"sum rule (N at the top - 6): {dos.N.total[-1] - 6:.2e}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
