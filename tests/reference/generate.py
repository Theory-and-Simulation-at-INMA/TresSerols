"""
The reference regression data: N, g and Re G for fixed inputs.

tests/test_reference.py recomputes each case with the current
implementation, at the stored energies (each case takes them as an
argument; it builds them only when generating), and compares. The case
definitions below follow the current API; the inputs they use must stay
the same. Each case
runs both paths: N from the DOS path (for phonons at omega = sign(W)
sqrt|W|), g = -Im G / pi and Re G from the Green's-function path at the
stored W. (The tests check the paths against each other: tests/fixtures.py,
band_both, phonon_both.)

The stored tests/reference/<case>.npz hold the results of the release
they were last generated with. They change only when a change of results
is intended (a correction, a new quadrature rule): then the change is
checked first (against closed forms, an independent reference or a finer
grid, as the case allows), described in the commit that re-baselines the
data, and the files are regenerated with

    python tests/reference/generate.py [repository root] [case ...]

(the root, a directory, by default the one above tests/; the cases by
default all of them).

(git log tests/reference/ gives the history of every re-baseline).
"""

import os
import sys
import time

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
# the arguments: the repository root if the first is a directory, then the
# cases
ARGS = sys.argv[1:] if __name__ == "__main__" else []
if ARGS and os.path.isdir(ARGS[0]):
    ROOT, ARGS = os.path.abspath(ARGS[0]), ARGS[1:]
else:
    ROOT = os.path.abspath(os.path.join(OUT, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests")]

from fixtures import (  # noqa: E402
    FlexuralModel,
    band_both,
    cscl_crystal,
    make_six_band_model,
    sample_on_grid,
    tetragonal_crystal,
)

from tres_serols import (  # noqa: E402
    BandGrid,
    PhononGrid,
    phonon_dos,
    phonon_greens,
)


def sixband(Wq=None):
    """The per-band path (as for any band structure), shifted 8^3 grid."""
    W, gW = sample_on_grid(make_six_band_model(), 8, delta=0.037)
    if Wq is None:
        Wq = np.linspace(W.min() - 0.1, W.max() + 0.1, 150)
    r = band_both(BandGrid(W, gW), Wq)
    return dict(
        W_query=Wq,
        N=r.N.per_band,
        dos=r.dos.per_band,
        Re_G=r.re_g.per_band,
    )


def _auto(W, gW, U, V, Wq, **kw):
    grid = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    g = phonon_greens(grid, Wq, max_depth=3, **kw)
    d = phonon_dos(grid, np.sign(Wq) * np.sqrt(np.abs(Wq)), max_depth=3, **kw)
    return dict(
        W_query=Wq,
        N=d.N.total,
        dos=-g.im_g.total / np.pi,
        Re_G=g.re_g.total,
    )


def cscl(Wq=None):
    W, gW, U, V = cscl_crystal().grid_data(6)
    if Wq is None:
        Wq = np.linspace(-0.05, W.max() * 1.05, 60)
    return _auto(W, gW, U, V, Wq, gamma_acoustic_radius=1)


def flexural(Wq=None):
    W, gW, U, V = FlexuralModel().grid_data(12)
    if Wq is None:
        Wq = np.concatenate(
            [
                np.geomspace(1e-6, 1e-2, 20),
                np.linspace(0.02, W.max() * 1.05, 40),
            ]
        )
    return _auto(W, gW, U, V, Wq, gamma_acoustic_radius=0)


def tetragonal(Wq=None):
    W, gW, U, V = tetragonal_crystal().grid_data((8, 8, 6))
    if Wq is None:
        Wq = np.linspace(-0.05, W.max() * 1.05, 40)
    return _auto(W, gW, U, V, Wq, gamma_acoustic_radius=0)


def _phonopy_case(ph, grid, radius, W_low_max, Wq):
    from tres_serols import phonopy_grid

    g = phonopy_grid(ph, grid)
    W = g.values
    if Wq is None:
        Wq = np.concatenate(
            [
                np.geomspace(1e-4, W_low_max, 30),
                np.linspace(0.0, W.max() * 1.05, 120),
            ]
        )
    return _auto(
        W,
        g.gradients,
        g.eigenvectors,
        g.velocity_matrices,
        Wq,
        gamma_acoustic_radius=radius,
    )


def silicon(Wq=None):
    import phonopy

    data = os.path.join(ROOT, "data", "silicon")
    ph = phonopy.load(
        unitcell_filename=os.path.join(data, "POSCAR-unitcell"),
        supercell_matrix=[2, 2, 2],
        primitive_matrix="auto",
        force_sets_filename=os.path.join(data, "FORCE_SETS"),
        is_nac=False,
        log_level=0,
    )
    return _phonopy_case(ph, 12, 2, 25.0, Wq)


CASES = dict(
    sixband=sixband,
    cscl=cscl,
    flexural=flexural,
    tetragonal=tetragonal,
    silicon=silicon,
)

if __name__ == "__main__":
    for name in ARGS or CASES:
        t0 = time.perf_counter()
        path = os.path.join(OUT, f"{name}.npz")
        # a re-baseline keeps the stored energies
        Wq = np.load(path)["W_query"] if os.path.exists(path) else None
        try:
            data = CASES[name](Wq)
        except FileNotFoundError as e:
            print(f"{name}: skipped ({e})")
            continue
        np.savez_compressed(os.path.join(OUT, f"{name}.npz"), **data)
        print(f"{name}: {time.perf_counter() - t0:.0f} s")
