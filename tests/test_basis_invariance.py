"""The eigenvectors of degenerate bands are arbitrary (an eigensolver's
choice, which differs between LAPACK builds): neither the bands' gradients
(the fixed-basis rule) nor the phonon functions' results may depend on
it."""

import numpy as np
import pytest
from fixtures import cscl_crystal, degenerate_groups, node_gradients

from tres_serols import PhononGrid, phonon_dos, phonon_greens


def _rotated(W, U, V, seed):
    """U and V with the basis of every degenerate set rotated at random."""
    n = W.shape[0]
    Wn = np.moveaxis(W, 0, -1).reshape(-1, n)
    U2 = U.reshape(-1, n, n).copy()
    V2 = V.reshape(-1, 3, n, n).copy()
    rng = np.random.default_rng(seed)
    tol = 1e-9 * np.abs(W).max()
    for k in range(len(Wn)):
        for g in degenerate_groups(Wn[k], tol):
            if len(g) < 2:
                continue
            m = len(g)
            Q, _ = np.linalg.qr(
                rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
            )
            R = np.eye(n, dtype=complex)
            R[np.ix_(g, g)] = Q
            U2[k] = U2[k] @ R
            V2[k] = np.conj(R.T)[None] @ V2[k] @ R[None]
    return Wn, U2.reshape(U.shape), V2.reshape(V.shape)


@pytest.fixture(scope="module")
def cscl():
    return cscl_crystal().grid_data(6)


def test_gradients_do_not_depend_on_the_basis(cscl):
    W, gW, U, V = cscl
    n = W.shape[0]
    grad = np.moveaxis(gW, 0, -2).reshape(-1, n, 3)
    for seed in range(3):
        Wn, _, V2 = _rotated(W, U, V, seed)
        got = node_gradients(Wn, V2.reshape(-1, 3, n, n))
        # central differences of D: noise ~1e-12 in V
        assert np.abs(got - grad).max() < 1e-10 * np.abs(grad).max()


def test_results_do_not_depend_on_the_basis(cscl):
    W, gW, U, V = cscl
    # among them the energies next to van Hove points where a basis-
    # dependent input moved g and Re G by 1e-3
    Wq = np.array([0.4, 2.075, 3.593, 5.111, 5.415, 7.236])
    _, U2, V2 = _rotated(W, U, V, seed=0)
    out = []
    for u, v in ((U, V), (U2, V2)):
        grid = PhononGrid(W, gW, eigenvectors=u, velocity_matrices=v)
        g = phonon_greens(grid, Wq, max_depth=3, gamma_acoustic_radius=1)
        d = phonon_dos(grid, np.sqrt(Wq), max_depth=3, gamma_acoustic_radius=1)
        out.append((d.N.total, g.im_g.total, g.re_g.total))
    for a, b in zip(*out):
        # rounding, amplified next to the van Hove points
        assert np.abs(a - b).max() < 1e-5 * np.abs(a).max()
