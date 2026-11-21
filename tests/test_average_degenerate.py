"""average_degenerate: with it, the projected paths do not depend on the
basis an eigensolver chose within the degenerate subspaces at the nodes
(silicon, phonopy's example, on 6^3, with its pairs: up to the groups
that straddle two pairs); the option on by default, its tolerance
checked."""

import os

import numpy as np
import pytest

from tres_serols import (
    InvalidInput,
    PhononGrid,
    phonon_greens_matrix,
    phonon_pdos,
    phonopy_grid,
)

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "silicon")


@pytest.fixture(scope="module")
def silicon():
    phonopy = pytest.importorskip("phonopy")
    ph = phonopy.load(
        unitcell_filename=os.path.join(DATA, "POSCAR-unitcell"),
        supercell_matrix=[2, 2, 2],
        primitive_matrix="auto",
        force_sets_filename=os.path.join(DATA, "FORCE_SETS"),
        is_nac=False,
        log_level=0,
    )
    return phonopy_grid(ph, 6)


def turned(grid, seed=3):
    """The grid with the eigenvectors of every degenerate group (W within
    1e-8 of the largest |W|) turned by a random unitary, the velocity
    matrices with them; the gradients kept."""
    rng = np.random.default_rng(seed)
    W = grid.values
    U = grid.eigenvectors.copy()
    V = grid.velocity_matrices.copy()
    tol = 1e-8 * np.abs(W).max()
    n = W.shape[0]
    for idx in np.ndindex(W.shape[1:]):
        w = W[(slice(None),) + idx]
        Q = np.eye(n, dtype=complex)
        b0 = 0
        while b0 < n:
            b1 = b0 + 1
            while b1 < n and abs(w[b1] - w[b1 - 1]) <= tol:
                b1 += 1
            d = b1 - b0
            if d > 1:
                A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
                Q[b0:b1, b0:b1] = np.linalg.qr(A)[0]
            b0 = b1
        U[idx] = U[idx] @ Q
        V[idx] = Q.conj().T @ V[idx] @ Q
    return PhononGrid(
        W,
        grid.gradients,
        eigenvectors=U,
        velocity_matrices=V,
        offset=grid.offset,
    )


def change(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(a).max()


def test_basis_independent_with_the_option(silicon):
    # With the pairs off, every band but the acoustic block at Gamma is
    # integrated alone: without the option a turn moves the one-cell
    # matrices by 3-25 %, with it by rounding.
    t = turned(silicon)
    W = np.linspace(0.05, 1.0, 6) * silicon.values.max()
    omega = np.sqrt(W)
    kw = dict(max_depth=3, allowed_pairs=())
    off_a = phonon_greens_matrix(silicon, W, average_degenerate=False, **kw)
    off_b = phonon_greens_matrix(t, W, average_degenerate=False, **kw)
    on_a = phonon_greens_matrix(silicon, W, average_degenerate=True, **kw)
    on_b = phonon_greens_matrix(t, W, average_degenerate=True, **kw)
    for part in ("delta", "pv"):
        off = change(getattr(off_a, part), getattr(off_b, part))
        on = change(getattr(on_a, part), getattr(on_b, part))
        assert off > 1e-2, part
        assert on < 1e-12, (part, on, off)
    # the group's sum, hence the trace, is kept
    np.testing.assert_allclose(
        np.trace(on_a.delta, axis1=1, axis2=2),
        np.trace(off_a.delta, axis1=1, axis2=2),
        rtol=1e-12,
        atol=1e-14,
    )
    p_off = change(
        phonon_pdos(silicon, omega, average_degenerate=False, **kw).pdos,
        phonon_pdos(t, omega, average_degenerate=False, **kw).pdos,
    )
    p_on = change(
        phonon_pdos(silicon, omega, average_degenerate=True, **kw).pdos,
        phonon_pdos(t, omega, average_degenerate=True, **kw).pdos,
    )
    assert p_off > 1e-3, p_off
    assert p_on < 1e-12, (p_on, p_off)


def test_pairs_keep_a_basis_dependence(silicon):
    # With the pairs on, what remains comes from the 12 nodes where bands
    # 3 and 4 are degenerate, a group that straddles the jointly treated
    # pairs (2, 3) and (4, 5) (docs/guide/phonons.md, "Degenerate nodes"),
    # and its size depends on the bases (here and on the CI's machines,
    # 1.1e-3 to 1.4e-2 of the change without the option).
    t = turned(silicon)
    W = np.linspace(0.05, 1.0, 6) * silicon.values.max()
    kw = dict(max_depth=3)
    off_a = phonon_greens_matrix(silicon, W, average_degenerate=False, **kw)
    off_b = phonon_greens_matrix(t, W, average_degenerate=False, **kw)
    on_a = phonon_greens_matrix(silicon, W, average_degenerate=True, **kw)
    on_b = phonon_greens_matrix(t, W, average_degenerate=True, **kw)
    for part in ("delta", "pv"):
        off = change(getattr(off_a, part), getattr(off_b, part))
        on = change(getattr(on_a, part), getattr(on_b, part))
        assert off > 1e-3, part
        assert on < 1e-1 * off, (part, on, off)
    # the group's sum, hence the trace, is kept
    np.testing.assert_allclose(
        np.trace(on_a.delta, axis1=1, axis2=2),
        np.trace(off_a.delta, axis1=1, axis2=2),
        rtol=1e-12,
        atol=1e-14,
    )


def test_on_by_default_and_checked(silicon):
    W = np.array([0.5]) * silicon.values.max()
    a = phonon_greens_matrix(silicon, W, max_depth=2)
    b = phonon_greens_matrix(silicon, W, max_depth=2, average_degenerate=True)
    np.testing.assert_array_equal(a.delta, b.delta)
    with pytest.raises(InvalidInput, match="degenerate_tolerance"):
        phonon_greens_matrix(
            silicon,
            W,
            max_depth=2,
            average_degenerate=True,
            degenerate_tolerance=-1.0,
        )
