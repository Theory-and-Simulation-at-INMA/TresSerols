"""phonopy_grid: a PhononGrid from phonopy's silicon example."""

import os

import numpy as np
import pytest

from tres_serols import PhononGrid, phonopy_grid

DATA = os.path.join(
    os.path.dirname(__file__), "..", "examples", "si_phonopy_data"
)


@pytest.fixture(scope="module")
def silicon():
    phonopy = pytest.importorskip("phonopy")
    return phonopy.load(
        unitcell_filename=os.path.join(DATA, "POSCAR-unitcell"),
        supercell_matrix=[2, 2, 2],
        primitive_matrix="auto",
        force_sets_filename=os.path.join(DATA, "FORCE_SETS"),
        is_nac=False,
        log_level=0,
    )


def test_bands_only(silicon):
    g = phonopy_grid(silicon, 4, modes=False)
    assert isinstance(g, PhononGrid)
    assert g.values.shape == (6, 4, 4, 4)
    assert g.gradients.shape == (6, 4, 4, 4, 3)
    assert g.eigenvectors is None and g.velocity_matrices is None
    # three acoustic bands at Gamma, at zero
    assert np.allclose(g.values[:3, 0, 0, 0], 0.0, atol=1e-6)


def test_modes(silicon):
    g = phonopy_grid(silicon, (4, 4, 2))
    n = 6
    assert g.eigenvectors.shape == (4, 4, 2, n, n)
    assert g.velocity_matrices.shape == (4, 4, 2, 3, n, n)
    U = g.eigenvectors.reshape(-1, n, n)
    V = g.velocity_matrices.reshape(-1, 3, n, n)
    W = np.moveaxis(g.values, 0, -1).reshape(-1, n)
    grad = np.moveaxis(g.gradients, 0, -2).reshape(-1, n, 3)
    # unitary eigenvectors
    eye = np.einsum("qmn,qmk->qnk", U.conj(), U)
    assert np.allclose(eye, np.eye(n), atol=1e-10)
    # the velocity matrices' diagonals are the bands' gradients, where the
    # bands are not degenerate (there they depend on the basis)
    gap = np.min(np.abs(np.diff(W, axis=1)), axis=1)
    ok = gap > 1e-3 * W.max()
    diag = np.einsum("qann->qna", V).real
    assert ok.sum() > 0
    assert np.allclose(diag[ok], grad[ok], atol=1e-6 * np.abs(grad).max())
