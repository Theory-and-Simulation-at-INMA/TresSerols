"""phonopy_grid: a PhononGrid from phonopy's silicon example."""

import os

import numpy as np
import pytest

from tres_serols import PhononGrid, phonopy_grid

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "silicon")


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


@pytest.fixture(scope="module")
def unstable():
    """A chain of inverted springs (one atom, 2 x 1 x 1 supercell,
    translational sum rule exact): every mode away from Gamma is
    unstable, and no two bands are degenerate."""
    phonopy = pytest.importorskip("phonopy")
    from phonopy.structure.atoms import PhonopyAtoms

    cell = PhonopyAtoms(
        symbols=["Si"], cell=np.eye(3), scaled_positions=[[0, 0, 0]]
    )
    ph = phonopy.Phonopy(
        cell, supercell_matrix=np.diag([2, 1, 1]), log_level=0
    )
    K = np.diag([1.0, 2.0, 3.0])
    ph.force_constants = np.array([[-K, K], [K, -K]])
    return ph


# phonopy's own warning about the toy crystal of the fixture
@pytest.mark.filterwarnings("ignore:.*Point group symmetries")
@pytest.mark.parametrize("modes", [False, True])
@pytest.mark.parametrize("chunk", [1, 3, 4096])
def test_unstable_modes_keep_their_sign(unstable, modes, chunk):
    ph = unstable
    scale = (2.0 * np.pi * ph.unit_conversion_factor) ** 2

    def W_at(q):
        ph.dynamical_matrix.run(q)
        return np.linalg.eigvalsh(ph.dynamical_matrix.dynamical_matrix) * scale

    g = phonopy_grid(ph, (4, 2, 2), modes=modes, chunk=chunk)
    # node (1, 0, 0): q = (1/4, 0, 0), where the slope along u_1 is largest
    q = np.array([0.25, 0.0, 0.0])
    ph.run_qpoints([q])
    f = ph.qpoints.frequencies[0]
    assert np.all(f < 0)
    W = g.values[:, 1, 0, 0]
    assert np.allclose(W, -((2.0 * np.pi * f) ** 2), rtol=1e-12)
    h = 1e-5
    fd = np.stack(
        [(W_at(q + h * e) - W_at(q - h * e)) / (2 * h) for e in np.eye(3)],
        axis=-1,
    )
    grad = g.gradients[:, 1, 0, 0]
    assert np.abs(grad[:, 0]).min() > 0.1 * np.abs(W).max()
    assert np.allclose(grad, fd, atol=1e-6 * np.abs(fd).max())
    if modes:
        diag = np.einsum("ann->na", g.velocity_matrices[1, 0, 0]).real
        assert np.allclose(diag, grad, atol=1e-10 * np.abs(grad).max())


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


def zincblende(silicon, method=None):
    """Silicon's cell and force constants with Ga and As on the two sites
    and made-up Born charges, with phonopy's non-analytic correction (its
    default method, or the one named)."""
    phonopy = pytest.importorskip("phonopy")
    from phonopy.structure.atoms import PhonopyAtoms

    unit = silicon.unitcell
    # the sublattice of each atom: displaced from the first by a lattice
    # vector of the fcc lattice (halves of the cubic cell's), or not
    d = np.mod(unit.scaled_positions - unit.scaled_positions[0], 0.5)
    second = np.any(np.minimum(d, 0.5 - d) > 1e-6, axis=1)
    cell = PhonopyAtoms(
        symbols=["As" if s else "Ga" for s in second],
        cell=unit.cell,
        scaled_positions=unit.scaled_positions,
    )
    ph = phonopy.Phonopy(
        cell,
        supercell_matrix=np.diag([2, 2, 2]),
        primitive_matrix="P",
        log_level=0,
    )
    ph.force_constants = silicon.force_constants
    born = 2.0 * np.eye(3)
    nac = {
        "born": np.array([born, -born]),
        "dielectric": 12.0 * np.eye(3),
        "factor": 14.399652,  # e^2 / (4 pi eps_0), eV A
    }
    if method is not None:
        nac["method"] = method
    ph.nac_params = nac
    return ph


def test_non_analytic_correction(silicon):
    # with a non-analytic correction, phonopy's dynamical matrix breaks the
    # site symmetry slightly; the gradients of every group of degenerate
    # bands still add up to the trace of the velocity matrices over the
    # group, which the joint treatment of touching bands checks
    from tres_serols import phonon_dos

    g = phonopy_grid(zincblende(silicon), 6)
    n = g.values.shape[0]
    W = np.moveaxis(g.values, 0, -1).reshape(-1, n)
    grad = np.moveaxis(g.gradients, 0, -2).reshape(-1, n, 3)
    V = g.velocity_matrices.reshape(-1, 3, n, n)
    tol = 1e-8 * np.abs(W).max()
    worst = 0.0
    for w, dw, v in zip(W, grad, V):
        start = 0
        for b in range(1, n + 1):
            if b == n or w[b] - w[b - 1] > tol:
                group = slice(start, b)
                trace = np.einsum("ann->a", v[:, group, group]).real
                worst = max(worst, np.abs(dw[group].sum(axis=0) - trace).max())
                start = b
    assert worst <= 1e-10 * np.abs(grad).max()
    d = phonon_dos(g, np.linspace(0.5, 60.0, 20))
    assert d.sum_rule_error() < 0.1


@pytest.mark.parametrize("method", [None, "wang"])
def test_nodes_at_their_image_nearest_gamma(silicon, method):
    # phonopy's non-analytic corrections are not periodic in q (Wang's far
    # from it): every node takes its image nearest Gamma, as phonopy's own
    # meshes do, so that the grid matches phonopy's mesh and W(-q) = W(q)
    # holds across Gamma
    ph = zincblende(silicon, method)
    n = 6
    g = phonopy_grid(ph, n, modes=False)
    ph.run_mesh(
        [n] * 3,
        is_gamma_center=True,
        is_mesh_symmetry=False,
        with_eigenvectors=False,
    )
    f = ph.mesh.frequencies
    W = np.sign(f) * (2.0 * np.pi * f) ** 2  # THz to (rad/ps)^2
    node = tuple(np.mod(ph.mesh.grid_address, n).T)
    scale = np.abs(W).max()
    assert np.allclose(
        g.values[(slice(None),) + node], W.T, rtol=0, atol=1e-10 * scale
    )
    minus = tuple(np.mod(-np.array(node), n))
    assert np.allclose(
        g.values[(slice(None),) + node],
        g.values[(slice(None),) + minus],
        rtol=0,
        atol=1e-10 * scale,
    )


def test_dos_ignores_a_rotation_of_the_eigenvectors(silicon):
    # one Cartesian rotation of every node's eigenvectors (every atom
    # alike) leaves the overlaps between nodes, hence the DOS, as they
    # are; only rounding changes, which must not move the result. On 8^3,
    # silicon's transverse acoustic pair is degenerate along cube edges
    # and diagonals of cube faces, where its frame, its certification and
    # its choice of axis used to follow rounding (by up to 6e-4).
    from scipy.spatial.transform import Rotation

    from tres_serols import phonon_dos

    g = phonopy_grid(silicon, 8)
    omega = np.linspace(0.5, 105.0, 41)
    want = phonon_dos(g, omega).dos.total
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    for R in (
        np.eye(3)[[1, 2, 0]],
        Rotation.from_rotvec(1e-10 * axis).as_matrix(),
        Rotation.from_rotvec(0.3 * axis).as_matrix(),
    ):
        U = np.einsum("ab,...bn->...an", np.kron(np.eye(2), R), g.eigenvectors)
        rotated = PhononGrid(
            g.values,
            g.gradients,
            eigenvectors=U,
            velocity_matrices=g.velocity_matrices,
        )
        got = phonon_dos(rotated, omega).dos.total
        assert np.abs(got - want).max() < 1e-12 * want.max()
