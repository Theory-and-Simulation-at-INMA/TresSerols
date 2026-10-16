"""
The subperiodic helpers: the reduced gradients of a line through a model
crystal's zone agree with finite differences along the line, and drive the
one-dimensional path; on graphene (when the data are there), phonopy's
Cartesian group velocities with b = inv(cell).T give the reduced gradients
of the layer, as finite differences of its frequencies do.
"""

import os

import numpy as np
import pytest

from tres_serols import (
    InvalidInput,
    PhononGrid,
    line_through_zone,
    phonon_dos,
    reduced_gradients,
    reduced_velocity_matrices,
    section_vectors,
    zone_section,
)

#: the force constants of the low-dimensional examples, in the repository
LOWDIM_DATA = os.path.join(os.path.dirname(__file__), "..", "lowdim_data")

CELL = np.array([[1.0, 0.0, 0.0], [0.3, 1.1, 0.0], [0.2, -0.1, 0.9]])
B = np.linalg.inv(CELL).T  # rows b_i, a_i . b_j = delta_ij


def model(q):
    """Two bands W(q) at Cartesian q (n, 3) and their gradients."""
    phase = 2 * np.pi * q @ CELL.T  # (n, 3)
    W = np.stack(
        [
            (1 - np.cos(phase)).sum(axis=1),
            4.0 + (1 - np.cos(phase)) @ np.array([1.0, 2.0, 0.5]),
        ]
    )
    dW = np.stack(
        [
            2 * np.pi * np.sin(phase) @ CELL,
            2 * np.pi * (np.sin(phase) * [1.0, 2.0, 0.5]) @ CELL,
        ]
    )
    return W, dW


def test_line_through_a_crystal():
    G = [1, -1, 2]
    line = line_through_zone([0, 0, 0], G, 40)
    assert line.shape == (40, 3)
    np.testing.assert_allclose(line[5], 5 / 40 * np.array(G))
    W, dW = model(line @ B)
    omega = np.sqrt(W)
    # d omega / dq (0 at Gamma, where it has no limit but 2 omega v does)
    v = np.divide(
        dW,
        2 * omega[..., None],
        out=np.zeros_like(dW),
        where=omega[..., None] > 0,
    )
    b = section_vectors([G], B)
    grad = reduced_gradients(omega, v, b)
    assert grad.shape == (2, 40, 1)
    h = 1e-6
    Wp, _ = model((line + h * np.array(G)) @ B)
    Wm, _ = model((line - h * np.array(G)) @ B)
    np.testing.assert_allclose(grad[..., 0], (Wp - Wm) / (2 * h), atol=1e-6)
    # the line's DOS: one state per band
    d = phonon_dos(PhononGrid(W, grad[..., 0]), np.array([10.0]))
    np.testing.assert_allclose(d.N.total, 2.0, rtol=1e-12)


def test_sections_and_matrices():
    nodes = zone_section([0.1, 0, 0.25], [[1, 1, 0], [0, -1, 2]], (4, 3))
    assert nodes.shape == (4, 3, 3)
    np.testing.assert_allclose(
        nodes[1, 2], [0.1, 0, 0.25] + np.array([0.25, 0.25 - 2 / 3, 4 / 3])
    )
    rng = np.random.default_rng(0)
    V = rng.normal(size=(5, 2, 3, 2, 2)) + 1j * rng.normal(
        size=(5, 2, 3, 2, 2)
    )
    b = np.array([[0.5, -1.0, 2.0], [1.0, 0.0, 0.0]])
    r = reduced_velocity_matrices(V, b)
    assert r.shape == (5, 2, 2, 2, 2)
    np.testing.assert_allclose(r, np.einsum("ac,...cij->...aij", b, V))
    with pytest.raises(InvalidInput):
        zone_section([0, 0, 0], [[1, 0, 0], [2, 0, 0]], (4, 4))
    with pytest.raises(InvalidInput):
        zone_section([0, 0, 0], [[0.5, 0, 0]], (4,))
    with pytest.raises(InvalidInput):
        reduced_gradients(np.ones(3), np.ones((3, 2)), b)


def test_graphene_group_velocities():
    pytest.importorskip("phonopy")
    from phonopy import Phonopy
    from phonopy.file_IO import parse_FORCE_CONSTANTS
    from phonopy.interface.vasp import read_vasp

    data = os.path.join(LOWDIM_DATA, "graphene")
    if not os.path.exists(os.path.join(data, "FORCE_CONSTANTS")):
        pytest.skip("no graphene data")
    ph = Phonopy(
        read_vasp(os.path.join(data, "POSCAR")),
        supercell_matrix=np.diag([9, 9, 1]),
        primitive_matrix=np.eye(3),
    )
    ph.force_constants = parse_FORCE_CONSTANTS(
        os.path.join(data, "FORCE_CONSTANTS")
    )
    # generic points (no degeneracies), reduced in-plane coordinates
    u = np.array([[0.13, 0.31], [0.27, 0.05], [0.41, 0.22]])
    q = np.column_stack([u, np.zeros(len(u))])
    ph.run_qpoints(q, with_group_velocities=True)
    omega = ph.qpoints.frequencies.T  # (n_bands, n_q), THz
    v = ph.qpoints.group_velocities.transpose(1, 0, 2)  # THz Angstrom
    b = np.linalg.inv(ph.primitive.cell).T[:2]
    grad = reduced_gradients(omega, v, b)
    h = 1e-5
    for a in range(2):
        e = np.zeros(3)
        e[a] = h
        ph.run_qpoints(np.vstack([q + e, q - e]))
        f = ph.qpoints.frequencies
        W = np.sign(f) * f**2
        fd = (W[: len(u)] - W[len(u) :]).T / (2 * h)
        np.testing.assert_allclose(grad[..., a], fd, rtol=1e-4, atol=1e-6)
