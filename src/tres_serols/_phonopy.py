"""A PhononGrid from a phonopy calculation (phonopy is needed only here,
and imported only when called)."""

from __future__ import annotations

import numpy as np

from ._pairs import remove_position_phases, velocity_matrices_to_periodic_gauge
from .grid import PhononGrid


def _mesh_shape(mesh) -> tuple[int, int, int]:
    """An int n means n x n x n."""
    if np.isscalar(mesh):
        return (int(mesh),) * 3
    shape = tuple(int(m) for m in mesh)
    if len(shape) != 3:
        raise ValueError("mesh must be an int or three ints")
    return shape


def _grid_qpoints(shape) -> np.ndarray:
    """(Na Nb Nc, 3) reduced coordinates of the Gamma-centred grid, C
    order."""
    axes = [np.arange(n) / n for n in shape]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


# Phonopy's group velocities, without its division by 2 omega and its zero
# below a cutoff frequency (where unstable modes lie): within a set of
# degenerate bands, the diagonal of the Cartesian velocity matrices in the
# basis that diagonalizes them along this direction, then the average over
# the rotations that leave q in place
_PERTURBATION = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)


def _site_rotations(ph, q):
    """The Cartesian rotations of reciprocal space that leave q in place,
    or None without symmetry (phonopy's choice for its group
    velocities)."""
    sym = ph.primitive_symmetry
    if sym is None:
        return None
    rec = np.linalg.inv(ph.primitive.cell)  # columns b_i
    q_bz = q - np.rint(q)
    return [
        rec @ r @ np.linalg.inv(rec)
        for r in sym.reciprocal_operations
        if np.all(np.abs(q_bz - r @ q_bz) < sym.tolerance)
    ]


def _gradients(W, V, rotations):
    """The bands' Cartesian gradients (n, 3) at one node from the
    eigenvalues W (n), the Cartesian velocity matrices V (3, n, n) and
    the node's rotations."""
    from phonopy.phonon.degeneracy import degenerate_sets

    # phonopy's grouping of degenerate bands, on its signed frequencies
    f = np.sign(W) * np.sqrt(np.abs(W)) / (2.0 * np.pi)
    grad = np.einsum("ann->na", V).real.copy()  # a view of V otherwise
    for deg in degenerate_sets(f):
        if len(deg) == 1:
            continue
        block = V[:, deg][:, :, deg]
        _, R = np.linalg.eigh(np.einsum("a,anm->nm", _PERTURBATION, block))
        grad[deg] = np.einsum("nk,anm,mk->ka", R.conj(), block, R).real
    if rotations:
        grad = sum(grad @ r.T for r in rotations) / len(rotations)
    return grad


def _nodes(ph, shape, chunk: int, modes: bool):
    """W (n, Na, Nb, Nc) and its reduced gradients (n, Na, Nb, Nc, 3) at the
    nodes, and, with modes, the eigenvectors (Na, Nb, Nc, n, n) and the
    velocity matrices U^H (dD/du_a) U (Na, Nb, Nc, 3, n, n) in the periodic
    gauge (converted chunk by chunk, which keeps the memory at the size of
    the output). W is the dynamical matrix's eigenvalue, negative for an
    unstable mode (phonopy's negative frequency), and its gradient comes
    from the same diagonalization, so W, its gradient and the velocity
    matrices agree."""
    from phonopy.harmonic.derivative_dynmat import DerivativeOfDynamicalMatrix

    scale = (2.0 * np.pi * ph.unit_conversion_factor) ** 2
    b = np.linalg.inv(ph.primitive.cell).T  # rows b_i, 2 pi-free
    positions = ph.primitive.scaled_positions
    dm = ph.dynamical_matrix
    ddm = DerivativeOfDynamicalMatrix(dm)
    q = _grid_qpoints(shape)
    n = 3 * len(ph.primitive)
    W = np.empty((len(q), n))
    grad = np.empty((len(q), n, 3))
    U = np.empty((len(q), n, n), dtype=complex)
    V = np.empty((len(q), 3, n, n), dtype=complex) if modes else None
    for k0 in range(0, len(q), chunk):
        qc = q[k0 : k0 + chunk]
        for k, qk in enumerate(qc, start=k0):
            dm.run(qk)
            W[k], U[k] = np.linalg.eigh(dm.dynamical_matrix * scale)
            ddm.run(qk)
            dD = ddm.d_dynamical_matrix * scale  # Cartesian
            Vk = np.conj(U[k].T)[None] @ dD @ U[k][None]
            grad[k] = _gradients(W[k], Vk, _site_rotations(ph, qk)) @ b.T
            if modes:
                V[k] = np.einsum("ia,anm->inm", b, Vk)
        if modes:
            s = slice(k0, k0 + len(qc))
            V[s] = velocity_matrices_to_periodic_gauge(
                V[s], W[s], U[s], positions
            )
            U[s] = remove_position_phases(U[s], qc, positions)
    W = np.moveaxis(W.reshape(*shape, n), -1, 0)
    grad = np.moveaxis(grad.reshape(*shape, n, 3), -2, 0)
    if not modes:
        return W, grad, None, None
    return W, grad, U.reshape(*shape, n, n), V.reshape(*shape, 3, n, n)


def phonopy_grid(
    ph, mesh, *, modes: bool = True, chunk: int = 4096
) -> PhononGrid:
    r"""The phonons of a phonopy calculation on a :math:`\Gamma`-centred
    grid, as a :class:`PhononGrid`: :math:`W = \omega^2` in
    (rad/ps)\ :sup:`2`, the eigenvalues of the dynamical matrix (negative
    for an unstable mode, which phonopy reports as a negative frequency
    :math:`f`: :math:`W = -(2\pi f)^2`), its gradients with respect to the
    reduced coordinates,
    and, with ``modes``, the eigenvectors and velocity matrices in the
    periodic gauge, which the joint treatments of touching bands and of the
    acoustic bands at :math:`\Gamma` need.

    Parameters
    ----------
    ph : phonopy.Phonopy
        With its force constants set (for a polar crystal, with the
        non-analytic correction if wanted).
    mesh : int or (int, int, int)
        Nodes per axis of the reciprocal lattice (an int: the same for all
        three).
    modes : bool
        Compute the eigenvectors and velocity matrices (the slower part).
    chunk : int
        q-points handed to phonopy at once (bounds the memory).
    """
    W, grad_W, U, V = _nodes(ph, _mesh_shape(mesh), chunk, modes)
    if not modes:
        return PhononGrid(W, grad_W)
    return PhononGrid(W, grad_W, eigenvectors=U, velocity_matrices=V)
