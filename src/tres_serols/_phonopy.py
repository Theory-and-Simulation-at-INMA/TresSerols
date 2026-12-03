"""A PhononGrid from a phonopy calculation (phonopy is needed only here,
and imported only when called)."""

from __future__ import annotations

import numpy as np

from ._degeneracy import band_gradients
from ._pairs import remove_position_phases, velocity_matrices_to_periodic_gauge
from .exceptions import InvalidInput
from .grid import PhononGrid


def _mesh_shape(mesh) -> tuple[int, int, int]:
    """An int n means n x n x n."""
    if np.isscalar(mesh):
        return (int(mesh),) * 3
    shape = tuple(int(m) for m in mesh)
    if len(shape) != 3:
        raise InvalidInput("mesh must be an int or three ints")
    return shape


def _grid_qpoints(shape) -> np.ndarray:
    """(Na Nb Nc, 3) reduced coordinates of the Gamma-centered grid, C
    order."""
    axes = [np.arange(n) / n for n in shape]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _nearest_images(q, b) -> np.ndarray:
    """Each q (reduced coordinates) moved by a reciprocal lattice vector to
    its image nearest Gamma (Cartesian length, rows b_i of b the reciprocal
    basis), as phonopy takes its meshes' points: its non-analytic
    corrections are not periodic in q. Of equally near images, the one with
    each coordinate in [-1/2, 1/2) comes first."""
    q = q - np.floor(q + 0.5)
    shifts = np.array(
        [(0, 0, 0)] + [s for s in np.ndindex(3, 3, 3) if s != (1, 1, 1)]
    )
    shifts[1:] -= 1
    d2 = np.sum(((q[:, None, :] - shifts[None]) @ b) ** 2, axis=-1)
    best = np.argmin(d2, axis=1)
    # within rounding of the first image's length, keep it
    keep = d2[np.arange(len(q)), best] >= d2[:, 0] * (1.0 - 1e-12)
    best[keep] = 0
    return q - shifts[best]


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


def _degenerate_groups(W, tol):
    """The runs of consecutive bands (W sorted) within tol of each other,
    singletons included."""
    groups, start = [], 0
    for b in range(1, len(W) + 1):
        if b == len(W) or W[b] - W[b - 1] > tol:
            groups.append(list(range(start, b)))
            start = b
    return groups


def _gradients(W, V, rotations):
    """The bands' Cartesian gradients (n, 3) at one node from the
    eigenvalues W (n), the Cartesian velocity matrices V (3, n, n) and the
    node's rotations. Bands within 1e-8 of the node's largest |W| of each
    other are a degenerate group, never looser than the library's grouping
    (1e-8 of the grid's largest |W|): within a group the basis is the one
    fixed along (1, 2, 3) (Cartesian). The gradients are then averaged over
    the rotations that leave q in place, as phonopy symmetrizes its group
    velocities, but only within each group: a group's sum stays the trace
    of V over it, as the library requires, also where the data break the
    symmetry slightly (a non-analytic correction does, by ~1e-5)."""
    groups = _degenerate_groups(W, 1e-8 * np.abs(W).max())
    grad = band_gradients(V, groups)
    if rotations:
        avg = sum(grad @ r.T for r in rotations) / len(rotations)
        for g in groups:
            avg[g] += (grad[g].sum(axis=0) - avg[g].sum(axis=0)) / len(g)
        grad = avg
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
    q = _nearest_images(_grid_qpoints(shape), b)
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
    r"""The phonons of a phonopy calculation on a :math:`\Gamma`-centered
    grid, as a :class:`PhononGrid`: :math:`W = \omega^2` in
    (rad/ps)\ :sup:`2`, the eigenvalues of the dynamical matrix (negative
    for an unstable mode, which phonopy reports as a negative frequency
    :math:`f`: :math:`W = -(2\pi f)^2`), its gradients with respect to the
    reduced coordinates,
    and, with ``modes``, the eigenvectors and velocity matrices in the
    periodic gauge, which the joint treatments of touching bands and of the
    acoustic bands at :math:`\Gamma` need.

    Each node is evaluated at its image nearest :math:`\Gamma`, as phonopy
    takes the points of its own meshes: its non-analytic corrections are
    not periodic in :math:`\mathbf{q}` (that of Wang et al., J. Phys.:
    Condens. Matter 22, 202201 (2010), far from it), so the image
    matters.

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
