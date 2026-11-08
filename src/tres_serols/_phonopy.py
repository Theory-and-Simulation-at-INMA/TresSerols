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


def _bands(ph, shape, chunk: int):
    """W (n, Na, Nb, Nc) and its reduced gradients (n, Na, Nb, Nc, 3) at the
    nodes, from phonopy's frequencies and group velocities."""
    b = np.linalg.inv(ph.primitive.cell).T  # rows b_i, 2 pi-free
    q = _grid_qpoints(shape)
    n = 3 * len(ph.primitive)
    omega = np.empty((len(q), n))
    grad_omega = np.empty((len(q), n, 3))
    for k in range(0, len(q), chunk):
        ph.run_qpoints(q[k : k + chunk], with_group_velocities=True)
        omega[k : k + chunk] = 2.0 * np.pi * ph.qpoints.frequencies
        grad_omega[k : k + chunk] = np.einsum(
            "qna,ia->qni", 2.0 * np.pi * ph.qpoints.group_velocities, b
        )
    W = np.moveaxis((omega**2).reshape(*shape, n), -1, 0)
    grad_W = np.moveaxis(
        (2.0 * omega[..., None] * grad_omega).reshape(*shape, n, 3), -2, 0
    )
    return W, grad_W


def _modes(ph, shape, chunk: int):
    """Eigenvectors (Na, Nb, Nc, n, n) and velocity matrices U^H (dD/du_a) U
    (Na, Nb, Nc, 3, n, n) at the nodes, in reduced coordinates and W's
    units, in the periodic gauge (converted chunk by chunk, which keeps the
    memory at the size of the output)."""
    from phonopy.harmonic.derivative_dynmat import DerivativeOfDynamicalMatrix

    scale = (2.0 * np.pi * ph.unit_conversion_factor) ** 2
    b = np.linalg.inv(ph.primitive.cell).T
    positions = ph.primitive.scaled_positions
    dm = ph.dynamical_matrix
    ddm = DerivativeOfDynamicalMatrix(dm)
    q = _grid_qpoints(shape)
    n = 3 * len(ph.primitive)
    U = np.empty((len(q), n, n), dtype=complex)
    V = np.empty((len(q), 3, n, n), dtype=complex)
    for k0 in range(0, len(q), chunk):
        qc = q[k0 : k0 + chunk]
        Wc = np.empty((len(qc), n))
        Uc = U[k0 : k0 + chunk]
        Vc = V[k0 : k0 + chunk]
        for k, qk in enumerate(qc):
            dm.run(qk)
            Wc[k], Uc[k] = np.linalg.eigh(dm.dynamical_matrix * scale)
            ddm.run(qk)
            dD = np.einsum("ia,anm->inm", b, ddm.d_dynamical_matrix) * scale
            Vc[k] = np.conj(Uc[k].T)[None] @ dD @ Uc[k][None]
        Vc[...] = velocity_matrices_to_periodic_gauge(Vc, Wc, Uc, positions)
        Uc[...] = remove_position_phases(Uc, qc, positions)
    return U.reshape(*shape, n, n), V.reshape(*shape, 3, n, n)


def phonopy_grid(
    ph, mesh, *, modes: bool = True, chunk: int = 4096
) -> PhononGrid:
    r"""The phonons of a phonopy calculation on a :math:`\Gamma`-centred
    grid, as a :class:`PhononGrid`: :math:`W = \omega^2` in
    (rad/ps)\ :sup:`2` (phonopy's frequencies in THz, times
    :math:`2\pi`), its gradients with respect to the reduced coordinates,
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
    shape = _mesh_shape(mesh)
    W, grad_W = _bands(ph, shape, chunk)
    if not modes:
        return PhononGrid(W, grad_W)
    U, V = _modes(ph, shape, chunk)
    return PhononGrid(W, grad_W, eigenvectors=U, velocity_matrices=V)
