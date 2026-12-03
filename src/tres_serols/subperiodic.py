r"""
Subperiodic systems and sections of a three-dimensional zone, for the one-
and two-dimensional grids.

A layer, a wire or a tube has its atoms in three dimensions but a
reciprocal lattice of one or two vectors :math:`\mathbf b_a` (the rows of
``b``, (d, 3)); a section of a crystal's zone (a line or a plane at fixed
transverse wave vector) has the integer combinations :math:`\mathbf G_a` of
the crystal's reciprocal vectors that make it periodic. The grids take
derivatives with respect to the reduced coordinates :math:`u_a` of
:math:`\mathbf q = \mathbf q_0 + \sum_a u_a \mathbf b_a`; codes give
Cartesian group velocities and velocity matrices. These helpers convert
them and lay out the nodes of a section.

``b`` must be in the units of the wave vector the derivatives are taken
with respect to. Phonopy's group velocities (THz Å) are derivatives with
respect to :math:`\mathbf q` in 1/Å without the factor :math:`2\pi`: ``b``
is then the rows of ``np.linalg.inv(cell).T``, ``cell`` the lattice
vectors as rows.

>>> b = np.linalg.inv(cell).T[:2]          # a layer's in-plane vectors
>>> dW = reduced_gradients(f, v, b)        # f in THz, v in THz Å
>>> grid = PhononGrid(np.sign(f) * f**2, dW, eigenvectors=U,
...                   velocity_matrices=reduced_velocity_matrices(Vq, b))

(phonopy's frequencies f, without the factor 2 pi: W is then in THz²;
``omega`` in the functions below is any frequency, f or omega).

and, for a line through a crystal's zone,

>>> line = line_through_zone([0, 0, 0], [0, 0, 1], 48)  # Gamma to Gamma
>>> q = line @ B                                        # Cartesian
>>> dW = reduced_gradients(omega, v, section_vectors([[0, 0, 1]], B))
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import _core
from .exceptions import InvalidInput


def _vectors(b) -> np.ndarray:
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    if b.ndim != 2 or b.shape[1] != 3 or not 1 <= b.shape[0] <= 3:
        raise InvalidInput(f"b must have shape (d, 3), d <= 3, not {b.shape}")
    return b


def reduced_gradients(omega, v, b) -> np.ndarray:
    r""":math:`\partial W/\partial u_a = 2 \lvert\omega\rvert\, \mathbf v
    \cdot \mathbf b_a` for :math:`W = \omega \lvert\omega\rvert` (negative
    :math:`\omega` for imaginary modes): ``omega`` of any shape, ``v`` the
    Cartesian group velocities with one more axis of 3, ``b`` (d, 3).
    Returns ``omega.shape + (d,)``, the ``gradients`` of a
    :class:`~tres_serols.PhononGrid` when ``omega`` is (n_bands, Na[, Nb])."""
    omega = np.asarray(omega, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    b = _vectors(b)
    if v.shape != omega.shape + (3,):
        raise InvalidInput(
            f"v must have shape {omega.shape + (3,)}, not {v.shape}"
        )
    out = _core.reduced_gradients(omega.reshape(-1), v.reshape(-1, 3), b)
    return out.reshape(omega.shape + (b.shape[0],))


def reduced_velocity_matrices(velocity_matrices, b) -> np.ndarray:
    r""":math:`U^\dagger (\partial D/\partial u_a) U = \sum_c b_{ac}\,
    U^\dagger (\partial D/\partial q_c) U`: ``velocity_matrices`` (..., 3,
    n, n) Cartesian, ``b`` (d, 3); returns (..., d, n, n), the
    ``velocity_matrices`` of a :class:`~tres_serols.PhononGrid`."""
    V = np.asarray(velocity_matrices, dtype=np.complex128)
    b = _vectors(b)
    if V.ndim < 3 or V.shape[-3] != 3 or V.shape[-1] != V.shape[-2]:
        raise InvalidInput(
            f"velocity_matrices must have shape (..., 3, n, n), not {V.shape}"
        )
    n = V.shape[-1]
    out = _core.reduced_velocity_matrices(V.reshape(-1, 3, n, n), b)
    return out.reshape(V.shape[:-3] + (b.shape[0], n, n))


def zone_section(q0, G, shape: Sequence[int]) -> np.ndarray:
    r"""The nodes of a section of a crystal's zone, in its reduced
    coordinates: :math:`\mathbf q_0 + \sum_a (i_a / n_a) \mathbf G_a` for the
    linearly independent integer vectors ``G`` (d, 3) (the section's period)
    and the grid ``shape`` (d sizes). Returns ``shape + (3,)``, node
    :math:`(i_1, \ldots, i_d)` at that index, as the grids' nodes; node 0 is
    :math:`\mathbf q_0`, so :math:`\Gamma` is a node (offset 0) when
    :math:`\mathbf q_0 = 0`."""
    G = np.atleast_2d(np.asarray(G))
    if not np.issubdtype(G.dtype, np.integer) and not np.array_equal(
        G, np.round(G)
    ):
        raise InvalidInput("the section's vectors G must be integer")
    shape = tuple(int(s) for s in np.atleast_1d(shape))
    out = _core.zone_section(
        tuple(float(x) for x in np.asarray(q0, dtype=np.float64).reshape(3)),
        [tuple(int(x) for x in g) for g in G],
        list(shape),
    )
    return out.reshape(shape + (3,))


def line_through_zone(q0, G, n: int) -> np.ndarray:
    r"""The n nodes :math:`\mathbf q_0 + (i/n) \mathbf G` of a line through
    a crystal's zone (reduced coordinates, (n, 3)): the one-dimensional
    problem at fixed transverse wave vector, as almaBTE's. ``G`` is an
    integer vector, the line's period."""
    return zone_section(q0, [G], (n,))


def layer_mirror(cell, positions, numbers, tol: float = 1e-5) -> np.ndarray:
    r"""The horizontal mirror :math:`\sigma_h` of a layer, as the
    ``mirror`` of a two-dimensional :class:`~tres_serols.PhononGrid`: its
    representation on the modes, (3 n_atoms, 3 n_atoms), atom by atom with
    Cartesian x, y, z within each - the permutation of the atoms the mirror
    swaps, times diag(1, 1, -1).

    ``cell`` has the lattice vectors as rows, the first two in the xy plane
    and the third along z (the layer's normal); ``positions`` are the atoms'
    reduced coordinates as the eigenvectors' gauge uses them (phonopy's, in
    [0, 1)), ``numbers`` their species. The mirror plane is found among the
    mid-planes of pairs of atoms. Raises InvalidInput if the cell is not so
    oriented or no horizontal mirror maps the layer onto itself with each
    atom's in-plane coordinates unchanged."""
    cell = np.asarray(cell, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    numbers = np.asarray(numbers)
    n = len(pos)
    if (
        cell.shape != (3, 3)
        or pos.shape != (n, 3)
        or numbers.shape != (n,)
        or n == 0
    ):
        raise InvalidInput("cell (3, 3), positions (n, 3), numbers (n,)")
    scale = np.abs(cell).max()
    if (
        np.abs(cell[:2, 2]).max() > tol * scale
        or np.abs(cell[2, :2]).max() > tol * scale
    ):
        raise InvalidInput(
            "the layer's cell must have a1 and a2 in the xy plane and a3 "
            "along z: rotate it first"
        )
    for k in range(n):
        if numbers[k] != numbers[0]:
            continue
        z0 = 0.5 * (pos[0, 2] + pos[k, 2])
        for plane in (z0, z0 + 0.5):
            image = np.mod(2 * plane - pos[:, 2], 1.0)
            perm = []
            for a in range(n):
                dz = np.abs(image[a] - pos[:, 2])
                dz = np.minimum(dz, 1.0 - dz)
                match = np.nonzero(
                    (numbers == numbers[a])
                    & (np.abs(pos[:, :2] - pos[a, :2]).max(axis=1) < tol)
                    & (dz < tol)
                )[0]
                if len(match) != 1:
                    break
                perm.append(match[0])
            if len(perm) == n and len(set(perm)) == n:
                M = np.zeros((3 * n, 3 * n))
                for a, b in enumerate(perm):
                    M[3 * b : 3 * b + 3, 3 * a : 3 * a + 3] = np.diag(
                        [1.0, 1.0, -1.0]
                    )
                return M
    raise InvalidInput("no horizontal mirror maps the layer onto itself")


def section_vectors(G, B) -> np.ndarray:
    r"""The section's Cartesian reciprocal vectors :math:`\mathbf G_a =
    \sum_i G_{ai} \mathbf B_i` ((d, 3)) from the crystal's reciprocal
    vectors ``B`` (3, 3) as rows: the ``b`` of :func:`reduced_gradients`
    for the section."""
    G = np.atleast_2d(np.asarray(G))
    return _core.section_vectors(
        [tuple(int(x) for x in g) for g in G],
        np.asarray(B, dtype=np.float64),
    )
