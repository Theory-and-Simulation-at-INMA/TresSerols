r"""
Crystal symmetry for degeneracy detection (see docs/symmetry.md), from
the C++ core (spglib's C API; ``tres_serols/symmetry.hpp``).

Space-group operations :math:`\{R \mid \mathbf t\}` with :math:`R` an
integer matrix acting on fractional direct coordinates:
:math:`\mathbf x' = R\mathbf x + \mathbf t`. Eigenvectors have
:math:`n = n_\text{dof} \, n_\text{atoms}` components (``dof_per_atom``
per atom), atom by atom in the cell's order, Cartesian components within
each atom (the layout of phonon codes such as phonopy).

Conventions:

- q-points are in reduced coordinates of the reciprocal lattice.
- Under :math:`\{R \mid \mathbf t\}` a Bloch wave with wavevector
  :math:`\mathbf q` goes to one with :math:`\mathbf q' = R^{-T} \mathbf q`
  (:math:`\mathbf q` as a row vector: :math:`\mathbf q' = \mathbf q R^{-1}`).
- Eigenvectors are in the *periodic* gauge
  (:math:`e(\mathbf q + \mathbf G) = e(\mathbf q)`).
- The representation matrix of :math:`\{R \mid \mathbf t\}` at
  :math:`\mathbf q` is a block permutation matrix: block
  :math:`(\sigma(a), a)` equals
  :math:`e^{-2\pi i\, \mathbf q' \cdot \mathbf L_a} R_\text{cart}`, where
  :math:`R\mathbf r_a + \mathbf t = \mathbf r_{\sigma(a)} + \mathbf L_a`
  and :math:`R_\text{cart} = A^T R A^{-T}` (:math:`A`: lattice vectors as
  rows).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _core

# CrystalSymmetry.from_cell(lattice, positions, numbers, symprec=1e-5):
# attributes lattice, positions, numbers, rotations, translations,
# permutation, lattice_shifts, rotations_cart, international, number,
# n_ops, n_atoms, identity; method representation(q, op, dof_per_atom=3)
CrystalSymmetry = _core.CrystalSymmetry


def _shape3(shape) -> tuple[int, int, int]:
    if np.isscalar(shape):
        return (int(shape),) * 3
    return tuple(int(n) for n in shape)


def little_groups_on_grid(sym: CrystalSymmetry, shape):
    r"""Little co-groups of the nodes :math:`\mathbf q = (i/N_a, j/N_b,
    k/N_c)` of the :math:`\Gamma`-centred grid of the given shape (an int N
    means :math:`N^3`).

    Returns
    -------
    unitary : (Na, Nb, Nc, n_ops) bool
        :math:`R^{-T}\mathbf q \equiv \mathbf q \pmod 1`.
    antiunitary : (Na, Nb, Nc, n_ops) bool
        :math:`R^{-T}\mathbf q \equiv -\mathbf q \pmod 1`.
    """
    return _core.little_groups_on_grid(sym, _shape3(shape))


def hermitian_commutant(unitary, antiunitary=(), tol: float = 1e-8):
    r"""Hermitian :math:`X` with :math:`M X = X M` for the unitary :math:`M`
    and :math:`M_B X^* = X M_B` for the antiunitary :math:`M_B K`: an
    orthonormal (Frobenius) basis (k, d, d); :math:`k = 1` (multiples of the
    identity) iff the operators act irreducibly."""
    return _core.hermitian_commutant(list(unitary), list(antiunitary), tol)


def invariant_decomposition(
    unitary, antiunitary=(), tol: float = 1e-8, seed: int = 0
):
    """Subspaces invariant under the operators, as (d, d_i) orthonormal
    column blocks (the eigenspaces of a generic element of the commutant); a
    single block means the action is irreducible."""
    return _core.invariant_decomposition(
        list(unitary), list(antiunitary), tol, seed
    )


def degenerate_sets(W, rtol: float = 1e-7, atol: float | None = None):
    """Runs of numerically equal values of sorted eigenvalues ``W`` (n,), as
    index arrays."""
    return _core.degenerate_sets(
        np.asarray(W, dtype=float), rtol, -1.0 if atol is None else atol
    )


def operator_matrices(
    sym: CrystalSymmetry, q, U_set, ops_unitary, ops_anti, dof_per_atom=3
):
    r"""The little-group operations restricted to the span of ``U_set``
    (n, d): unitary :math:`M(R) = U^\dagger \Gamma_{\mathbf q}(R)\, U`,
    antiunitary :math:`B = T\{R \mid \mathbf t\}`
    (:math:`R^{-T}\mathbf q = -\mathbf q`) as
    :math:`M_B = U^\dagger \Gamma_{-\mathbf q}(R)\, U^*` (the operator being
    :math:`M_B K`)."""
    q = np.asarray(q, dtype=float)
    Uh = np.conj(U_set.T)
    uni = [
        Uh @ sym.representation(q, op, dof_per_atom) @ U_set
        for op in ops_unitary
    ]
    anti = [
        Uh @ sym.representation(-q, op, dof_per_atom) @ np.conj(U_set)
        for op in ops_anti
    ]
    return uni, anti


def check_grid_symmetry(sym: CrystalSymmetry, W: np.ndarray) -> float:
    r"""Largest :math:`\lvert W(R^{-T}\mathbf q) - W(\mathbf q)\rvert`
    relative to :math:`\max\lvert W\rvert` over all nodes and operations,
    for band data ``W`` (n_bands, Na, Nb, Nc) on a :math:`\Gamma`-centred
    grid: small iff the grid is invariant under the point group and the data
    have the symmetry of the structure; inf if some operation does not map
    the grid onto itself."""
    return float(_core.check_grid_symmetry(sym, np.asarray(W, dtype=float)))


@dataclass(frozen=True)
class SymmetryContacts:
    r"""Where bands are degenerate because of symmetry, on a
    :math:`\Gamma`-centred grid.

    Attributes
    ----------
    pair_cubes : dict (n, n+1) -> (Na, Nb, Nc) bool
        Cubes containing a grid segment along which bands :math:`n` and
        :math:`n+1` form a doublet enforced by symmetry (same indices at both
        ends).
    triple_cubes : (Na, Nb, Nc) bool
        Cubes around a node with a symmetry-enforced set of three or more
        bands, or containing a segment inside which a doublet is crossed by
        another band.
    node_sets : dict dimension -> count
        Numerically degenerate sets found at the nodes, by dimension.
    n_pair_segments, n_crossing_segments : int
    accidental_nodes : int
        Degenerate sets at nodes that symmetry does not explain.
    """

    pair_cubes: dict
    triple_cubes: np.ndarray = field(repr=False)
    node_sets: dict = field(default_factory=dict)
    n_pair_segments: int = 0
    n_crossing_segments: int = 0
    accidental_nodes: int = 0
    summary_text: str = field(default="", repr=False)


def symmetry_contacts(
    sym: CrystalSymmetry,
    W: np.ndarray,
    eigenvectors: np.ndarray,
    dof_per_atom: int = 3,
    rtol: float = 1e-7,
) -> SymmetryContacts:
    r"""Symmetry-enforced degeneracies on a :math:`\Gamma`-centred grid, from
    the bands ``W`` (n_bands, Na, Nb, Nc) sorted by value at the nodes and
    the eigenvectors (Na, Nb, Nc, n, n) (columns, same order, periodic
    gauge)."""
    pairs, triple, node_sets, n_pair, n_cross, accidental, text = (
        _core.symmetry_contacts(
            sym,
            np.asarray(W, dtype=float),
            np.asarray(eigenvectors, dtype=complex),
            dof_per_atom,
            rtol,
        )
    )
    return SymmetryContacts(
        pair_cubes=dict(pairs),
        triple_cubes=triple,
        node_sets={int(d): int(c) for d, c in node_sets.items()},
        n_pair_segments=int(n_pair),
        n_crossing_segments=int(n_cross),
        accidental_nodes=int(accidental),
        summary_text=text,
    )


def dilate_cubes(mask: np.ndarray, width: int) -> np.ndarray:
    """Periodic dilation of a cube mask by ``width`` cubes in every direction
    (Chebyshev distance: face, edge and corner neighbours)."""
    return _core.dilate_cubes(np.asarray(mask, dtype=bool), int(width))


def summarize_contacts(sc: SymmetryContacts, sym: CrystalSymmetry) -> str:
    """The symmetry contacts, as text."""
    return sc.summary_text
