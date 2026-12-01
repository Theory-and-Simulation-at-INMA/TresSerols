r"""
Joint treatment of *touching* band pairs through their effective 2×2 block,
from grid data only.

Two bands that are degenerate along lines or surfaces of the Brillouin zone
(e.g. the two transverse-acoustic branches of a cubic crystal) are
individually non-smooth there: the lower one has a conical kink wherever
they meet, which the tricubic patch behind :func:`~tres_serols.band_dos` /
:func:`~tres_serols.band_greens` cannot represent, and no relabelling of the
bands removes a cone. This module instead interpolates the pair's
*effective Hamiltonian* in a smooth frame :math:`F` of its invariant
subspace,

.. math::

    H_\text{eff} = F^\dagger D F
    = \frac{S}{2}\,\one + \frac12\,\mathbf v \cdot \boldsymbol\sigma,

with :math:`\boldsymbol\sigma` the Pauli matrices. :math:`S` (the trace) and
the three components of :math:`\mathbf v` are smooth wherever the pair is
isolated from the other bands -- including where the two bands touch, which
is just :math:`\mathbf v = 0` -- and the bands are recovered as
:math:`W_\mp = (S \mp \lvert\mathbf v\rvert)/2` with no loss of conditioning
(:math:`\lvert\mathbf v\rvert` is 1-Lipschitz in :math:`\mathbf v`). The
integrals are rewritten in terms of

.. math::

    P = \det(W - H_\text{eff}) = W^2 - S W
    + \frac{S^2 - \lvert\mathbf v\rvert^2}{4}

as

.. math::

    \re G_\text{pair} = \PV \int \frac{2W - S}{P} \, d^3k, \qquad
    g_\text{pair} = \int \delta(P) \left\lvert\frac{\partial P}{\partial W}
    \right\rvert d^3k.

Only data on the grid is used: the bands :math:`W` and their gradients (as
for the per-band path) plus the eigenvectors at the grid nodes. Each cube
gets its own frame -- the one closest to the pair's eigenvectors at the
cube's reference corner -- in which :math:`\mathbf v` is computed over the
nodes the cube's patch depends on; its gradients come from finite
differences over those nodes (:math:`S`'s gradient is exact:
:math:`\nabla W_i + \nabla W_j`). The article (touching pairs) gives the
derivation and exactly what is interpolated. Only the pair's total is
available: the two bands are never separated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _core
from .grid import BandGrid


def pauli_components(H: np.ndarray):
    r"""Split Hermitian 2×2 matrices into :math:`S = \Tr H` and
    :math:`\mathbf v`, with
    :math:`H = \frac{S}{2}\,\one + \frac12 (v_x \sigma_x + v_y \sigma_y
    + v_z \sigma_z)`.

    Parameters
    ----------
    H : ndarray, shape (..., 2, 2)

    Returns
    -------
    S : ndarray, shape (...)
    v : ndarray, shape (..., 3)
    """
    S = np.real(H[..., 0, 0] + H[..., 1, 1])
    v = np.stack(
        [
            2.0 * np.real(H[..., 0, 1]),
            -2.0 * np.imag(H[..., 0, 1]),
            np.real(H[..., 0, 0] - H[..., 1, 1]),
        ],
        axis=-1,
    )
    return S, v


@dataclass(frozen=True)
class PairGridData:
    r"""Grid data of one band pair.

    Attributes
    ----------
    pair : (int, int)
        Band indices, in ascending order of :math:`W` at each node.
    W : (2, N, N, N)
    grad_W : (2, N, N, N, 3)
        Reduced-coordinate gradients, as in :class:`~tres_serols.BandGrid`.
    U : (Na, Nb, Nc, n, 2) complex
        The pair's eigenvectors at each node (columns). Any orthonormal
        basis of the pair's subspace will do: where the two bands are
        degenerate, which one is which does not matter. They must be in a
        gauge that is periodic in reduced coordinates -- the eigenvectors at
        :math:`\mathbf q` and :math:`\mathbf q + \mathbf G` must span the
        same subspace -- because a cube's stencil wraps around the cell.
        Codes whose dynamical matrix carries atomic-position phases (e.g.
        phonopy) give eigenvectors :math:`e(\mathbf q)` with
        :math:`e(\mathbf q + \mathbf G) = \diag(e^{-2\pi i \mathbf G \cdot
        \mathbf r_a})\, e(\mathbf q)`; multiply by
        :math:`\diag(e^{2\pi i \mathbf q \cdot \mathbf r_a})` first (see
        :func:`remove_position_phases`).
        :func:`pair_patches` warns when the eigenvectors do not look
        periodic.

    Optional, for exact gradients of the block (see :func:`pair_patches`):

    V_pp : (Na, Nb, Nc, 3, 2, 2) complex
        Velocity matrix elements within the pair,
        :math:`U^\dagger (\partial D/\partial u_a) U`, with :math:`U` the
        pair's eigenvectors. Nothing involving other bands is needed.

    Always present:

    W_rest : (Na, Nb, Nc, n - 2)
        The other bands' eigenvalues (used to check that the pair is
        isolated, see :func:`pair_patches`).
    """

    pair: tuple[int, int]
    W: np.ndarray
    grad_W: np.ndarray
    U: np.ndarray = field(repr=False)
    V_pp: np.ndarray | None = field(default=None, repr=False)
    W_rest: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def from_band_data(
        cls,
        data: BandGrid,
        eigenvectors: np.ndarray,
        pair: tuple[int, int],
        velocity_matrices: np.ndarray | None = None,
        check_tol: float = 1e-6,
    ) -> "PairGridData":
        r"""Extract a pair from all-band data.

        Parameters
        ----------
        data : BandGrid
        eigenvectors : ndarray, shape (Na, Nb, Nc, n, n)
            Eigenvectors of the dynamical matrix at the grid nodes, as
            columns in the same (ascending-W) order as ``data.values``
            (``numpy.linalg.eigh`` convention), in a periodic gauge.
        pair : (int, int)
        velocity_matrices : ndarray, shape (Na, Nb, Nc, 3, n, n), optional
            :math:`U^\dagger (\partial D/\partial u_a) U` at the grid nodes:
            the dynamical matrix's derivatives with respect to the *reduced*
            coordinates, in the eigenbasis given by ``eigenvectors`` and in
            the same (periodic) gauge (see
            :func:`velocity_matrices_to_periodic_gauge`). Only the pair's
            own 2×2 block is read (its diagonal is :math:`\nabla W`, its
            off-diagonal element is what makes the block's gradient exact);
            elements involving other bands are never used and may be
            missing (e.g. zero or NaN).
        check_tol : float
            The trace of the pair's block must equal the sum of its bands'
            gradients (grad_W) at every node to this relative tolerance (a
            guard against mismatched units, coordinates or band order).
        """
        eigenvectors = np.asarray(eigenvectors)
        shape = data.shape
        if eigenvectors.shape[:3] != shape or eigenvectors.ndim != 5:
            raise ValueError(
                f"eigenvectors must have shape (Na, Nb, Nc, n, n) with (Na, Nb, Nc) = {shape}; "
                f"got {eigenvectors.shape}"
            )
        i, j = pair
        n = eigenvectors.shape[-1]
        rest = [k for k in range(n) if k not in (i, j)]
        kw = dict(W_rest=np.moveaxis(data.values[rest], 0, -1))
        if velocity_matrices is not None:
            kw.update(
                V_pp=block_velocity_matrices(
                    velocity_matrices, data, (i, j), check_tol
                )
            )
        return cls(
            pair=(i, j),
            W=data.values[[i, j]],
            grad_W=data.gradients[[i, j]],
            U=eigenvectors[..., [i, j]],
            **kw,
        )

    @property
    def grid_shape(self) -> tuple:
        """(Na, Nb, Nc)."""
        return tuple(int(n) for n in self.W.shape[1:])

    @property
    def spacings(self) -> np.ndarray:
        r""":math:`(1/N_a, 1/N_b, 1/N_c)`."""
        return 1.0 / np.array(self.grid_shape, dtype=float)

    @property
    def has_velocity_matrices(self) -> bool:
        """Whether the pair's velocity matrices are present."""
        return self.V_pp is not None


def block_velocity_matrices(
    velocity_matrices: np.ndarray,
    data: BandGrid,
    bands,
    check_tol: float = 1e-6,
    max_bad_fraction: float = 0.01,
) -> np.ndarray:
    r"""The block of the given bands, (Na, Nb, Nc, 3, M, M), from velocity
    matrices :math:`U^\dagger (\partial D/\partial u_a) U` given either in
    full (Na, Nb, Nc, 3, n, n) --
    of which only this block is read -- or already as the block. Checks that
    its trace is the sum of the bands' gradients (the diagonal alone is not
    basis independent where the bands are degenerate). The check targets
    systematic errors (units, Cartesian instead of reduced coordinates, band
    order), which show at essentially every node: it fails if more than
    ``max_bad_fraction`` of the nodes where the block is isolated mismatch.
    A few mismatching nodes are expected where a block's band is nearly
    degenerate with an outside one, within the tolerance the gradients'
    source uses to lump degenerate bands (phonopy's group velocities)."""
    Vm = np.asarray(velocity_matrices)
    shape, n, bands = data.shape, data.n_bands, list(bands)
    M = len(bands)
    if Vm.shape == shape + (3, n, n):
        Vm = Vm[..., bands, :][..., bands]
    elif Vm.shape != shape + (3, M, M):
        raise ValueError(
            f"velocity_matrices must have shape {shape + (3, n, n)} (or the block's, "
            f"{shape + (3, M, M)}); got {Vm.shape}"
        )
    trace = np.real(np.einsum("uvwakk->uvwa", Vm))
    scale = np.abs(data.gradients[bands]).max()
    # only where the block is isolated: where one of its bands is degenerate
    # with an outside band the block itself is not defined
    rest = [k for k in range(n) if k not in bands]
    isolated = np.ones(shape, dtype=bool)
    if rest:
        gap = np.abs(
            data.values[bands][:, None] - data.values[rest][None, :]
        ).min(axis=(0, 1))
        isolated = gap > 1e-8 * max(
            np.abs(data.values).max(), np.finfo(float).tiny
        )
    mismatch = np.abs(trace - data.gradients[bands].sum(axis=0)).max(axis=-1)
    bad = mismatch[isolated] > check_tol * max(scale, np.finfo(float).tiny)
    if bad.size and bad.mean() > max_bad_fraction:
        raise ValueError(
            f"velocity_matrices do not match grad_W (Tr V_a != sum_n dW_n/du_a over the block "
            f"at {bad.mean():.1%} of the nodes): check units, reduced coordinates and band order"
        )
    return Vm


def remove_position_phases(
    eigenvectors: np.ndarray,
    qpoints: np.ndarray,
    scaled_positions: np.ndarray,
    dof_per_atom: int = 3,
) -> np.ndarray:
    r"""Convert eigenvectors from the atomic-position phase convention to one
    that is periodic in reduced coordinates.

    Parameters
    ----------
    eigenvectors : (..., n, n)
        Columns are eigenvectors; rows are ordered atom by atom, with
        ``dof_per_atom`` components each.
    qpoints : (..., 3)
        Reduced coordinates of the q-points (same leading shape).
    scaled_positions : (n_atoms, 3)
        Reduced (fractional) atomic positions.

    Returns
    -------
    ndarray
        :math:`\diag(e^{2\pi i \mathbf q \cdot \mathbf r_a})\,U`, a new
        array.
    """
    U = np.array(eigenvectors, dtype=complex, copy=True)
    n = U.shape[-1]
    flat = U.reshape(-1, n, n)
    _core.remove_position_phases(
        flat,
        np.ascontiguousarray(qpoints, dtype=float).reshape(-1, 3),
        np.ascontiguousarray(scaled_positions, dtype=float),
        dof_per_atom,
    )
    return flat.reshape(U.shape)


def velocity_matrices_to_periodic_gauge(
    velocity_matrices: np.ndarray,
    W: np.ndarray,
    eigenvectors: np.ndarray,
    scaled_positions: np.ndarray,
    dof_per_atom: int = 3,
) -> np.ndarray:
    r"""Convert :math:`U^\dagger (\partial D/\partial u_a) U` from the
    atomic-position phase convention to the periodic gauge of
    :func:`remove_position_phases`.

    With :math:`\Phi(\mathbf u) = \diag(e^{2\pi i \mathbf u \cdot \mathbf
    r_\alpha})` the periodic-gauge matrix is :math:`D' = \Phi D \Phi^\dagger`,
    so

    .. math::

        \frac{\partial D'}{\partial u_a}
        = \Phi \frac{\partial D}{\partial u_a} \Phi^\dagger
        + 2\pi i\, [R_a, D'],
        \qquad R_a = \diag(r_{\alpha a}),

    and in the eigenbasis

    .. math::

        V'_{mn} = V_{mn} + 2\pi i\, (W_n - W_m)\,
        (U^\dagger R_a U)_{mn}.

    Parameters
    ----------
    velocity_matrices : (..., 3, n, n)
        :math:`U^\dagger (\partial D/\partial u_a) U` in the phase
        convention (reduced coordinates).
    W : (..., n)
        Eigenvalues.
    eigenvectors : (..., n, n)
        The eigenvectors :math:`U` used for ``velocity_matrices`` (either
        gauge: :math:`U^\dagger R_a U` is the same in both).
    scaled_positions : (n_atoms, 3)
        Reduced atomic positions.

    Returns
    -------
    ndarray
        A new array, the velocity matrices in the periodic gauge.
    """
    V = np.array(velocity_matrices, dtype=complex, copy=True)
    n = V.shape[-1]
    flat = V.reshape(-1, 3, n, n)
    _core.velocity_matrices_to_periodic_gauge(
        flat,
        np.ascontiguousarray(W, dtype=float).reshape(-1, n),
        np.ascontiguousarray(eigenvectors, dtype=complex).reshape(-1, n, n),
        np.ascontiguousarray(scaled_positions, dtype=float),
        dof_per_atom,
    )
    return flat.reshape(V.shape)


def edge_overlaps(U: np.ndarray) -> np.ndarray:
    r"""(3, Na, Nb, Nc): smallest singular value of
    :math:`U(m)^\dagger U(m + e_\text{axis})`, the cosine of the largest
    angle between a block's subspaces at adjacent nodes, for each node
    :math:`m` and axis (periodic). ``U``: (Na, Nb, Nc, n, M), M = 2 or
    3."""
    return _core.edge_overlaps(np.asarray(U, dtype=complex))


def warn_if_not_periodic(gauge) -> None:
    r"""Warn if the adjacent-node overlaps across the cell edge (node
    :math:`N-1 \to 0`) are clearly worse than next to it
    (:math:`N-2 \to N-1` and :math:`0 \to 1`): the eigenvectors' gauge is
    not periodic. ``gauge``: the two medians, as returned by the C++ patch
    builders. (Comparing with all interior edges would be unfair on a
    :math:`\Gamma`-centred grid, where the edges touching the
    :math:`q_i = 0` planes are special.)"""
    import warnings

    from .exceptions import TresSerolsWarning

    across, inside = gauge
    if np.isfinite(across) and across < inside - 0.2:
        warnings.warn(
            f"the eigenvectors do not look periodic in reduced coordinates "
            f"(median subspace overlap {across:.2f} across the cell edge vs "
            f"{inside:.2f} inside); see PairGridData / remove_position_phases",
            TresSerolsWarning,
        )


# Offsets (per axis, relative to a cube's first corner) of the nodes a
# cube's block patch depends on, for the finite-difference gradients of the
# given order (with velocity matrices: -1 .. 2).
_WINDOW = {2: (-2, 3), 4: (-3, 4)}


def _frames(Ub, lam, T):
    """The frame of a block's subspace closest to T, at a set of nodes.

    Ub (m, n, M) the block's eigenvectors, lam (m, M) its eigenvalues,
    T (m, n, M) the reference vectors (M = 2 or 3). Returns F = Ub Q
    (m, n, M), the block H = F^H D F = Q^H diag(lam) Q (m, M, M) and Q, the
    unitary polar factor of Ub^H T: independent of how Ub splits degenerate
    bands.
    """
    Ub = np.asarray(Ub, dtype=complex)
    T = np.broadcast_to(np.asarray(T, dtype=complex), Ub.shape)
    return _core.frames(Ub, np.asarray(lam, dtype=float), T)


def _block_window_data(
    Ub, lam, cubes, shape, window, h, components, Vbb=None, fd_order=4, T=None
):
    """Values and gradients of a block's real components over each cube's
    window of nodes (offsets window[0] .. window[1] per axis), each cube in
    the frame closest to the block's eigenvectors at its first corner.

    Ub (n_nodes, n, M), lam (n_nodes, M): the block's eigenvectors and
    eigenvalues at every node (flat, C order); cubes (m, 3); h: spacings
    (implied by ``shape``); components: the Pauli vector of a pair (M = 2)
    or the nine of a Hermitian 3x3 (M = 3), fixed by M (the argument is
    kept for readability). T (n, M): a fixed reference for every cube
    instead of the eigenvectors at each cube's first corner.

    Gradients: with the block's velocity matrices Vbb (n_nodes, 3, M, M),
        dH/du_a = F^H (dD/du_a) F + [H, A_a] = Q^H Vbb_a Q + [H, A_a],
    where the frame connection A_a = F^H dF/du_a comes from second-order
    differences of the frames at the window's own nodes (central inside,
    one-sided at the window's ends: nothing outside the window is read, and
    only the block's own eigenvectors, nothing involving other bands);
    without Vbb, central differences of the components (order fd_order, over
    a window that must extend fd_order/2 beyond the nodes where it is used).
    Returns V (m, w, w, w, C) and [g_u, g_v, g_w] of the same shape.
    """
    shape = tuple(int(s) for s in shape)
    Ub = np.asarray(Ub, dtype=complex)
    n, M = Ub.shape[1], Ub.shape[2]
    U = Ub.reshape(shape + (n, M))
    W = np.asarray(lam, dtype=float).T.reshape((M,) + shape)
    V = (
        None
        if Vbb is None
        else np.asarray(Vbb, dtype=complex).reshape(shape + (3, M, M))
    )
    values, grads = _core.block_window_data(
        W,
        U,
        V,
        np.asarray(cubes, dtype=np.int64).reshape(-1, 3),
        int(window[0]),
        int(window[1]),
        Vbb is not None,
        fd_order,
        None if T is None else np.asarray(T, dtype=complex),
    )
    return values, list(grads)


def pair_patches(
    pgd: PairGridData,
    cube_mask: np.ndarray | None = None,
    fd_order: int = 4,
    gradients: str = "auto",
):
    r"""Tricubic patches of :math:`S` and :math:`\mathbf v` for a band pair,
    each cube in its own frame (built by the C++ core).

    Parameters
    ----------
    pgd : PairGridData
    cube_mask : (Na, Nb, Nc) bool, optional
        Only build :math:`\mathbf v` patches for these cubes (others are left
        zero).
    fd_order : {2, 4}, default 4
        Order of the central differences for :math:`\nabla\mathbf v`
        (finite-difference path).
    gradients : {"auto", "exact", "fd"}
        How :math:`\nabla\mathbf v` is obtained. "exact" uses the pair's
        velocity matrices in ``pgd`` (error if absent); "fd" uses central
        differences of :math:`\mathbf v` over
        the grid nodes; "auto" (default) is "exact" when velocity matrices
        are available, "fd" otherwise. The mixed partials are central
        differences of the gradients in both cases, as in the per-band path.

    Returns
    -------
    S_coeffs : (Na, Nb, Nc, 4, 4, 4)
    V_coeffs : (Na, Nb, Nc, 3, 4, 4, 4)
    overlap : (Na, Nb, Nc)
        For each cube, the smallest adjacent-node subspace overlap
        (:func:`edge_overlaps`) over the edges of its inner 4×4×4 stencil
        (nodes :math:`-1, \dots, 2` per axis). Where the pair is isolated its
        subspace
        turns smoothly -- by an angle of order the grid spacing per edge --
        and this stays well above 0; where a third band swaps into the pair
        inside the stencil the subspace jumps, the overlap collapses towards
        0, and the block (so the patch) is meaningless there. It is also set
        to 0 where one of the pair's bands is (numerically) degenerate with
        another band at some node of that stencil: the pair is not isolated
        there. NaN for cubes outside ``cube_mask``.

    Notes
    -----
    Frame: with :math:`T = U(\text{ref})` the pair's eigenvectors at the
    cube's first corner, the frame at node :math:`m` is
    :math:`F(m) = U(m)\,Q(m)`, :math:`Q(m)` the unitary polar factor of
    :math:`M(m) = U(m)^\dagger T` -- the orthonormal basis of the pair's
    subspace at :math:`m` closest to :math:`T` (Löwdin). It is independent
    of how :math:`U(m)` splits a degenerate pair, and
    :math:`H_\text{eff}(m) = Q^\dagger \diag(W_i, W_j)\, Q`. With exact
    gradients (the pair's own velocity block, plus the frame's rotation from
    differences of the frames at the stencil's own nodes) the patch depends
    on nodes :math:`-1, \dots, 2` per axis (:math:`4^3`), the same stencil
    as a per-band patch; with finite differences on :math:`-3, \dots, 4`
    (``fd_order`` 4) or :math:`-2, \dots, 3` (``fd_order`` 2).
    """
    if gradients not in ("auto", "exact", "fd"):
        raise ValueError("gradients must be 'auto', 'exact' or 'fd'")
    exact = (
        pgd.has_velocity_matrices
        if gradients == "auto"
        else gradients == "exact"
    )
    if exact and not pgd.has_velocity_matrices:
        raise ValueError(
            "gradients='exact' needs velocity matrices in PairGridData"
        )
    if fd_order not in _WINDOW:
        raise ValueError("fd_order must be 2 or 4")
    # the C++ builder reads the pair as bands 0, 1 of these arrays and the
    # other bands' values for the isolation check
    W = (
        pgd.W
        if pgd.W_rest is None
        else np.concatenate([pgd.W, np.moveaxis(pgd.W_rest, -1, 0)])
    )
    S_coeffs, V_coeffs, overlap, gauge = _core.pair_patches(
        W,
        np.asarray(pgd.grad_W, dtype=float),
        np.asarray(pgd.U, dtype=complex),
        (np.asarray(pgd.V_pp, dtype=complex) if exact else None),
        0,
        None if cube_mask is None else np.asarray(cube_mask, dtype=np.uint8),
        exact,
        fd_order,
        0,
    )
    warn_if_not_periodic(gauge)
    return S_coeffs, V_coeffs, overlap


@dataclass(frozen=True)
class PairIntegral:
    r""":math:`N`, :math:`g`, :math:`\re G` and :math:`\im G` of one band
    pair, summed over both bands."""

    pair: tuple[int, int]
    N: np.ndarray
    dos: np.ndarray
    re_g: np.ndarray
    im_g: np.ndarray
    stats: dict = field(default_factory=dict)


def integrate_pair_patches(
    S_coeffs: np.ndarray,
    V_coeffs: np.ndarray,
    W_query: np.ndarray,
    pair: tuple[int, int],
    max_depth: int = 1,
    volume_prefactor: float = 1.0,
    num_threads: int = 0,
    cube_mask: np.ndarray | None = None,
    want_re_g: bool = True,
) -> PairIntegral:
    """Integrate a pair from already-built patches (see :func:`pair_patches`).
    With ``want_re_g=False`` (the DOS path) only :math:`N` and :math:`g`
    (``re_g`` is None)."""
    W_query = np.asarray(W_query, dtype=np.float64)
    shape = S_coeffs.shape[:3]
    mask = (
        None
        if cube_mask is None
        else np.ascontiguousarray(cube_mask, dtype=np.uint8)
    )
    N_raw, ReG_raw, dos_raw, stats = _core.scan_pair_cubes(
        np.ascontiguousarray(S_coeffs),
        np.ascontiguousarray(V_coeffs),
        W_query,
        max_depth,
        num_threads,
        mask,
        want_re_g,
    )
    h3 = 1.0 / float(np.prod(shape))
    scale = h3 * volume_prefactor
    dos = scale * np.asarray(dos_raw)
    stats = dict(stats)
    stats["uncertified_fraction"] = stats["uncertified_volume"] * h3
    return PairIntegral(
        pair=tuple(pair),
        N=scale * np.asarray(N_raw),
        dos=dos,
        re_g=scale * np.asarray(ReG_raw) if want_re_g else None,
        im_g=-np.pi * dos,
        stats=stats,
    )


def compute_pair_integral(
    pgd: PairGridData,
    W_query: np.ndarray,
    max_depth: int = 1,
    volume_prefactor: float = 1.0,
    num_threads: int = 0,
    cube_mask: np.ndarray | None = None,
    fd_order: int = 4,
    gradients: str = "auto",
) -> PairIntegral:
    """Integrate one band pair jointly from its effective block.

    Parameters
    ----------
    pgd : PairGridData
    W_query : array_like
    max_depth : int, default 1
        Octant-subdivision limit. A leaf is certified when, along some axis,
        both bands are provably monotone throughout it (see
        the article, on touching pairs); leaves still uncertified at this depth are
        integrated with the same exact line integrals, without the no-fold
        guarantee. ``stats`` reports how much volume that was. The
        uncertified volume is dominated by genuine kinks of the bands where
        the pair touches (which no axis crosses monotonically), so deeper
        subdivision buys little.
    volume_prefactor, num_threads
        As in :func:`~tres_serols.band_greens`.
    cube_mask : (Na, Nb, Nc) bool, optional
        Integrate only these cubes (the rest contribute nothing); used by
        :func:`tres_serols.phonon_dos` and :func:`tres_serols.phonon_greens`
        to apply the pair treatment only where it is needed.
    fd_order, gradients
        See :func:`pair_patches`.

    Returns
    -------
    PairIntegral
        :math:`N` rises from 0 to 2 (natural units) across the pair's range.
        ``stats["min_overlap"]`` is the smallest stencil overlap among the
        integrated cubes (see :func:`pair_patches`).
    """
    S_c, V_c, overlap = pair_patches(
        pgd, cube_mask=cube_mask, fd_order=fd_order, gradients=gradients
    )
    r = integrate_pair_patches(
        S_c,
        V_c,
        W_query,
        pgd.pair,
        max_depth,
        volume_prefactor,
        num_threads,
        cube_mask,
    )
    r.stats["min_overlap"] = (
        float(np.nanmin(overlap))
        if np.isfinite(overlap).any()
        else float("nan")
    )
    return r
