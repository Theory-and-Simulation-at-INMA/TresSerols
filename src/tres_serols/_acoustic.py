r"""
The three acoustic bands in the cubes around :math:`\Gamma`, integrated
jointly through their effective 3×3 block, from grid data only.

At :math:`\Gamma` all three acoustic bands vanish (:math:`W = 0`) and each
behaves as :math:`W_n = c_n(\hat{\mathbf k})^2 \lvert\mathbf k\rvert^2`: its
value depends on the direction of approach, so it is not smooth at
:math:`\Gamma` and no tricubic patch of a single band can represent it in
the cubes around it. The same holds for the pair of transverse bands, whose
2×2 block (:mod:`tres_serols._pairs`) needs the pair's subspace, and near
:math:`\Gamma` that subspace is the plane perpendicular to
:math:`\hat{\mathbf k}`, which again depends on the direction. The subspace
of all three acoustic bands, on the other hand, is smooth through
:math:`\Gamma` as long as it stays apart from the optical bands (at
:math:`\Gamma` it is the uniform translations), and so is the acoustic
block

.. math::

    H(\mathbf u) = F^\dagger D F

(3×3 Hermitian, :math:`F` a smooth frame of the subspace), whose leading
behaviour near :math:`\Gamma` is the quadratic form of the long-wavelength
limit (the Christoffel matrix) -- exactly representable by a tricubic
patch. This module interpolates the nine real components of :math:`H` and
integrates the three bands' total through the characteristic polynomial
:math:`P = \det(W - H)`:

.. math::

    \re G = \PV \int \frac{\partial_W P}{P} \, d^3k, \qquad
    g = \int \delta(P) \, \lvert\partial_W P\rvert \, d^3k.

It is applied only to the three lowest bands, and only in the cubes within
a few grid spacings of :math:`\Gamma` (:func:`gamma_region`); the
article derives it; see
:func:`tres_serols.phonon_dos` and :func:`tres_serols.phonon_greens`
(argument ``gamma_acoustic_radius``) for how it combines with the other
treatments. The functions here are the C++ driver's building blocks,
exposed for diagnostics.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from . import _core
from ._pairs import _WINDOW, block_velocity_matrices, warn_if_not_periodic
from .exceptions import GammaIsolationError  # noqa: F401 (part of the API)
from .exceptions import TresSerolsWarning
from .grid import BandGrid

ACOUSTIC_BANDS = (0, 1, 2)


def hermitian3_components(H: np.ndarray) -> np.ndarray:
    r"""(..., 9): the real components of Hermitian 3×3 matrices, in the
    order the C++ core expects: :math:`H_{11}, H_{22}, H_{33}, \re H_{12},
    \im H_{12}, \re H_{13}, \im H_{13}, \re H_{23}, \im H_{23}`."""
    return np.stack(
        [
            np.real(H[..., 0, 0]),
            np.real(H[..., 1, 1]),
            np.real(H[..., 2, 2]),
            np.real(H[..., 0, 1]),
            np.imag(H[..., 0, 1]),
            np.real(H[..., 0, 2]),
            np.imag(H[..., 0, 2]),
            np.real(H[..., 1, 2]),
            np.imag(H[..., 1, 2]),
        ],
        axis=-1,
    )


def hermitian3_from_components(c: np.ndarray) -> np.ndarray:
    """Inverse of :func:`hermitian3_components`: (..., 9) -> (..., 3, 3)."""
    H = np.zeros(c.shape[:-1] + (3, 3), dtype=complex)
    H[..., 0, 0], H[..., 1, 1], H[..., 2, 2] = c[..., 0], c[..., 1], c[..., 2]
    for (i, j), k in (((0, 1), 3), ((0, 2), 5), ((1, 2), 7)):
        H[..., i, j] = c[..., k] + 1j * c[..., k + 1]
        H[..., j, i] = c[..., k] - 1j * c[..., k + 1]
    return H


def gamma_region(shape, grid_offset=0.0, radius: int = 2) -> np.ndarray:
    r"""(Na, Nb, Nc) bool: the cubes within ``radius`` cubes of
    :math:`\Gamma`.

    ``shape`` is (Na, Nb, Nc) (an int N means (N, N, N)). Node
    :math:`(i, j, k)` of the grid sits at reduced coordinates
    :math:`(i/N_a, j/N_b, k/N_c) + \mathbf o` (:math:`\mathbf o` the
    ``grid_offset``), so :math:`\Gamma` is at grid-index position
    :math:`g_a = -N_a o_a \pmod{N_a}` and cube :math:`(i, j, k)` covers
    :math:`[i, i+1] \times [j, j+1] \times [k, k+1]` in those units. A cube
    is selected when its largest per-axis (periodic) distance to
    :math:`\mathbf g` is at most ``radius``: radius 0 gives the cubes that
    contain :math:`\Gamma` (8 on a :math:`\Gamma`-centred grid, 1 when
    :math:`\Gamma` is inside a cube), and each extra unit adds one layer of
    cubes around them.
    """
    return _core.gamma_region(_shape3(shape), _offset3(grid_offset), radius)


def _shape3(shape) -> tuple[int, int, int]:
    """(Na, Nb, Nc) from a shape or an int N (a cubic grid)."""
    if np.isscalar(shape):
        return (int(shape),) * 3
    return tuple(int(n) for n in shape)


def _offset3(grid_offset) -> tuple[float, float, float]:
    return tuple(
        float(x)
        for x in np.broadcast_to(np.asarray(grid_offset, dtype=float), (3,))
    )


def _check_gamma_location(data: BandGrid, region: np.ndarray) -> None:
    """Warn if the lowest value of W_0 + W_1 + W_2 on the grid is not at a
    node of the Gamma region: the grid offset is probably wrong."""
    s = data.values[list(ACOUSTIC_BANDS)].sum(axis=0)
    node = np.unravel_index(np.argmin(s), s.shape)
    near = np.zeros_like(region)
    for dx in (0, -1):
        for dy in (0, -1):
            for dz in (0, -1):
                near |= np.roll(
                    region, (-dx, -dy, -dz), axis=(0, 1, 2)
                )  # cubes having `node` as a corner
    if not near[node]:
        warnings.warn(
            f"the smallest W_0 + W_1 + W_2 on the grid is at node {tuple(int(i) for i in node)}, "
            f"outside the Gamma region: is grid_offset right?",
            TresSerolsWarning,
        )


@dataclass(frozen=True)
class AcousticBlockPatches:
    r"""Tricubic patches of the acoustic 3×3 block for a list of cubes.

    Attributes
    ----------
    cubes : (m, 3) int
        The cubes' indices.
    coeffs : (m, 9, 4, 4, 4)
        Patches of the block's nine real components
        (:func:`hermitian3_components` order), each cube in its own frame.
    overlap : (m,)
        Per cube, the smallest adjacent-node overlap of the acoustic
        subspace over the edges of the cube's inner 4×4×4 stencil (nodes
        :math:`-1, \dots, 2`), 0 if an acoustic band is degenerate with an
        optical one there.
    """

    cubes: np.ndarray
    coeffs: np.ndarray = field(repr=False)
    overlap: np.ndarray


def acoustic_block_patches(
    data: BandGrid,
    eigenvectors: np.ndarray,
    cube_mask: np.ndarray,
    velocity_matrices: np.ndarray | None = None,
    fd_order: int = 4,
) -> AcousticBlockPatches:
    r"""Patches of the three acoustic bands' 3×3 block in the selected cubes.

    Parameters
    ----------
    data : BandGrid
        All bands, sorted by value; the acoustic bands are 0, 1, 2.
    eigenvectors : (Na, Nb, Nc, n, n)
        Eigenvectors at the grid nodes (columns, ascending :math:`W`), in a
        gauge
        periodic in reduced coordinates (see
        :class:`~tres_serols._pairs.PairGridData`).
    cube_mask : (Na, Nb, Nc) bool
        The cubes to build (e.g. :func:`gamma_region`).
    velocity_matrices : (Na, Nb, Nc, 3, n, n) or (Na, Nb, Nc, 3, 3, 3), optional
        :math:`U^\dagger (\partial D/\partial u_a) U` at the grid nodes, as
        for the pairs: only the acoustic 3×3 block is read. When given, the
        block's gradients are
        its velocity block plus the frame's rotation (differences of the
        frames at the stencil's own nodes); otherwise central
        differences of the block over the grid (order ``fd_order``, 2 or 4).

    Notes
    -----
    Frame: with :math:`T` the acoustic eigenvectors at the cube's first
    corner, the frame at node :math:`m` is :math:`F(m) = U_a(m)\,Q(m)`,
    :math:`Q(m)` the unitary polar factor of :math:`U_a(m)^\dagger T` -- the
    orthonormal basis of the acoustic subspace at :math:`m` closest to
    :math:`T`. :math:`H(m) = Q^\dagger \diag(W_0, W_1, W_2)\, Q` does not
    depend on how :math:`U(m)` splits degenerate bands. With exact gradients
    the patch depends on nodes :math:`-1, \dots, 2` per axis (:math:`4^3`),
    with finite differences on :math:`-3, \dots, 4` (``fd_order`` 4) or
    :math:`-2, \dots, 3` (``fd_order`` 2).
    """
    shape = data.shape
    if data.n_bands < 3:
        raise ValueError("the acoustic block needs at least 3 bands")
    E = np.asarray(eigenvectors)
    n = E.shape[-1]
    if E.shape != shape + (n, n) or n != data.n_bands:
        raise ValueError(
            f"eigenvectors must have shape (Na, Nb, Nc, n, n) = {shape + (data.n_bands,) * 2}; "
            f"got {E.shape}"
        )
    exact = velocity_matrices is not None
    if fd_order not in _WINDOW:
        raise ValueError("fd_order must be 2 or 4")
    cubes = np.argwhere(np.asarray(cube_mask, dtype=bool))
    Vaa = (
        block_velocity_matrices(
            velocity_matrices, data, list(ACOUSTIC_BANDS)
        ).astype(complex, copy=False)
        if exact
        else None
    )
    coeffs, overlap, gauge = _core.block3_patches(
        data.values,
        E.astype(complex, copy=False),
        Vaa,
        0,
        cubes,
        exact,
        fd_order,
        0,
    )
    warn_if_not_periodic(gauge)
    return AcousticBlockPatches(cubes=cubes, coeffs=coeffs, overlap=overlap)


@dataclass(frozen=True)
class BlockIntegral:
    r""":math:`N`, :math:`g`, :math:`\re G` and :math:`\im G` of a block of
    bands over a set of cubes, summed over the block's bands."""

    bands: tuple[int, ...]
    N: np.ndarray
    dos: np.ndarray
    re_g: np.ndarray
    im_g: np.ndarray
    stats: dict = field(default_factory=dict)


def integrate_block3_patches(
    coeffs: np.ndarray,
    W_query: np.ndarray,
    shape,
    max_depth: int = 2,
    volume_prefactor: float = 1.0,
    num_threads: int = 0,
    bands: tuple[int, ...] = ACOUSTIC_BANDS,
    want_re_g: bool = True,
) -> BlockIntegral:
    r"""Integrate 3×3-block patches (m, 9, 4, 4, 4) of m cubes of a grid of
    the given shape (Na, Nb, Nc) (an int N means :math:`N^3`).

    ``max_depth`` bounds the octant subdivision used to certify an axis
    along which all three sheets are monotone; leaves still uncertified
    there (in practice those touching :math:`\Gamma`, where the gradient of
    the block vanishes) use the same exact line integrals, without the
    no-fold guarantee. ``stats`` reports how much volume that was. With
    ``want_re_g=False`` (the DOS path) only :math:`N` and :math:`g` are
    computed (``re_g`` is None).
    """
    W_query = np.asarray(W_query, dtype=np.float64)
    N_raw, ReG_raw, dos_raw, stats = _core.scan_block3_cubes(
        np.ascontiguousarray(coeffs, dtype=np.float64),
        W_query,
        max_depth,
        num_threads,
        want_re_g,
    )
    shape = (int(shape),) * 3 if np.isscalar(shape) else tuple(shape)
    h3 = 1.0 / float(np.prod(shape))
    scale = h3 * volume_prefactor
    dos = scale * np.asarray(dos_raw)
    stats = dict(stats)
    stats["n_cubes"] = int(len(coeffs))
    stats["uncertified_fraction"] = stats["uncertified_volume"] * h3
    return BlockIntegral(
        bands=tuple(bands),
        N=scale * np.asarray(N_raw),
        dos=dos,
        re_g=scale * np.asarray(ReG_raw) if want_re_g else None,
        im_g=-np.pi * dos,
        stats=stats,
    )


# --------------------------------------------------------------------------
# The cubes that touch Gamma: a polynomial model of the acoustic block,
# integrated in radial coordinates (gamma_quadrature.cpp)
# --------------------------------------------------------------------------


# nodes read around Gamma: the C1 stencil of the cubes that touch it
GAMMA_BOX = 2


def gamma_node(shape, grid_offset=0.0) -> tuple[int, int, int]:
    r"""Indices of the grid node at :math:`\Gamma`. The :math:`\Gamma`
    treatment needs :math:`\Gamma` on a node: node :math:`(i, j, k)` sits at
    :math:`(i/N_a, j/N_b, k/N_c)` + ``grid_offset`` (raises
    :class:`~tres_serols.InvalidInput` otherwise)."""
    return tuple(
        int(i) for i in _core.gamma_node(_shape3(shape), _offset3(grid_offset))
    )


def enforce_acoustic_zero(data: BandGrid, node) -> BandGrid:
    r"""A copy of ``data`` with the three acoustic bands and their gradients
    set to exactly 0 at the :math:`\Gamma` node (they vanish there; the
    input may deviate slightly)."""
    W, gW = data.values.copy(), data.gradients.copy()
    for b in ACOUSTIC_BANDS:
        W[(b,) + tuple(node)] = 0.0
        gW[(b,) + tuple(node)] = 0.0
    return BandGrid(W, gW, data.labels)


def check_gamma_isolation(
    data: BandGrid,
    eigenvectors: np.ndarray,
    node,
    radius: int,
    min_overlap: float = 0.5,
    min_frame_overlap: float = 0.1,
) -> dict:
    r"""Check that the acoustic bands are isolated from the other bands at
    the nodes within ``radius`` of :math:`\Gamma`
    (:math:`\lVert\mathbf x\rVert_\infty` in grid steps): a finite gap to
    band 3, a continuous acoustic subspace between adjacent nodes (smallest
    singular value of :math:`U_a(m)^\dagger U_a(m') \ge`
    ``min_overlap``), and an acoustic subspace close enough to the one at
    :math:`\Gamma` for a common frame (:math:`\ge` ``min_frame_overlap``) at
    the nodes the :math:`\Gamma` model is fitted to (within ``GAMMA_BOX``;
    the block patches further out use per-cube frames). Raises
    :class:`~tres_serols.GammaIsolationError` otherwise; returns the worst
    values found."""
    return dict(
        _core.check_gamma_isolation(
            data.values,
            np.asarray(eigenvectors, dtype=complex),
            tuple(int(i) for i in node),
            int(radius),
            float(min_overlap),
            float(min_frame_overlap),
        )
    )


def _monomials(degree):
    return [
        m
        for d in range(2, degree + 1)
        for m in np.ndindex(degree + 1, degree + 1, degree + 1)
        if sum(m) == d
    ]


@dataclass(frozen=True)
class GammaModel:
    r"""Polynomial model of the acoustic 3×3 block near :math:`\Gamma`, in
    the frame of the acoustic eigenvectors at :math:`\Gamma`, in grid-index
    offsets :math:`\mathbf x` from :math:`\Gamma`:

    .. math::

        H(\mathbf x) = \sum_{2 \le i + j + k \le d} c_{ijk}\, x^i y^j z^k

    (:math:`d` the degree; no constant or linear terms: all three acoustic
    bands vanish at :math:`\Gamma`).

    Attributes
    ----------
    coeffs : ndarray, shape (9, degree+1, degree+1, degree+1)
        The components, as in :func:`hermitian3_components`.
    residual : float
        Relative RMS misfit of the block's values at the fitted nodes.
    """

    coeffs: np.ndarray = field(repr=False)
    degree: int
    node: tuple
    residual: float

    def block(self, x) -> np.ndarray:
        r""":math:`H` at index offsets ``x`` (..., 3) from :math:`\Gamma`."""
        x = np.asarray(x, dtype=float)
        comps = np.zeros(x.shape[:-1] + (9,))
        for i, j, k in _monomials(self.degree):
            comps += (
                self.coeffs[:, i, j, k]
                * (x[..., 0] ** i * x[..., 1] ** j * x[..., 2] ** k)[..., None]
            )
        return hermitian3_from_components(comps)


def fit_gamma_model(
    data: BandGrid,
    eigenvectors: np.ndarray,
    velocity_matrices: np.ndarray,
    node,
    degree: int = 8,
) -> GammaModel:
    r"""Fit the acoustic block's polynomial model to the grid data at the
    nodes within ``GAMMA_BOX`` steps of :math:`\Gamma` -- the :math:`C^1`
    stencil of the cubes that touch :math:`\Gamma`, nothing beyond it.

    Data per node: the block :math:`H = F^\dagger D F` in the frame
    :math:`F` closest to the acoustic eigenvectors at :math:`\Gamma` (from
    :math:`W` and the acoustic eigenvectors), and its gradient
    :math:`Q^\dagger V_{aa} Q + [H, A]` (the acoustic 3×3 velocity block,
    plus the frame's rotation from second-order differences of the frames
    inside the box). ``data`` should already have the acoustic bands at 0 at
    :math:`\Gamma` (:func:`enforce_acoustic_zero`). Minimum-norm least
    squares, the values weighted by :math:`1/\lvert\mathbf x\rvert^2` and
    the gradients by :math:`1/\lvert\mathbf x\rvert` (uniform relative
    accuracy). Done by the C++ core.
    """
    Vaa = block_velocity_matrices(
        velocity_matrices, data, list(ACOUSTIC_BANDS)
    ).astype(complex, copy=False)
    coeffs, residual = _core.fit_gamma_model(
        data.values,
        np.asarray(eigenvectors, dtype=complex),
        Vaa,
        tuple(int(i) for i in node),
        int(degree),
    )
    return GammaModel(
        coeffs=coeffs,
        degree=degree,
        node=tuple(int(i) for i in node),
        residual=float(residual),
    )


def gamma_touching_cubes(shape, node) -> tuple[np.ndarray, np.ndarray]:
    r"""The 8 cubes with a corner at the :math:`\Gamma` node: their indices
    (8, 3) and the octant each lies in (signs, +1 if it extends in +
    direction)."""
    signs = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
    cubes = (np.asarray(node) + np.where(signs > 0, 0, -1)) % np.asarray(shape)
    return cubes, signs.astype(np.int32)


def gamma_box_cubes(shape, node) -> np.ndarray:
    r"""(Na, Nb, Nc) bool: the 64 cubes inside the box
    :math:`\lVert\mathbf x\rVert_\infty \le` ``GAMMA_BOX`` around the
    :math:`\Gamma` node (the 8 that touch :math:`\Gamma` and the 56 around
    them)."""
    return _core.gamma_box_cubes(_shape3(shape), tuple(int(i) for i in node))


def integrate_gamma_cubes(
    model: GammaModel,
    shape,
    W_query: np.ndarray,
    volume_prefactor: float = 1.0,
    num_threads: int = 0,
    n_panels: int = 24,
    extent: int = 1,
    want_re_g: bool = True,
) -> BlockIntegral:
    r""":math:`N`, :math:`g`, :math:`\re G` and :math:`\im G` of the three
    acoustic bands from the model, in radial coordinates, over the box
    :math:`\lVert\mathbf x\rVert_\infty \le` ``extent`` around
    :math:`\Gamma`: the 8 cubes that touch :math:`\Gamma` (extent 1), or the
    64 of the model's whole box (extent ``GAMMA_BOX`` = 2; the octants are
    scaled, :math:`\mathbf x = e\,\mathbf x'` with :math:`e` the extent).
    With ``want_re_g=False`` (the DOS path) only :math:`N` and :math:`g`
    (``re_g`` is None)."""
    N, dos, re_g, n_rays, work = _core.integrate_gamma_model(
        np.ascontiguousarray(model.coeffs, dtype=float),
        _shape3(shape),
        np.asarray(W_query, dtype=np.float64),
        float(volume_prefactor),
        int(extent),
        int(n_panels),
        int(num_threads),
        bool(want_re_g),
    )
    stats = {
        "n_rays": int(n_rays),
        "n_cubes": 8 * extent**3,
        "fit_residual": model.residual,
        **dict(work),
    }
    return BlockIntegral(
        bands=ACOUSTIC_BANDS,
        N=N,
        dos=dos,
        re_g=re_g if want_re_g else None,
        im_g=-np.pi * dos,
        stats=stats,
    )
