"""
Band-by-band integration of any band structure (phonons, electrons, ...),
per band and in total, from each band's values and gradients on a periodic
grid, along two paths that each cost only what they return:

- :func:`band_dos`: the cumulative count N(E) and the density of states
  g(E) = dN/dE;
- :func:`band_greens`: the Green's function G(E) = Re G(E) + i Im G(E),
  Im G = -pi g.

Each band is interpolated on its own by one tricubic Hermite patch per grid
cube (in two dimensions, one bicubic patch per grid square; in one, one
cubic Hermite segment between neighboring nodes, integrated in closed
form); bands are taken as given at every node (sorted by value). The work is
done by the C++ core (``tres_serols/bands.hpp``, ``tres_serols/bands_2d.hpp``,
``tres_serols/bands_1d.hpp``).
"""

from __future__ import annotations

import inspect
import textwrap
from dataclasses import dataclass

import numpy as np

from . import _core
from .exceptions import InvalidInput
from .grid import BandGrid


@dataclass(frozen=True)
class BandResolved:
    """A quantity per band, ``per_band`` (n_bands, n_energies), and its sum
    over bands, ``total`` (n_energies,)."""

    per_band: np.ndarray

    @property
    def total(self) -> np.ndarray:
        """The sum over bands."""
        return self.per_band.sum(axis=0)


@dataclass(frozen=True)
class BandDos:
    """The DOS path's :math:`N` and :math:`g` at ``energies``, in the units
    set by the ``volume_prefactor`` and ``degeneracy`` given to
    :func:`band_dos`."""

    energies: np.ndarray
    N: BandResolved
    dos: BandResolved
    labels: tuple[str, ...] | None = None


@dataclass(frozen=True)
class BandGreens:
    r"""The Green's-function path's :math:`\re G` and :math:`\im G = -\pi g` at
    ``energies``, in the units set by the ``volume_prefactor`` and
    ``degeneracy`` given to :func:`band_greens`."""

    energies: np.ndarray
    re_g: BandResolved
    im_g: BandResolved
    labels: tuple[str, ...] | None = None


def _band_path(
    greens,
    grid,
    energies,
    degeneracy,
    volume_prefactor,
    max_depth,
    num_threads,
    mask,
):
    energies = np.ascontiguousarray(energies, dtype=np.float64)
    a, b = (_core.band_greens if greens else _core.band_dos)(
        grid.values,
        grid.gradients[..., 0] if grid.dim == 1 else grid.gradients,
        energies,
        None if mask is None else np.ascontiguousarray(mask, dtype=np.uint8),
        max_depth,
        volume_prefactor,
        degeneracy,
        num_threads,
    )
    cls = BandGreens if greens else BandDos
    return cls(energies, BandResolved(a), BandResolved(b), grid.labels)


_OPTIONS_DOC = r"""
    Parameters
    ----------
    grid : BandGrid
    energies : array_like, 1-D
        Where to evaluate; each value is an independent evaluation.
    degeneracy : float
        States per band and wave vector (e.g. 2 for spin-degenerate
        electrons); multiplies every result.
    volume_prefactor : float
        Multiplies every result. With the default 1 each band holds one
        state over the zone (volume 1 in reduced coordinates); e.g.
        :math:`V_\text{BZ}/(2\pi)^3` gives states per unit volume.
    max_depth : int
        Octant (in two dimensions, quadrant) subdivision depth for cubes
        where no axis can be certified monotone (only next to critical
        points of a band).
    num_threads : int
        OpenMP threads; 0 means OpenMP's default.
    mask : (n_bands, Na, Nb, Nc), (n_bands, Na, Nb) or (n_bands, N) bool, optional
        Integrate only the selected (band, cube) pairs (in two dimensions,
        (band, square), in one (band, segment), segment i joining nodes i
        and i + 1).
"""


def band_dos(
    grid: BandGrid,
    energies,
    *,
    degeneracy: float = 1.0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    num_threads: int = 0,
    mask: np.ndarray | None = None,
) -> BandDos:
    r"""The DOS path: :math:`N(E)` and :math:`g(E) = dN/dE` for every band
    of ``grid``.

    Cheaper than :func:`band_greens`: no :math:`\re G`, and no work at all
    at the energies a region's bands do not reach.
    """
    return _band_path(
        False,
        grid,
        energies,
        degeneracy,
        volume_prefactor,
        max_depth,
        num_threads,
        mask,
    )


def band_greens(
    grid: BandGrid,
    energies,
    *,
    degeneracy: float = 1.0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    num_threads: int = 0,
    mask: np.ndarray | None = None,
) -> BandGreens:
    r"""The Green's-function path: :math:`G(E) = \re G(E) + i \im G(E)`,
    :math:`\im G = -\pi g`, for every band of ``grid``, with

    .. math::

        \re G_n(E) = \PV \int \frac{d^3k}{E - E_n(\mathbf k)}

    computed directly.
    """
    return _band_path(
        True,
        grid,
        energies,
        degeneracy,
        volume_prefactor,
        max_depth,
        num_threads,
        mask,
    )


@dataclass(frozen=True)
class BandDeltaWeights:
    r"""The delta-function weights of the bands at the nodes: for each
    energy :math:`E`, the nonnegative :math:`w_{nm}(E)` such that

    .. math::

        \int f_n(\mathbf k) \, \delta(E - E_n(\mathbf k)) \, d^3k
        = \sum_m w_{nm}(E) \, f_n(\mathbf k_m)

    for any :math:`f_n` interpolated trilinearly from its node values
    (bilinearly, and :math:`d^2k`, on a two-dimensional grid): the
    quadrature weights of a delta function with no smearing. The entries of
    energy ``w`` are ``start[w]:start[w + 1]``, sorted by band and node;
    entry ``e`` is the weight ``value[e]`` of band ``band[e]`` at node
    ``node[e]`` = (i, j, k), or (i, j). Summed over the nodes they are the
    band's :math:`g(E)` from :func:`band_dos`."""

    energies: np.ndarray
    start: np.ndarray
    band: np.ndarray
    node: np.ndarray
    value: np.ndarray

    def dense(self, n_bands: int, shape) -> np.ndarray:
        """The weights as a dense (n_energies, n_bands, Na, Nb[, Nc])
        array."""
        out = np.zeros((len(self.energies), n_bands) + tuple(shape))
        w = np.repeat(np.arange(len(self.energies)), np.diff(self.start))
        out[(w, self.band) + tuple(self.node.T)] = self.value
        return out


def band_delta_weights(
    grid: BandGrid,
    energies,
    *,
    degeneracy: float = 1.0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    num_threads: int = 0,
    mask: np.ndarray | None = None,
) -> BandDeltaWeights:
    r"""The delta-function weights of every band of ``grid`` (three- or
    two-dimensional) at its nodes (see :class:`BandDeltaWeights`), at the
    given energies.
    """
    if grid.dim == 1:
        raise InvalidInput(
            "band_delta_weights needs a three- or two-dimensional grid"
        )
    energies = np.ascontiguousarray(energies, dtype=np.float64)
    start, band, node, value = _core.band_delta_weights(
        grid.values,
        grid.gradients,
        energies,
        None if mask is None else np.ascontiguousarray(mask, dtype=np.uint8),
        max_depth,
        volume_prefactor,
        degeneracy,
        num_threads,
    )
    node = np.stack(np.unravel_index(node, grid.shape), axis=-1)
    return BandDeltaWeights(energies, start, band, node, value)


@dataclass(frozen=True)
class BandVelocityDos:
    r"""The velocity-weighted density of states of :func:`band_velocity_dos`:
    per band :math:`n`, the symmetric tensor

    .. math::

        M^{(n)}_{ab}(E) = \int v_a v_b \, \delta(E - E_n) \, d^d u

    with :math:`v = \partial E_n/\partial \mathbf u` in reduced coordinates
    or, if a lattice was given, :math:`v = \nabla_{\mathbf k} E_n` (``k`` in
    radians per length, :math:`\mathbf k = 2\pi \mathbf q`), in the units set
    by ``volume_prefactor`` and ``degeneracy``. ``tensor`` has shape
    (n_bands, d, d, n_energies); ``dos`` is :math:`g(E)` from the same
    quadrature points."""

    energies: np.ndarray
    tensor: np.ndarray
    dos: BandResolved
    cartesian: bool
    labels: tuple[str, ...] | None = None

    @property
    def total(self) -> np.ndarray:
        """The tensor summed over bands, (d, d, n_energies)."""
        return self.tensor.sum(axis=0)

    @property
    def trace(self) -> BandResolved:
        r"""The trace :math:`\int |v|^2 \delta(E - E_n)`, per band and in
        total (with a lattice in three dimensions, three times the transport
        distribution of an isotropic crystal)."""
        return BandResolved(np.trace(self.tensor, axis1=1, axis2=2))


def band_velocity_dos(
    grid: BandGrid,
    energies,
    *,
    lattice=None,
    degeneracy: float = 1.0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    num_threads: int = 0,
    mask: np.ndarray | None = None,
) -> BandVelocityDos:
    r"""The velocity-weighted density of states (see
    :class:`BandVelocityDos`), for example the transport distribution
    :math:`\Xi(E) = \frac13 \sum_n \int |\nabla_{\mathbf k} E_n|^2
    \delta(E - E_n)` of an isotropic crystal.

    The velocity at each quadrature point of :math:`\delta(E - E_n)` (those
    of the :math:`g` of :func:`band_dos`) is the gradient of the band's own
    patch there, accurate to one order less than the patch itself where the
    band is smooth; across a crossing of sorted bands, the patch, and with it
    its gradient, smooths over the kink.

    The library works in reduced coordinates and returns
    :math:`\partial E/\partial \mathbf u`. With ``lattice``, the direct
    lattice vectors as rows, (d, d) for a d-dimensional grid (the in-plane
    vectors of a layer, the period of a wire), the tensor is converted to
    Cartesian :math:`\nabla_{\mathbf k} E` exactly, after the integration:
    :math:`A^T M A / (2\pi)^2`, since :math:`\partial E/\partial u_a = 2\pi\,
    \mathbf b_a \cdot \nabla_{\mathbf k} E` with :math:`\mathbf a_a \cdot
    \mathbf b_b = \delta_{ab}`, that is, :math:`\nabla_{\mathbf k} E = A^T
    \partial E/\partial \mathbf u / 2\pi`.
    """
    energies = np.ascontiguousarray(energies, dtype=np.float64)
    comps, dos = _core.band_velocity_dos(
        grid.values,
        grid.gradients[..., 0] if grid.dim == 1 else grid.gradients,
        energies,
        None if mask is None else np.ascontiguousarray(mask, dtype=np.uint8),
        max_depth,
        volume_prefactor,
        degeneracy,
        num_threads,
    )
    d = grid.dim
    index = {
        3: ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)),
        2: ((0, 0), (1, 1), (0, 1)),
        1: ((0, 0),),
    }[d]
    tensor = np.zeros((grid.n_bands, d, d, len(energies)))
    for c, (a, b) in enumerate(index):
        tensor[:, a, b] = comps[:, c]
        tensor[:, b, a] = comps[:, c]
    if lattice is not None:
        A = np.asarray(lattice, dtype=np.float64)
        if A.shape != (d, d):
            raise InvalidInput(
                f"lattice must have shape ({d}, {d}) for a {d}-dimensional "
                "grid (the direct lattice vectors as rows)"
            )
        tensor = np.einsum("ai,nabw,bj->nijw", A, tensor, A) / (2 * np.pi) ** 2
    return BandVelocityDos(
        energies, tensor, BandResolved(dos), lattice is not None, grid.labels
    )


def _append_doc(f, *parts):
    """Append the shared sections `parts` (indented by four spaces) to the
    docstring of `f`, both without their indentation: Python 3.13 and later
    strip it from `f.__doc__` when compiling, earlier versions do not."""
    f.__doc__ = (
        inspect.cleandoc(f.__doc__) + "\n" + textwrap.dedent("".join(parts))
    )


_append_doc(band_dos, _OPTIONS_DOC)
_append_doc(band_greens, _OPTIONS_DOC)
_append_doc(band_delta_weights, _OPTIONS_DOC)
_append_doc(band_velocity_dos, _OPTIONS_DOC)


def band_patches(grid: BandGrid, which=None) -> np.ndarray:
    r"""The tricubic patches :func:`band_dos` and :func:`band_greens`
    integrate, as power-basis coefficients ``c[i, j, k]`` of
    :math:`x^i y^j z^k` in cube-local coordinates :math:`[0, 1]^3`: for the
    (band, i, j, k) rows of ``which`` (m, 4), shape (m, 4, 4, 4); by default
    for every band and cube, shape (n_bands, Na, Nb, Nc, 4, 4, 4). Three
    dimensions only."""
    if grid.dim != 3:
        raise InvalidInput("band_patches needs a three-dimensional grid")
    if which is not None:
        return _core.band_patches(
            grid.values, grid.gradients, np.asarray(which, dtype=np.int64)
        )
    idx = np.indices((grid.n_bands,) + grid.shape).reshape(4, -1).T
    return _core.band_patches(grid.values, grid.gradients, idx).reshape(
        (grid.n_bands,) + grid.shape + (4, 4, 4)
    )
