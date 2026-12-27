r"""
The delta-function weights of three-phonon processes, with no smearing.

For an incoming phonon at the grid node :math:`\mathbf q` and a sign
:math:`s = \pm 1`, energy conservation in the processes with a second
phonon of band :math:`j` at :math:`\mathbf q'` and a third of band :math:`k`
at :math:`\mathbf q + s \mathbf q'` reads :math:`\omega = E_{jk}(\mathbf
q')`, with the composite band

.. math::

    E_{jk}(\mathbf q') = \omega_k(\mathbf q + s \mathbf q')
                         - s\, \omega_j(\mathbf q')

(:math:`s = +1`: absorption, :math:`s = -1`: emission). The composite bands
are integrated band by band, except in the cubes around the cones of the
acoustic branches at :math:`\Gamma`, which are integrated in pyramid
coordinates from the polynomial model of the acoustic block (see
``three_phonon.hpp``). On a two-dimensional grid (a layer), the squares
around the cones are split into triangles, the acoustic branches come from
the layer's models at :math:`\Gamma` (``n_flexural`` of them flexural), and
with the grid's ``mirror`` the composite bands are built from the bands
sorted within its sectors. The work is done by the C++ core.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _core
from .exceptions import InvalidInput
from .grid import PhononGrid


@dataclass(frozen=True)
class ThreePhononWeights:
    r"""The weights of the processes of one incoming node and sign: for
    each frequency :math:`\omega`, the nonnegative :math:`w_{jkm}(\omega)`
    such that

    .. math::

        \int f_{jk}(\mathbf q') \, \delta(\omega - E_{jk}(\mathbf q')) \,
        d^3q' = \sum_m w_{jkm}(\omega) \, f_{jk}(\mathbf q'_m)

    for any :math:`f_{jk}` interpolated trilinearly from its node values
    (the zone has volume 1, times ``volume_prefactor``; in two dimensions,
    :math:`d^2q'` and bilinear interpolation). The entries of frequency
    ``w`` are ``start[w]:start[w + 1]``, sorted by bands and node; entry
    ``e`` is the weight ``value[e]`` of the second phonon of band
    ``second[e]`` at node ``node[e]`` = (i, j, k), or (i, j), and the third
    of band ``third[e]``. Also the cells around the cones (built, and
    integrated) and the relative RMS misfit of the acoustic models."""

    omega: np.ndarray
    q: tuple[int, ...]
    sign: int
    start: np.ndarray
    second: np.ndarray
    third: np.ndarray
    node: np.ndarray
    value: np.ndarray
    n_cone_cells: int
    n_cone_cells_integrated: int
    model_residual: float

    def dense(self, n_bands: int, shape) -> np.ndarray:
        """The weights as a dense (n_omega, n_bands, n_bands, Na, Nb[, Nc])
        array."""
        out = np.zeros((len(self.omega), n_bands, n_bands) + tuple(shape))
        w = np.repeat(np.arange(len(self.omega)), np.diff(self.start))
        out[(w, self.second, self.third) + tuple(self.node.T)] = self.value
        return out


def acoustic_velocity_box(grid: PhononGrid, radius: int = 2) -> np.ndarray:
    r"""The block of the three lowest bands of the velocity matrices of
    ``grid`` at the nodes within ``radius`` steps of :math:`\Gamma`, in the
    layout of :class:`ThreePhononIntegrator`: in three dimensions (radius
    2), (5, 5, 5, 3, 3, 3), element (i, j, k, a, m, n) at the node
    :math:`\Gamma` + (i - 2, j - 2, k - 2); in two, (2r + 1, 2r + 1, 2, 3,
    3), element (i, j, a, m, n) at :math:`\Gamma` + (i - r, j - r)."""
    if grid.velocity_matrices is None:
        raise InvalidInput("the velocity matrices are needed")
    if grid.dim == 3 and radius != 2:
        raise InvalidInput("in three dimensions the radius is 2")
    if grid.dim not in (2, 3) or radius < 1:
        raise InvalidInput(
            "a two- or three-dimensional grid and a radius >= 1"
        )
    shape = np.array(grid.shape)
    g = np.rint(-np.array(grid.offset) * shape).astype(int)
    if not np.allclose(g, -np.array(grid.offset) * shape, atol=1e-9):
        raise InvalidInput("Gamma is not a node of the grid")
    idx = [
        (g[a] + np.arange(-radius, radius + 1)) % shape[a]
        for a in range(grid.dim)
    ]
    return np.ascontiguousarray(
        grid.velocity_matrices[np.ix_(*idx)][..., :3, :3]
    )


def _result(r, omega, q, sign, shape) -> ThreePhononWeights:
    node = np.stack(np.unravel_index(r["node"], shape), axis=-1)
    return ThreePhononWeights(
        omega,
        q,
        int(sign),
        r["start"],
        r["second"],
        r["third"],
        node,
        r["value"],
        int(r["n_cone_cells"]),
        int(r["n_cone_cells_integrated"]),
        float(r["model_residual"]),
    )


class ThreePhononIntegrator:
    r"""The grid prepared once for many incoming nodes and signs: the
    frequencies, their patches and the models of the acoustic bands around
    :math:`\Gamma`.

    Parameters
    ----------
    grid : PhononGrid
        Three- or two-dimensional, :math:`W = \omega^2`, its gradients and
        the eigenvectors, on a grid through :math:`\Gamma` (in two
        dimensions, with the grid's ``mirror`` if it has one).
    acoustic_velocities : array_like, optional
        The block of the three lowest bands of the velocity matrices, in the
        basis of the grid's eigenvectors, at the nodes around
        :math:`\Gamma` (see :func:`acoustic_velocity_box`): (5, 5, 5, 3, 3,
        3) in three dimensions, (2r + 1, 2r + 1, 2, 3, 3) in two (r is then
        the acoustic models' window); by default taken from the grid's
        velocity matrices. Nothing else of those is read.
    max_depth, cone_panels, volume_prefactor, num_threads, n_flexural
        As for :func:`three_phonon_weights`.
    gamma_acoustic_radius : int
        Two dimensions, without ``acoustic_velocities``: the window around
        :math:`\Gamma` from which to take them.
    nonanalytic_at_gamma, acoustic_block : bool
        As for :func:`three_phonon_weights`.
    """

    def __init__(
        self,
        grid: PhononGrid,
        acoustic_velocities=None,
        *,
        max_depth: int = 6,
        cone_panels: int = 10,
        volume_prefactor: float = 1.0,
        num_threads: int = 0,
        n_flexural: int = 0,
        gamma_acoustic_radius: int = 2,
        nonanalytic_at_gamma: bool = False,
        acoustic_block: bool = True,
    ):
        if grid.dim not in (2, 3):
            raise InvalidInput(
                "three-phonon weights need a three- or two-dimensional grid"
            )
        if grid.dim == 2 and not acoustic_block:
            raise InvalidInput(
                "acoustic_block=False needs a three-dimensional grid"
            )
        if grid.eigenvectors is None:
            raise InvalidInput("three-phonon weights need the eigenvectors")
        if acoustic_velocities is None:
            acoustic_velocities = acoustic_velocity_box(
                grid, gamma_acoustic_radius
            )
        acoustic_velocities = np.asarray(
            acoustic_velocities, dtype=np.complex128
        )
        self._shape = grid.shape
        options = dict(
            max_depth=max_depth,
            cone_panels=cone_panels,
            volume_prefactor=volume_prefactor,
            num_threads=num_threads,
            nonanalytic_at_gamma=bool(nonanalytic_at_gamma),
        )
        if grid.dim == 3:
            self._core = _core.ThreePhononIntegrator(
                grid.values,
                grid.gradients,
                grid.eigenvectors,
                acoustic_velocities,
                grid.offset,
                acoustic_block=bool(acoustic_block),
                **options,
            )
        else:
            self._core = _core.ThreePhononIntegrator2D(
                grid.values,
                grid.gradients,
                grid.eigenvectors,
                acoustic_velocities,
                grid.mirror,
                tuple(grid.offset),
                n_flexural=int(n_flexural),
                **options,
            )

    @property
    def model_residual(self) -> float:
        """Relative RMS misfit of the acoustic models (the largest)."""
        return self._core.model_residual

    @property
    def warnings(self) -> tuple[str, ...]:
        """What the acoustic models found, and the acoustic bands at
        Gamma if the input does not have them ~0 there."""
        return tuple(self._core.warnings)

    @property
    def notes(self) -> tuple[str, ...]:
        """What the input held where it was overridden: the acoustic
        bands' frequencies at Gamma, set to 0."""
        return tuple(self._core.notes)

    def weights(self, q, sign: int, omega) -> ThreePhononWeights:
        """The weights of the incoming node ``q`` with ``sign`` +1 or -1 at
        the frequencies ``omega`` (see :class:`ThreePhononWeights`)."""
        omega = np.ascontiguousarray(omega, dtype=np.float64)
        q = tuple(int(x) for x in q)
        r = self._core.weights(q, int(sign), omega)
        return _result(r, omega, q, sign, self._shape)


def three_phonon_weights(
    grid: PhononGrid,
    q,
    sign: int,
    omega,
    *,
    max_depth: int = 6,
    cone_panels: int = 10,
    volume_prefactor: float = 1.0,
    num_threads: int = 0,
    n_flexural: int = 0,
    gamma_acoustic_radius: int = 2,
    nonanalytic_at_gamma: bool = False,
    acoustic_block: bool = True,
) -> ThreePhononWeights:
    r"""The weights of the three-phonon processes of the incoming node
    ``q`` (grid indices) with ``sign`` +1 (absorption) or -1 (emission), at
    the frequencies ``omega`` (see :class:`ThreePhononWeights`).

    Parameters
    ----------
    grid : PhononGrid
        Three- or two-dimensional, :math:`W = \omega^2` and its gradients,
        with the eigenvectors and the velocity matrices (for the acoustic
        models around :math:`\Gamma`), on a grid through :math:`\Gamma`. In
        two dimensions, the grid's ``mirror`` (if any) makes the composite
        bands from the bands sorted within its sectors.
    q : (3,) or (2,) int
    sign : +1 or -1
    omega : array_like, 1-D
        The frequencies of the incoming phonon at which to compute weights.
    max_depth : int
        Subdivision depth of the certified quadrature.
    cone_panels : int
        Radial panels of the pyramids (triangles) around a cone.
    volume_prefactor : float
        Multiplies every weight.
    num_threads : int
        OpenMP threads; 0 means OpenMP's default.
    n_flexural : int
        Two dimensions: the flexural acoustic bands (a layer's ZA: 1),
        modeled with no terms of degree 2.
    gamma_acoustic_radius : int
        Two dimensions: the acoustic models' window, in steps around
        :math:`\Gamma`.
    nonanalytic_at_gamma : bool
        For bands non-analytic at :math:`\Gamma` (polar crystals), as for
        the phonon functions. Within two steps of the nodes where a band
        outside the acoustic block has :math:`\Gamma` as its argument, each
        composite band takes that band's direction-dependent part, and the
        remainder goes through the patches as elsewhere; not where that
        region meets an acoustic cone (with ``acoustic_block``) or the
        other such region.
    acoustic_block : bool
        Three dimensions: whether the acoustic branches around their cones
        come from the model of the acoustic block, which must be isolated
        from the other bands within two steps of :math:`\Gamma`. If false,
        every cube goes through the per-band patches, which smooth the cones
        over, and the bands around :math:`\Gamma` may cross.
    """
    if grid.dim not in (2, 3):
        raise InvalidInput(
            "three-phonon weights need a three- or two-dimensional grid"
        )
    if grid.dim == 2 and not acoustic_block:
        raise InvalidInput(
            "acoustic_block=False needs a three-dimensional grid"
        )
    if grid.eigenvectors is None or grid.velocity_matrices is None:
        raise InvalidInput(
            "three-phonon weights need the eigenvectors and the velocity "
            "matrices"
        )
    omega = np.ascontiguousarray(omega, dtype=np.float64)
    q = tuple(int(x) for x in q)
    options = dict(
        max_depth=max_depth,
        cone_panels=cone_panels,
        volume_prefactor=volume_prefactor,
        num_threads=num_threads,
        nonanalytic_at_gamma=bool(nonanalytic_at_gamma),
    )
    if grid.dim == 3:
        r = _core.three_phonon_weights(
            grid.values,
            grid.gradients,
            grid.eigenvectors,
            grid.velocity_matrices,
            grid.offset,
            q,
            int(sign),
            omega,
            acoustic_block=bool(acoustic_block),
            **options,
        )
    else:
        r = _core.three_phonon_weights_2d(
            grid.values,
            grid.gradients,
            grid.eigenvectors,
            grid.velocity_matrices,
            grid.mirror,
            tuple(grid.offset),
            q,
            int(sign),
            omega,
            n_flexural=int(n_flexural),
            gamma_acoustic_radius=int(gamma_acoustic_radius),
            **options,
        )
    return _result(r, omega, q, sign, grid.shape)
