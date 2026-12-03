"""
The band structure on its periodic grid: :class:`BandGrid` for any band
structure, and :class:`PhononGrid`, phonon bands (W = omega^2) with the
eigenvectors and velocity matrices the joint treatments need.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .exceptions import InvalidInput


@dataclass(frozen=True)
class BandGrid:
    r"""A band structure (phonons, electrons, ...) on a periodic grid over the
    Brillouin zone, in three, two or one dimensions (the dimension is that of
    ``values``, after the band axis).

    The arrays are read in place by the C++ core, whatever their memory
    layout (C or Fortran order, or strided views).

    Parameters
    ----------
    values : array_like, shape (n_bands, Na, Nb, Nc), (n_bands, Na, Nb) or (n_bands, N)
        :math:`E_n` at the nodes :math:`\mathbf u = (i/N_a, j/N_b, k/N_c)`
        (in two dimensions :math:`(i/N_a, j/N_b)`, in one :math:`u = i/N`)
        (plus any constant offset) of the fundamental
        domain: no periodic image at :math:`u = 1`. The sizes may differ.
        Bands are taken as given at every node (normally sorted by value).
    gradients : array_like, shape values.shape + (d,)
        :math:`\partial E_n/\partial u_a`, derivatives with respect to the
        reduced coordinates; from Cartesian ones,
        :math:`\partial E/\partial u_a = \nabla_{\mathbf k} E \cdot
        \mathbf b_a` with :math:`\mathbf b_a` the reciprocal lattice
        vectors. In one dimension, shape (n_bands, N) is accepted too.
    labels : sequence of str, optional
        A name per band, for bookkeeping only.
    """

    values: np.ndarray
    gradients: np.ndarray
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64)
        gradients = np.asarray(self.gradients, dtype=np.float64)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "gradients", gradients)
        if values.ndim not in (2, 3, 4):
            raise InvalidInput(
                "values must have shape (n_bands, Na, Nb, Nc), (n_bands, Na, "
                f"Nb) or (n_bands, N); got {values.shape}"
            )
        d = values.ndim - 1
        if d == 1 and gradients.shape == values.shape:
            gradients = gradients[..., np.newaxis]
            object.__setattr__(self, "gradients", gradients)
        if gradients.shape != values.shape + (d,):
            raise InvalidInput(
                f"gradients must have shape {values.shape + (d,)}; got {gradients.shape}"
            )
        if self.labels is not None:
            if len(self.labels) != values.shape[0]:
                raise InvalidInput(
                    f"{len(self.labels)} labels for {values.shape[0]} bands"
                )
            object.__setattr__(self, "labels", tuple(self.labels))

    @property
    def n_bands(self) -> int:
        """The number of bands."""
        return self.values.shape[0]

    @property
    def dim(self) -> int:
        """The dimension of the zone: 3, 2 or 1."""
        return self.values.ndim - 1

    @property
    def shape(self) -> tuple[int, ...]:
        """(Na, Nb, Nc), (Na, Nb) or (N,)."""
        return tuple(int(n) for n in self.values.shape[1:])

    @property
    def spacings(self) -> np.ndarray:
        r""":math:`(1/N_a, 1/N_b, 1/N_c)`, :math:`(1/N_a, 1/N_b)` or
        :math:`(1/N,)`."""
        return 1.0 / np.array(self.shape, dtype=float)

    @property
    def cube_volume(self) -> float:
        r"""One cube's volume, :math:`1/(N_a N_b N_c)` (the zone has volume
        1); in two dimensions a square's area, :math:`1/(N_a N_b)`, and in
        one a segment's length, :math:`1/N`."""
        return 1.0 / float(np.prod(self.shape))


@dataclass(frozen=True)
class PhononGrid(BandGrid):
    r"""Phonon bands on a periodic grid: a :class:`BandGrid` of
    :math:`W = \omega^2` (sorted by value at each node) plus what the joint
    treatments of touching bands need.

    Parameters
    ----------
    values, gradients, labels
        As for :class:`BandGrid` (W and its reduced-coordinate gradients).
    eigenvectors : array_like, shape (Na, Nb, Nc, n, n), optional
        Eigenvectors of the dynamical matrix at the nodes, as columns in the
        order of ``values`` (``numpy.linalg.eigh`` convention), in a gauge
        periodic in reduced coordinates (see
        :func:`tres_serols.remove_position_phases`). Needed for the
        pair treatment and the :math:`\Gamma` treatment.
    velocity_matrices : array_like, shape (Na, Nb, Nc, 3, n, n), optional
        :math:`U^\dagger (\partial D/\partial u_a) U` at the nodes: the
        dynamical matrix's derivatives
        with respect to the reduced coordinates, in the eigenbasis given by
        ``eigenvectors`` and in the same gauge (see
        :func:`tres_serols.velocity_matrices_to_periodic_gauge`).
        Only the blocks' own elements are read. Makes the blocks' gradients
        exact instead of finite differences; needed for the :math:`\Gamma`
        treatment.
    offset : float or (d,) array_like, default 0
        Reduced coordinates of node (0, 0, 0) (locates :math:`\Gamma`).
    mirror : array_like, shape (n, n), optional
        Two dimensions only: the horizontal mirror's representation on the
        modes, real (see :func:`tres_serols.layer_mirror`). The bands are
        then sorted within its even and odd sectors, which cross each
        other exactly; needs the eigenvectors, best with the velocity
        matrices.

    In two dimensions (``values`` of shape (n_bands, Na, Nb)), the
    eigenvectors and velocity matrices, if given, have shapes (Na, Nb, n, n)
    and (Na, Nb, 2, n, n); in one (``values`` of shape (n_bands, N)), the
    eigenvectors have shape (N, n, n), and the velocity matrices are not
    used (the bands are integrated one by one, with no blocks).
    """

    eigenvectors: np.ndarray | None = None
    velocity_matrices: np.ndarray | None = None
    offset: float | tuple[float, ...] = 0.0
    #: two dimensions: the horizontal mirror's representation on the modes,
    #: (n, n) real (see :func:`tres_serols.layer_mirror`); the bands are then
    #: sorted within its even and odd sectors, which cross each other
    #: exactly (needs the eigenvectors, best with the velocity matrices)
    mirror: np.ndarray | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("eigenvectors", "velocity_matrices"):
            a = getattr(self, name)
            if a is not None:
                object.__setattr__(
                    self, name, np.asarray(a, dtype=np.complex128)
                )
        if self.mirror is not None:
            if self.dim != 2:
                raise InvalidInput("a mirror applies to two-dimensional grids")
            object.__setattr__(
                self, "mirror", np.asarray(self.mirror, dtype=np.float64)
            )
        object.__setattr__(
            self,
            "offset",
            tuple(
                float(x)
                for x in np.broadcast_to(
                    np.asarray(self.offset, dtype=float), (self.dim,)
                )
            ),
        )
