"""
Phonon spectra with the joint treatment of touching bands (the C++ driver,
``tres_serols/phonons.hpp``): the per-band engine everywhere, except

- where two adjacent bands touch on an extended set (a line or surface of
  degeneracy): the pair goes through its effective 2x2 block in those
  cubes;
- optionally, around Gamma: the three acoustic bands go through their
  effective 3x3 block.

The article derives both treatments. The paths, each costing only what it
returns:

- :func:`phonon_dos`, in the frequency omega: N(omega) and the density of
  states g(omega);
- :func:`phonon_greens`, in W = omega^2: the Green's function
  G(W) = Re G(W) + i Im G(W);
- :func:`phonon_velocity_dos`, :func:`phonon_pdos`,
  :func:`phonon_greens_matrix` and :func:`phonon_delta_weights`: the
  velocity-weighted DOS, the projected DOS, the Green's function of a
  supercell and the delta-function weights at the nodes.

>>> from tres_serols import PhononGrid, phonon_dos, phonon_greens
>>> grid = PhononGrid(W, grad_W, eigenvectors=U, velocity_matrices=V)
>>> d = phonon_dos(grid, omega, gamma_acoustic_radius=2)
>>> g = phonon_greens(grid, W_query, gamma_acoustic_radius=2)
>>> print(d.summary()); d.dos.total, g.re_g.per_channel, g.channel_labels
"""

from __future__ import annotations

import dataclasses
import sys
import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import _core
from ._degeneracy import ChannelPlan, DegeneracyReport
from .exceptions import InvalidInput, TresSerolsWarning
from .grid import PhononGrid
from .spectra import _append_doc


@dataclass(frozen=True)
class ChannelResolved:
    """A quantity per channel, ``per_channel`` (n_channels, n), and its sum
    over channels, ``total`` (n,)."""

    per_channel: np.ndarray

    @property
    def total(self) -> np.ndarray:
        """The sum over channels."""
        return self.per_channel.sum(axis=0)


@dataclass(frozen=True)
class AcousticModel:
    r"""The model of one acoustic band near :math:`\Gamma` (one and two
    dimensions), on the window :math:`|u_a - u_{\Gamma,a}| \le u_{\max,a}`.

    In one dimension :math:`W(u) = a_1 u^2 + a_2 u^4 + a_3 u^6 + a_4 u^8`
    and ``coefficients`` is :math:`(a_1, a_2, a_3, a_4)` (``degree`` 8).
    In two, :math:`W = \sum_k c_k\, x_1^{p_k} x_2^{d_k - p_k}` with
    :math:`x_a = (u_a - u_{\Gamma,a}) / u_{\max,a}`, the terms ordered by
    degree :math:`d = 2, 4, \ldots`, ``degree`` (4 or 8), and within a
    degree by decreasing :math:`p`; ``coefficients`` is :math:`(c_k)`.
    A flexural band has no terms of degree 2. ``misfit``: the
    root-mean-square misfit at the window's nodes, relative to :math:`W`
    at the window's edge (in two dimensions, its largest :math:`|W|`
    there).
    """

    band: int
    flexural: bool
    degree: int
    coefficients: tuple[float, ...]
    u_max: tuple[float, ...]
    misfit: float


@dataclass(frozen=True)
class JointAcousticModel:
    r"""The acoustic bands' joint model near :math:`\Gamma` (two
    dimensions): with the eigenvectors (``block``), their effective
    dynamical matrix; otherwise the coefficients of
    :math:`\det(W - H)`. ``degree``: the degree of :math:`\det(W -
    H)` along a ray; ``misfit`` as in :class:`AcousticModel`."""

    bands: tuple[int, ...]
    block: bool
    degree: int
    u_max: tuple[float, float]
    misfit: float


@dataclass(frozen=True)
class LowDimRun:
    """What the plan of a one- or two-dimensional run did.

    ``acoustic_models``: the per-band models at Gamma; ``acoustic_joint``:
    the acoustic bands' joint model (two dimensions), or None if they are
    modeled one by one; ``pair_squares``: the number of squares
    integrated through each touching pair's block, by pair (b, b + 1);
    ``sectors``: with a mirror (``PhononGrid.mirror``), where each sector
    after the first starts (the bands are numbered even sector first, each
    sector sorted by energy, labels ``even-k`` and ``odd-k``).
    """

    acoustic_models: tuple[AcousticModel, ...] = ()
    acoustic_joint: JointAcousticModel | None = None
    pair_squares: dict[tuple[int, int], int] = field(default_factory=dict)
    sectors: tuple[int, ...] = ()


@dataclass(frozen=True, kw_only=True)
class PhononRun:
    r"""What a run of either path did.

    ``channels``: a band on its own (in the cubes where it was integrated
    alone), a pair (in its block's cubes) or the acoustic bands (0, 1, 2)
    (in the :math:`\Gamma` treatment's cubes), sorted by (lowest band,
    size); the per-channel rows are partial and add up to the totals.
    ``stats`` holds the integration statistics of each block channel;
    ``warnings`` what may make the results unreliable (each also issued
    as a :class:`TresSerolsWarning`); ``notes`` what the input held where
    it was overridden (the acoustic bands' frequencies at
    :math:`\Gamma`, set to 0) and, in two dimensions, what the pairs'
    plan found and left per band; ``summary()`` describes what was
    detected and done. In one and two
    dimensions ``report`` and ``plan`` are None and ``lowdim`` describes
    the plan (:class:`LowDimRun`); the channels are the bands, and in two
    dimensions also the acoustic bands in their joint model's window at
    :math:`\Gamma` and each pair of bands that touch in its block's
    squares. In three dimensions ``lowdim`` is None.
    """

    channels: tuple[tuple[int, ...], ...]
    channel_labels: tuple[str, ...]
    report: DegeneracyReport | None
    plan: ChannelPlan | None
    stats: dict = field(repr=False)
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    lowdim: LowDimRun | None = None
    _summary: str = field(default="", repr=False)

    @property
    def n_bands(self) -> int:
        """The number of bands."""
        return sum(1 for c in self.channels if len(c) == 1)

    def summary(self) -> str:
        """What was detected and done: the diagnosis, the plan, any notes
        and any warnings."""
        return self._summary


@dataclass(frozen=True, kw_only=True)
class PhononDos(PhononRun):
    r"""The DOS path, in the frequency :math:`\omega` (:math:`W = \omega^2`;
    negative :math:`\omega` for imaginary modes): :math:`N(\omega)` and
    :math:`g(\omega) = dN/d\omega` per channel."""

    omega: np.ndarray
    N: ChannelResolved
    dos: ChannelResolved

    def sum_rule_error(self) -> float:
        r""":math:`\lvert N_\text{total}(\omega_\text{max}) -
        n_\text{bands}\rvert` at the largest :math:`\omega` (with
        ``volume_prefactor`` 1, when it lies above every band)."""
        i = int(np.argmax(self.omega))
        return float(abs(self.N.total[i] - self.n_bands))


@dataclass(frozen=True, kw_only=True)
class PhononGreens(PhononRun):
    r"""The Green's-function path, in :math:`W = \omega^2`: :math:`\re G(W)`
    and :math:`\im G(W) = -\pi g_W(W)` per channel."""

    W: np.ndarray
    re_g: ChannelResolved
    im_g: ChannelResolved


@dataclass(frozen=True, kw_only=True)
class PhononVelocityDos(PhononRun):
    r"""The velocity-weighted DOS path, in :math:`\omega`: per channel the
    symmetric tensor

    .. math::

        M_{ab}(\omega) = \sum_\lambda \int v_a v_b \,
        \delta(\omega - \omega_\lambda) \, d^3u,

    over the channel's modes, ``tensor`` (n_channels, d, d, n_omega) for a
    d-dimensional grid, with
    :math:`v = \partial\omega_\lambda/\partial\mathbf u` in reduced
    coordinates or, if a lattice was given, :math:`v = \nabla_{\mathbf
    k}\omega_\lambda` (:math:`\mathbf k = 2\pi\mathbf q`); and ``dos``,
    :math:`g(\omega)` from the same quadrature points (:class:`PhononDos`').
    Zero at :math:`\omega = 0`."""

    omega: np.ndarray
    tensor: np.ndarray
    dos: ChannelResolved
    cartesian: bool

    @property
    def total(self) -> np.ndarray:
        """The tensor summed over channels, (d, d, n_omega)."""
        return self.tensor.sum(axis=0)

    @property
    def trace(self) -> ChannelResolved:
        r""":math:`\int \lvert v\rvert^2 \delta(\omega - \omega_\lambda)`
        per channel and in total (with a lattice, three times the
        isotropic crystal's phonon transport distribution)."""
        return ChannelResolved(np.trace(self.tensor, axis1=1, axis2=2))


@dataclass(frozen=True, kw_only=True)
class PhononPdos(PhononRun):
    r"""The projected DOS path, in :math:`\omega`: ``pdos`` (n_modes,
    n_omega), per mode :math:`a` (a row of the eigenvectors)

    .. math::

        g_a(\omega) = 2 \lvert\omega\rvert \int \sum_n
        \lvert U_{an}(\mathbf{q}) \rvert^2 \,
        \delta(\omega^2 - W_n(\mathbf{q})) \, d^3q;

    the modes add up to the total DOS."""

    omega: np.ndarray
    pdos: np.ndarray

    @property
    def total(self) -> np.ndarray:
        """The sum over modes: the total DOS."""
        return self.pdos.sum(axis=0)


@dataclass(frozen=True, kw_only=True)
class PhononGreensMatrix(PhononRun):
    r"""The supercell Green's matrix path, in :math:`W = \omega^2`: per
    energy the :math:`(n L_1 L_2 L_3)^2` Hermitian matrices ``pv``
    and ``delta`` (n_W, dim, dim) of :math:`G = (W - D)^{-1} =
    \Gamma^{PV} - i \pi \Gamma^\delta` between the modes of the supercell
    (rows and columns: the cell :math:`(l_1, l_2, l_3)` in C order, then
    the mode):

    .. math::

        \Gamma_{(c a), (c' b)} = \int e^{2 \pi i \mathbf{q} \cdot
        (\mathbf{R}_c - \mathbf{R}_{c'})}
        [U K(W - \Lambda) U^\dagger]_{ab}(\mathbf{q}) \, d^3q,

    :math:`K = \mathrm{PV}\,1/x` or :math:`\delta(x)`."""

    W: np.ndarray
    supercell: tuple[int, ...]
    pv: np.ndarray
    delta: np.ndarray

    @property
    def greens(self) -> np.ndarray:
        r""":math:`G = \Gamma^{PV} - i \pi \Gamma^\delta` (n_W, dim,
        dim)."""
        return self.pv - 1j * np.pi * self.delta


@dataclass(frozen=True, kw_only=True)
class PhononDeltaWeights(PhononGreensMatrix):
    r"""The delta-function weights path, in :math:`W = \omega^2`: the
    one-cell ``pv`` and ``delta`` (n_W, n, n), as
    :class:`PhononGreensMatrix`, and the quadrature weights of
    :math:`\delta(W - D)` at the grid's nodes, with no smearing: per energy
    Hermitian band-space matrices :math:`\mathrm{Wt}_m` at the nodes
    :math:`m`, in the basis of the node's eigenvectors :math:`U_m`, such
    that for any matrix :math:`A` interpolated trilinearly between the
    nodes

    .. math::

        \int \mathrm{Tr}[A(\mathbf{q}) \, \delta(W - D(\mathbf{q}))] \,
        d^3q = \sum_m \mathrm{Tr}[\mathrm{Wt}_m U_m^\dagger A_m U_m].

    Stored sparsely: the entries of energy ``w`` are
    ``start[w]:start[w + 1]``; entry ``e`` is element ``(row[e], col[e])``
    of :math:`\mathrm{Wt}` at node ``node[e]`` (``(i, j, k)``, shape (nnz,
    3); on a two- or one-dimensional grid ``(i, j)`` or ``(i,)``), equal to
    ``value[e]``. In one and two dimensions the bands are integrated one
    by one, so only diagonal entries appear."""

    start: np.ndarray
    node: np.ndarray
    row: np.ndarray
    col: np.ndarray
    value: np.ndarray

    def dense(self, n_bands: int, shape) -> np.ndarray:
        """The weights as a dense complex (n_W, Na, Nb[, Nc], n_bands,
        n_bands) array, Wt[w, node] the band-space matrix at the node: for
        small grids only (silicon's 12^3 with 6 bands at 400 energies takes
        400 MB)."""
        out = np.zeros(
            (len(self.W),) + tuple(shape) + (n_bands, n_bands),
            dtype=np.complex128,
        )
        w = np.repeat(np.arange(len(self.W)), np.diff(self.start))
        node = self.node.reshape(len(self.node), -1)
        out[(w,) + tuple(node.T) + (self.row, self.col)] = self.value
        return out


@dataclass(frozen=True)
class PhononProgress:
    """The progress of a projected path (:func:`phonon_pdos`,
    :func:`phonon_greens_matrix`, :func:`phonon_delta_weights`), passed to
    their ``progress`` callable.

    ``stage`` is ``"setup"``; then, per chunk of energies, in three
    dimensions ``"Gamma model"`` (with the acoustic model at Γ) and
    ``"cubes"`` (every channel's cubes, slab by slab, each plane of nodes
    contracted once complete), in one and two ``"weights"`` and
    ``"contraction"``; and at the end ``"done"``. The energies are
    processed in ``n_chunks`` chunks (0 during the setup), of which
    ``chunk`` (0-based) is under way, after ``energies_done`` of the
    ``n_energies`` energies. ``fraction`` is the fraction of the work done,
    counted in cubes integrated in three dimensions and in energies in one
    and two (an estimate: cubes and energies differ in cost), and
    ``elapsed`` the seconds since the call started. ``str()`` gives a line
    such as ``tres_serols: cubes, chunk 2/4 (energies 2/5), 25.0 %, 1 h 02
    min elapsed, about 3 h 06 min left``."""

    stage: str
    chunk: int
    n_chunks: int
    energies_done: int
    n_energies: int
    fraction: float
    elapsed: float

    @property
    def remaining(self) -> float | None:
        """An estimate of the seconds left (elapsed time times the work
        left over the work done), or None before any work is done."""
        if self.fraction <= 0.0:
            return None
        return self.elapsed * (1.0 - self.fraction) / self.fraction

    def __str__(self) -> str:
        line = f"tres_serols: {self.stage}"
        if self.n_chunks > 0:
            line += (
                f", chunk {min(self.chunk + 1, self.n_chunks)}/"
                f"{self.n_chunks} (energies {self.energies_done}/"
                f"{self.n_energies})"
            )
        line += (
            f", {100.0 * self.fraction:.1f} %, "
            f"{_duration(self.elapsed)} elapsed"
        )
        if 0.0 < self.fraction < 1.0:
            line += f", about {_duration(self.remaining)} left"
        return line


def _duration(seconds: float) -> str:
    """'2 h 05 min', '4 min 10 s', '12 s' (as the C API's printer)."""
    t = round(max(seconds, 0.0))
    if t >= 3600:
        return f"{t // 3600} h {t % 3600 // 60:02} min"
    if t >= 60:
        return f"{t // 60} min {t % 60:02} s"
    return f"{t} s"


def _progress_callback(progress):
    """The core's progress callable (a dict per call) for ``progress``:
    None, True (a line to stderr per call) or a callable taking a
    :class:`PhononProgress`."""
    if progress is None or progress is False:
        return None
    if progress is True:

        def report(p):
            print(p, file=sys.stderr, flush=True)

    elif callable(progress):
        report = progress
    else:
        raise InvalidInput("progress must be None, a bool or a callable")
    return lambda d: report(PhononProgress(**d))


_PROGRESS_DOC = r"""    progress : bool or callable, optional
        True prints a line to stderr at the
        start of each stage of each chunk of energies and, within a stage,
        every ``progress_interval`` seconds; a callable is called then with
        a :class:`PhononProgress` instead, on the calling thread. An
        exception it raises stops the computation and propagates. Ctrl-C
        stops it as well, at the same moments, with or without
        ``progress``.
    progress_interval : float
        Seconds between reports within a stage (default 10).
"""


@dataclasses.dataclass(frozen=True)
class BlockOptions:
    r"""How the phonon functions detect touching bands and integrate the
    joint treatments (the touching pairs' 2x2 blocks, the acoustic bands'
    3x3 block at :math:`\Gamma`). The defaults suit most grids. In two
    dimensions ``alpha``, ``min_overlap`` and ``fd_order`` apply (to the
    touching pairs); in one, none.

    Parameters
    ----------
    alpha : float
        A cube goes through a pair's block when one of its corners lies
        within ``alpha`` cells of a detected contact (a point, a line or a
        surface where the two bands touch); 0 keeps every band on its own.
    max_point_span : int
        Contacts spanning at most this many nodes count as points (a Dirac
        cone, say); larger ones as extended (lines, surfaces).
    resolve_conflicts : bool
        Three dimensions only: a cube that needs two pairs sharing a band
        keeps the pair with the smaller gap at its corners (default);
        False integrates the three bands on their own there.
    min_overlap : float
        A block's cube keeps its treatment only if the block's subspace
        turns by less than :math:`\arccos(\texttt{min\_overlap})` between
        adjacent nodes of the cube's stencil, and by less than 84° (an
        overlap of 0.1) between the cube's first corner and its other
        corners; otherwise its bands go on their own there. The nodes of
        the stencil beyond the corners that fail the second test, where
        the block's frame is too poorly determined, are left out of its
        finite differences.
    fd_order : {2, 4}
        Finite-difference order of the blocks' gradients when the grid has
        no velocity matrices.
    pair_max_depth, acoustic_max_depth : int
        Octant subdivision depth of the pairs' and of the acoustic block's
        cubes.
    """

    alpha: float = 1.0
    max_point_span: int = 5
    resolve_conflicts: bool = True
    min_overlap: float = 0.5
    fd_order: int = 4
    pair_max_depth: int = 1
    acoustic_max_depth: int = 2


_OPTIONS_DOC = r"""
    Parameters
    ----------
    grid : PhononGrid
        :math:`W = \omega^2`, its gradients and, for the joint treatments, the
        eigenvectors (and velocity matrices) at the nodes. Without
        eigenvectors (or given a plain BandGrid) every band is integrated on
        its own (if some pair touches on an extended set, with a warning in
        three dimensions and a note in two).
    gamma_acoustic_radius : int, optional
        When given, the three acoustic bands (0, 1, 2) are integrated
        jointly through their effective 3×3 block around :math:`\Gamma`,
        instead of whatever the plan assigns them there: a polynomial model fitted to the
        grid data at the nodes within 2 steps of :math:`\Gamma`, integrated
        radially over the 64 cubes of that box, plus, for a radius
        :math:`\ge 2`, tricubic patches of the block in the cubes up to that
        many cubes from :math:`\Gamma`. Requires :math:`\Gamma` on a node
        (see ``grid.offset``), the eigenvectors and the velocity matrices.
        The acoustic bands are set to exactly 0 at :math:`\Gamma`, and the
        calculation stops (:class:`~tres_serols.GammaIsolationError`) if
        they are not isolated from the other bands at every node the
        treatment reads.
    nonanalytic_at_gamma : bool
        For bands non-analytic at :math:`\Gamma`, whose limit there
        depends on the direction (the non-analytic correction of polar
        crystals, in whatever scheme the data come from; in two dimensions
        their slope too). Over the cells within two steps of
        :math:`\Gamma`, every band but the acoustic ones (zero at
        :math:`\Gamma`) is taken as its direction-dependent part, from a
        fit in polar coordinates to the nodes within three steps, plus
        patches of the remainder; two adjacent bands go jointly through
        their 2×2 block where that fits them better. A band smooth at
        :math:`\Gamma` loses nothing; more than two bands degenerate there
        stay with the patches, with a warning. Needs :math:`\Gamma` as a
        node and at least 7 nodes along each axis. See the guide's section
        on polar crystals.
    volume_prefactor : float
        Multiplies every result (1: one state per band over the zone).
    max_depth : int
        Octant subdivision depth of the per-band cubes.
    allowed_pairs : sequence of (n, n + 1), optional
        Apply the pair treatment only to these pairs (an empty sequence:
        none).
    blocks : BlockOptions, optional
        How touching pairs are detected and the joint treatments
        integrated; the defaults suit most grids.
    num_threads : int
        OpenMP threads; 0 means OpenMP's default.
"""


def _acoustic_model(m):
    """An acoustic model from the core's dict (a in one dimension, c and
    the degree in two)."""
    one = "a" in m
    return AcousticModel(
        band=int(m["band"]),
        flexural=bool(m["flexural"]),
        degree=8 if one else int(m["degree"]),
        coefficients=tuple(float(c) for c in (m["a"] if one else m["c"])),
        u_max=tuple(float(u) for u in np.atleast_1d(m["u_max"])),
        misfit=float(m["misfit"]),
    )


def _joint_model(m):
    """The joint acoustic model from the core's dict, or None."""
    if m is None:
        return None
    return JointAcousticModel(
        bands=tuple(int(b) for b in m["bands"]),
        block=bool(m["block"]),
        degree=int(m["degree"]),
        u_max=tuple(float(u) for u in m["u_max"]),
        misfit=float(m["misfit"]),
    )


def _low_supercell(supercell, dim):
    """The supercell of a one- or two-dimensional path: dim sizes (an int
    in one dimension); the three-dimensional default (1, 1, 1) means a
    single cell."""
    sc = tuple(int(s) for s in np.atleast_1d(supercell))
    if sc == (1, 1, 1):
        sc = (1,) * dim
    if len(sc) != dim:
        raise InvalidInput(
            f"the supercell must have {dim} size{'s' if dim > 1 else ''} "
            f"on a {dim}-D grid"
        )
    return sc


def _run_low(
    path,
    grid,
    points,
    supercell,
    projected_memory_mb,
    gamma_acoustic_radius,
    flexural_bands,
    n_flexural,
    volume_prefactor,
    max_depth,
    num_threads,
    alpha,
    min_overlap,
    fd_order,
    allowed_pairs,
    progress,
    progress_interval,
    average_degenerate=True,
    degenerate_tolerance=1e-8,
    nonanalytic_at_gamma=False,
):
    """The one- and two-dimensional paths (phonons_1d.hpp,
    phonons_2d.hpp): the core's dict and the shared parts of the result."""
    kwargs = dict(
        eigenvectors=grid.eigenvectors,
        volume_prefactor=volume_prefactor,
        num_threads=num_threads,
        gamma_acoustic_radius=gamma_acoustic_radius,
        flexural_bands={int(b) for b in flexural_bands},
        n_flexural=int(n_flexural),
        projected_memory_mb=projected_memory_mb,
        progress=_progress_callback(progress),
        progress_interval=float(progress_interval),
        average_degenerate=bool(average_degenerate),
        degenerate_tolerance=float(degenerate_tolerance),
        nonanalytic_at_gamma=bool(nonanalytic_at_gamma),
    )
    if grid.dim == 1:
        r = getattr(_core, f"phonon_{path}_1d")(
            grid.values,
            grid.gradients[..., 0],
            grid.offset[0],
            points,
            supercell=supercell[0],
            **kwargs,
        )
    else:
        r = getattr(_core, f"phonon_{path}_2d")(
            grid.values,
            grid.gradients,
            tuple(grid.offset),
            points,
            max_depth=max_depth,
            velocity_matrices=grid.velocity_matrices,
            mirror=grid.mirror,
            supercell=supercell,
            alpha=alpha,
            min_overlap=min_overlap,
            fd_order=fd_order,
            allowed_pairs=(
                None
                if allowed_pairs is None
                else [tuple(p) for p in allowed_pairs]
            ),
            **kwargs,
        )
    channels = tuple(tuple(int(b) for b in c) for c in r["channels"])
    labels = grid.labels or tuple(f"band-{b}" for b in range(grid.n_bands))
    sectors = tuple(int(s) for s in r.get("sectors", ()))
    if sectors:
        # renumbered by sector: the energy-sorted labels no longer apply
        starts = (0,) + sectors
        stops = sectors + (grid.n_bands,)
        names = (
            ("even", "odd")
            if len(sectors) == 1
            else tuple(f"sector{k}" for k in range(len(starts)))
        )
        labels = tuple(
            f"{name}-{b - lo}"
            for name, lo, hi in zip(names, starts, stops)
            for b in range(lo, hi)
        )
    shared = dict(
        channels=channels,
        channel_labels=tuple("+".join(labels[b] for b in c) for c in channels),
        report=None,
        plan=None,
        stats={},
        warnings=tuple(r["warnings"]),
        notes=tuple(r["notes"]),
        _summary=r["summary"],
        lowdim=LowDimRun(
            acoustic_models=tuple(
                _acoustic_model(m) for m in r["acoustic_models"]
            ),
            acoustic_joint=_joint_model(r["acoustic_joint"]),
            pair_squares={
                (int(p[0]), int(p[1])): int(n)
                for p, n in r["pair_squares"].items()
            },
            sectors=sectors,
        ),
    )
    return r, shared


def _run(
    path,
    grid,
    points,
    *,
    supercell=(1, 1, 1),
    projected_memory_mb=512.0,
    progress=None,
    progress_interval=10.0,
    flexural_bands=(),
    n_flexural=0,
    average_degenerate=True,
    degenerate_tolerance=1e-8,
    nonanalytic_at_gamma=False,
    gamma_acoustic_radius,
    volume_prefactor,
    max_depth,
    allowed_pairs,
    blocks,
    num_threads,
):
    """The driver's path ("dos", "greens", "pdos", "greens_matrix",
    "delta_weights" or "velocity_dos") and
    the shared parts of its result."""
    b = BlockOptions() if blocks is None else blocks
    if not isinstance(b, BlockOptions):
        raise InvalidInput("blocks must be a BlockOptions")
    points = np.ascontiguousarray(points, dtype=np.float64)
    if not isinstance(grid, PhononGrid):  # a plain BandGrid: bands only
        grid = PhononGrid(grid.values, grid.gradients, grid.labels)
    if grid.dim < 3:
        supercell = _low_supercell(supercell, grid.dim)
        r, shared = _run_low(
            path,
            grid,
            points,
            supercell,
            projected_memory_mb,
            gamma_acoustic_radius,
            flexural_bands,
            n_flexural,
            volume_prefactor,
            max_depth,
            num_threads,
            b.alpha,
            b.min_overlap,
            b.fd_order,
            allowed_pairs,
            progress,
            progress_interval,
            average_degenerate,
            degenerate_tolerance,
            nonanalytic_at_gamma,
        )
        for w in r["warnings"]:
            warnings.warn(w, TresSerolsWarning, stacklevel=3)
        return _result(path, r, shared, points, grid.shape, supercell)
    if len(flexural_bands) > 0 or n_flexural != 0:
        raise InvalidInput(
            "flexural_bands and n_flexural apply in one and two dimensions "
            "only (no flexural branches in a bulk crystal)"
        )
    r = getattr(_core, "phonon_" + path)(
        grid.values,
        grid.gradients,
        grid.eigenvectors,
        grid.velocity_matrices,
        grid.offset,
        points,
        max_depth=max_depth,
        pair_max_depth=b.pair_max_depth,
        acoustic_max_depth=b.acoustic_max_depth,
        alpha=b.alpha,
        max_point_span=b.max_point_span,
        resolve_conflicts=b.resolve_conflicts,
        min_overlap=b.min_overlap,
        volume_prefactor=volume_prefactor,
        num_threads=num_threads,
        fd_order=b.fd_order,
        allowed_pairs=(
            None
            if allowed_pairs is None
            else [tuple(p) for p in allowed_pairs]
        ),
        gamma_acoustic_radius=gamma_acoustic_radius,
        supercell=tuple(int(s) for s in supercell),
        projected_memory_mb=projected_memory_mb,
        progress=_progress_callback(progress),
        progress_interval=float(progress_interval),
        average_degenerate=bool(average_degenerate),
        degenerate_tolerance=float(degenerate_tolerance),
        nonanalytic_at_gamma=bool(nonanalytic_at_gamma),
    )
    for w in r["warnings"]:
        warnings.warn(w, TresSerolsWarning, stacklevel=3)
    channels = tuple(tuple(int(b) for b in c) for c in r["channels"])
    labels = grid.labels or tuple(f"band-{b}" for b in range(grid.n_bands))
    stats = {p: dict(s) for p, s in r["pair_stats"].items()}
    if r["gamma_stats"] is not None:
        stats[(0, 1, 2)] = {
            k: dict(v) for k, v in dict(r["gamma_stats"]).items()
        }
    shared = dict(
        channels=channels,
        channel_labels=tuple("+".join(labels[b] for b in c) for c in channels),
        report=DegeneracyReport._from_core(
            r["report"], grid.shape, b.alpha, b.max_point_span
        ),
        plan=ChannelPlan._from_core(r["plan"]),
        stats=stats,
        warnings=tuple(r["warnings"]),
        notes=tuple(r["notes"]),
        _summary=r["summary"],
    )
    return _result(
        path, r, shared, points, grid.shape, tuple(int(s) for s in supercell)
    )


def _result(path, r, shared, points, shape, supercell):
    """A path's result from the core's dict and the shared parts (any
    dimension)."""
    if path == "greens":
        return PhononGreens(
            W=points,
            re_g=ChannelResolved(r["re_g"]),
            im_g=ChannelResolved(r["im_g"]),
            **shared,
        )
    if path == "pdos":
        return PhononPdos(omega=points, pdos=r["pdos"], **shared)
    if path == "velocity_dos":
        # (n_channels, n_components, n): (00, 11, 22, 12, 02, 01) in three
        # dimensions, (00, 11, 01) in two, 00 in one
        comps = r["tensor"]
        d = len(shape)
        index = {
            3: ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)),
            2: ((0, 0), (1, 1), (0, 1)),
            1: ((0, 0),),
        }[d]
        tensor = np.zeros((comps.shape[0], d, d, comps.shape[2]))
        for c, (a, b) in enumerate(index):
            tensor[:, a, b] = comps[:, c]
            tensor[:, b, a] = comps[:, c]
        return PhononVelocityDos(
            omega=points,
            tensor=tensor,
            dos=ChannelResolved(r["dos"]),
            cartesian=False,
            **shared,
        )
    if path == "delta_weights":
        node = np.stack(np.unravel_index(r["node"], shape), axis=-1)
        return PhononDeltaWeights(
            W=points,
            supercell=(1,) * len(shape),
            pv=r["pv"],
            delta=r["delta"],
            start=r["start"],
            node=node,
            row=r["row"],
            col=r["col"],
            value=r["value"],
            **shared,
        )
    if path == "greens_matrix":
        return PhononGreensMatrix(
            W=points,
            supercell=supercell,
            pv=r["pv"],
            delta=r["delta"],
            **shared,
        )
    return PhononDos(
        omega=points,
        N=ChannelResolved(r["N"]),
        dos=ChannelResolved(r["dos"]),
        **shared,
    )


def phonon_dos(
    grid: PhononGrid,
    omega,
    *,
    gamma_acoustic_radius: int | None = None,
    nonanalytic_at_gamma: bool = False,
    flexural_bands: Sequence[int] = (),
    n_flexural: int = 0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    allowed_pairs: Sequence[tuple[int, int]] | None = None,
    blocks: BlockOptions | None = None,
    num_threads: int = 0,
) -> PhononDos:
    r"""The DOS path: :math:`N(\omega)` and :math:`g(\omega)` of phonon
    bands at the frequencies ``omega`` (1-D; in the units whose square is
    :math:`W`'s; negative for imaginary modes, :math:`W = -\omega^2`), with
    touching bands detected and treated jointly:

    .. math::

        N(\omega) = N_W(\omega^2), \qquad
        g(\omega) = 2 \lvert\omega\rvert \, g_W(\omega^2).

    Cheaper than :func:`phonon_greens`: no :math:`\re G`, and no work at all
    at the frequencies a region's bands do not reach.
    """
    return _run(
        "dos",
        grid,
        omega,
        gamma_acoustic_radius=gamma_acoustic_radius,
        nonanalytic_at_gamma=nonanalytic_at_gamma,
        flexural_bands=flexural_bands,
        n_flexural=n_flexural,
        volume_prefactor=volume_prefactor,
        max_depth=max_depth,
        allowed_pairs=allowed_pairs,
        blocks=blocks,
        num_threads=num_threads,
    )


def phonon_velocity_dos(
    grid: PhononGrid,
    omega,
    *,
    lattice=None,
    gamma_acoustic_radius: int | None = None,
    nonanalytic_at_gamma: bool = False,
    flexural_bands: Sequence[int] = (),
    n_flexural: int = 0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    allowed_pairs: Sequence[tuple[int, int]] | None = None,
    blocks: BlockOptions | None = None,
    num_threads: int = 0,
) -> PhononVelocityDos:
    r"""The velocity-weighted DOS of phonon bands at the frequencies
    ``omega`` (see :class:`PhononVelocityDos`), for example the phonon
    transport distribution of an isotropic crystal, a third of the trace,
    which with the modes' heat capacity and lifetime gives the thermal
    conductivity in the relaxation-time approximation. In one and two
    dimensions the channels are those of :func:`phonon_dos` there (bands,
    the acoustic models or joint model at :math:`\Gamma`, touching pairs,
    mirror sectors).

    The velocity at each quadrature point of :math:`\delta(\omega -
    \omega_\lambda)` (those of :func:`phonon_dos`' :math:`g`) is the
    gradient of the channel's own local model: a band's patch, or the
    eigenvalue's of the touching pair's or the acoustic block's
    (Hellmann-Feynman), or of the :math:`\Gamma` model; with :math:`W =
    \omega^2`,

    .. math::

        M_{ab}(\omega) = \frac{M^W_{ab}(\omega^2)}{2 \lvert\omega\rvert},
        \qquad M^W_{ab}(W) = \sum_\lambda \int
        \partial_a W_\lambda \, \partial_b W_\lambda \,
        \delta(W - W_\lambda) \, d^3u.

    With ``lattice`` (the direct lattice vectors as rows, (d, d): the
    in-plane vectors of a layer, the period of a wire) the tensor is
    converted to Cartesian :math:`\nabla_{\mathbf k}\omega` after the
    integration, :math:`A^T M A / (2\pi)^2`, as in
    :func:`~tres_serols.band_velocity_dos`.
    """
    result = _run(
        "velocity_dos",
        grid,
        omega,
        gamma_acoustic_radius=gamma_acoustic_radius,
        nonanalytic_at_gamma=nonanalytic_at_gamma,
        flexural_bands=flexural_bands,
        n_flexural=n_flexural,
        volume_prefactor=volume_prefactor,
        max_depth=max_depth,
        allowed_pairs=allowed_pairs,
        blocks=blocks,
        num_threads=num_threads,
    )
    if lattice is None:
        return result
    A = np.asarray(lattice, dtype=np.float64)
    d = result.tensor.shape[1]
    if A.shape != (d, d):
        raise InvalidInput(
            f"lattice must have shape ({d}, {d}) for a {d}-dimensional grid "
            "(the direct lattice vectors as rows)"
        )
    tensor = (
        np.einsum("ai,cabw,bj->cijw", A, result.tensor, A) / (2 * np.pi) ** 2
    )
    return dataclasses.replace(result, tensor=tensor, cartesian=True)


def phonon_greens(
    grid: PhononGrid,
    W,
    *,
    gamma_acoustic_radius: int | None = None,
    nonanalytic_at_gamma: bool = False,
    flexural_bands: Sequence[int] = (),
    n_flexural: int = 0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    allowed_pairs: Sequence[tuple[int, int]] | None = None,
    blocks: BlockOptions | None = None,
    num_threads: int = 0,
) -> PhononGreens:
    r"""The Green's-function path: :math:`G(W) = \re G(W) + i \im G(W)` of
    phonon bands at the values ``W`` (1-D) of :math:`\omega^2`, with
    touching bands detected and treated jointly; :math:`\re G` is computed directly,
    :math:`\im G = -\pi g_W`.
    """
    return _run(
        "greens",
        grid,
        W,
        gamma_acoustic_radius=gamma_acoustic_radius,
        nonanalytic_at_gamma=nonanalytic_at_gamma,
        flexural_bands=flexural_bands,
        n_flexural=n_flexural,
        volume_prefactor=volume_prefactor,
        max_depth=max_depth,
        allowed_pairs=allowed_pairs,
        blocks=blocks,
        num_threads=num_threads,
    )


def phonon_pdos(
    grid: PhononGrid,
    omega,
    *,
    gamma_acoustic_radius: int | None = None,
    nonanalytic_at_gamma: bool = False,
    flexural_bands: Sequence[int] = (),
    n_flexural: int = 0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    allowed_pairs: Sequence[tuple[int, int]] | None = None,
    blocks: BlockOptions | None = None,
    num_threads: int = 0,
    projected_memory_mb: float = 512.0,
    progress=None,
    progress_interval: float = 10.0,
    average_degenerate: bool = True,
    degenerate_tolerance: float = 1e-8,
) -> PhononPdos:
    r"""The projected DOS path: per mode :math:`a` (a row of the
    eigenvectors: an atom's Cartesian component), the density of states
    :math:`g_a(\omega)` weighted by :math:`\lvert U_{an} \rvert^2`, at the
    frequencies ``omega`` (1-D). The weights are interpolated trilinearly
    between the nodes (jointly treated bands: their blocks' projections,
    rotated into each node's eigenvectors). Needs the eigenvectors.

    ``projected_memory_mb`` bounds the per-node weights held at once
    (energies are processed in chunks).
    """
    return _run(
        "pdos",
        grid,
        omega,
        projected_memory_mb=projected_memory_mb,
        progress=progress,
        progress_interval=progress_interval,
        average_degenerate=average_degenerate,
        degenerate_tolerance=degenerate_tolerance,
        gamma_acoustic_radius=gamma_acoustic_radius,
        nonanalytic_at_gamma=nonanalytic_at_gamma,
        flexural_bands=flexural_bands,
        n_flexural=n_flexural,
        volume_prefactor=volume_prefactor,
        max_depth=max_depth,
        allowed_pairs=allowed_pairs,
        blocks=blocks,
        num_threads=num_threads,
    )


def phonon_greens_matrix(
    grid: PhononGrid,
    W,
    supercell: int | tuple[int, ...] = (1, 1, 1),
    *,
    gamma_acoustic_radius: int | None = None,
    nonanalytic_at_gamma: bool = False,
    flexural_bands: Sequence[int] = (),
    n_flexural: int = 0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    allowed_pairs: Sequence[tuple[int, int]] | None = None,
    blocks: BlockOptions | None = None,
    num_threads: int = 0,
    projected_memory_mb: float = 512.0,
    progress=None,
    progress_interval: float = 10.0,
    average_degenerate: bool = True,
    degenerate_tolerance: float = 1e-8,
) -> PhononGreensMatrix:
    r"""The supercell Green's matrix path: :math:`G = (W - D)^{-1}` of the
    mass-weighted dynamical matrix between the modes of a supercell of
    ``supercell`` :math:`= (L_1, L_2, L_3)` unit cells, at the values ``W``
    (1-D) of :math:`\omega^2`, as the Hermitian :math:`\Gamma^{PV}` and
    :math:`\Gamma^\delta`, :math:`G = \Gamma^{PV} - i \pi \Gamma^\delta`
    (:class:`PhononGreensMatrix`). The dynamical matrix is in the periodic
    gauge, :math:`D(\mathbf{q}) = \sum_\mathbf{R} D(0, \mathbf{R})
    e^{2 \pi i \mathbf{q} \cdot \mathbf{R}}`; the phase
    :math:`e^{2 \pi i \mathbf{q} \cdot \mathbf{R}}` is integrated exactly,
    the eigenvector products trilinearly between the nodes. The grid
    resolves :math:`\lvert R_i \rvert < N_i / 2` only; a warning flags
    supercells reaching past :math:`N_i / 4`. Needs the eigenvectors. On a
    two-dimensional grid the supercell has two sizes, on a one-dimensional
    one a single size (an int).

    ``projected_memory_mb`` bounds the per-node weights held at once
    (energies are processed in chunks).
    """
    return _run(
        "greens_matrix",
        grid,
        W,
        supercell=supercell,
        projected_memory_mb=projected_memory_mb,
        progress=progress,
        progress_interval=progress_interval,
        average_degenerate=average_degenerate,
        degenerate_tolerance=degenerate_tolerance,
        gamma_acoustic_radius=gamma_acoustic_radius,
        nonanalytic_at_gamma=nonanalytic_at_gamma,
        flexural_bands=flexural_bands,
        n_flexural=n_flexural,
        volume_prefactor=volume_prefactor,
        max_depth=max_depth,
        allowed_pairs=allowed_pairs,
        blocks=blocks,
        num_threads=num_threads,
    )


def phonon_delta_weights(
    grid: PhononGrid,
    W,
    *,
    gamma_acoustic_radius: int | None = None,
    nonanalytic_at_gamma: bool = False,
    flexural_bands: Sequence[int] = (),
    n_flexural: int = 0,
    volume_prefactor: float = 1.0,
    max_depth: int = 6,
    allowed_pairs: Sequence[tuple[int, int]] | None = None,
    blocks: BlockOptions | None = None,
    num_threads: int = 0,
    projected_memory_mb: float = 512.0,
    progress=None,
    progress_interval: float = 10.0,
    average_degenerate: bool = True,
    degenerate_tolerance: float = 1e-8,
) -> PhononDeltaWeights:
    r"""The delta-function weights path at the values ``W`` (1-D) of
    :math:`\omega^2`: the one-cell :math:`\Gamma^{PV}` and
    :math:`\Gamma^\delta` (as :func:`phonon_greens_matrix` for a single
    cell) and the quadrature weights of :math:`\delta(W - D)` at the grid's
    nodes (:class:`PhononDeltaWeights`), with which
    :math:`\Gamma^\delta = \sum_m U_m \mathrm{Wt}_m U_m^\dagger`. They
    resolve the delta function's integral by the grid's modes: e.g.
    transition rates to each mode, with no smearing. Needs the
    eigenvectors.
    """
    return _run(
        "delta_weights",
        grid,
        W,
        supercell=(1, 1, 1),
        projected_memory_mb=projected_memory_mb,
        progress=progress,
        progress_interval=progress_interval,
        average_degenerate=average_degenerate,
        degenerate_tolerance=degenerate_tolerance,
        gamma_acoustic_radius=gamma_acoustic_radius,
        nonanalytic_at_gamma=nonanalytic_at_gamma,
        flexural_bands=flexural_bands,
        n_flexural=n_flexural,
        volume_prefactor=volume_prefactor,
        max_depth=max_depth,
        allowed_pairs=allowed_pairs,
        blocks=blocks,
        num_threads=num_threads,
    )


_FLEXURAL_DOC = r"""    flexural_bands : sequence of int
        One and two dimensions only, with ``gamma_acoustic_radius``: the
        flexural acoustic bands (:math:`W \sim q^4` at :math:`\Gamma`),
        whose model at :math:`\Gamma` then has no :math:`q^2` term. A fit
        leaves such a band a small one, which dominates at the lowest
        frequencies (see :doc:`/guide/low_dimensional`).
    n_flexural : int
        Instead of ``flexural_bands``: this many acoustic bands are
        flexural, chosen as those growing fastest next to :math:`\Gamma`
        (by :math:`\mathbf x \cdot \nabla W / W` at the nodes next to it, 2
        for a branch like :math:`q^2` and 4 for one like :math:`q^4`): 1 for
        a layer, 2 for a nanowire or nanotube.
"""
_append_doc(phonon_dos, _OPTIONS_DOC, _FLEXURAL_DOC)
_append_doc(phonon_greens, _OPTIONS_DOC, _FLEXURAL_DOC)
_DEGENERATE_DOC = r"""    average_degenerate : bool
        At a node where bands are degenerate their eigenvectors are any
        basis of the degenerate subspace, and the weights of the bands
        integrated one by one depend on that basis; True replaces each by
        its mean over the band's degenerate group, so that the results do
        not depend on the eigensolver's choice (default True). Bands
        integrated jointly (pairs, the acoustic block) are independent of
        it already. See :doc:`/guide/phonons`.
    degenerate_tolerance : float
        A degenerate group: consecutive bands whose :math:`W` differ by at
        most this times the largest :math:`|W|` on the grid (default 1e-8).
"""
_append_doc(
    phonon_pdos,
    _OPTIONS_DOC,
    _FLEXURAL_DOC,
    _PROGRESS_DOC,
    _DEGENERATE_DOC,
)
_append_doc(
    phonon_greens_matrix,
    _OPTIONS_DOC,
    _FLEXURAL_DOC,
    _PROGRESS_DOC,
    _DEGENERATE_DOC,
)
_append_doc(
    phonon_delta_weights,
    _OPTIONS_DOC,
    _FLEXURAL_DOC,
    _PROGRESS_DOC,
    _DEGENERATE_DOC,
)
_append_doc(phonon_velocity_dos, _OPTIONS_DOC, _FLEXURAL_DOC)
