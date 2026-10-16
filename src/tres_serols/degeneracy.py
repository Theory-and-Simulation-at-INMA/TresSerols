r"""
Where adjacent bands touch, and which treatment each cube gets (the C++
core's ``tres_serols/degeneracy.hpp``; used by
:func:`tres_serols.phonon_dos` and :func:`tres_serols.phonon_greens`,
exposed here for diagnostics).

Bands sorted by value touch wherever two of them are degenerate. At an
*extended* contact (a line or a surface of degeneracy, e.g. the two TA
bands of a cubic crystal along :math:`\Gamma`-L and :math:`\Gamma`-X) each
band has a conical kink that a per-band tricubic patch cannot represent, so
there the pair has to go through its effective 2×2 block
(:mod:`tres_serols.pairs`, docs/change_of_basis.md). At an isolated *point*
contact (e.g. TA and LA meeting only at :math:`\Gamma`) the damage is
confined to a few cubes and the per-band path is kept.

The decision is made per cube, because the 2x2 technique only needs the
pair to be isolated from the other bands *locally*. Sorted band indices
are not physical labels: the same degenerate pair can be
:math:`(n, n+1)` in one region and :math:`(n-1, n)` in another (wherever a
third band crosses it), and
different pairs sharing a band can touch in nearby places. A 2x2 block is
only valid where its pair is isolated, so a cube reached by two contacts
that share a band keeps those bands per-band. The plan tells apart the two
reasons that can happen: a *triple* cube is one where the three bands
genuinely meet nearby -- judged from the three-band spread itself, not from
two pairwise contacts happening to reach the same cube; in practice
isolated points such as a threefold degeneracy at :math:`\Gamma` -- and a
*conflict* cube one where the two contacts are at different places (an
:math:`M \times M` block, :math:`M > 2`, would be needed in either case and
is not supported). Finally, a
cube planned for a pair keeps the pair treatment only if the pair's
subspace (from the eigenvectors at the nodes) stays continuous over the
cube's stencil -- a grid-only check that catches a third band interfering
anywhere the diagnosis did not see it. The plan reports how many cubes fall
in each case.

Summing per cube is exact bookkeeping, so the total :math:`N`, :math:`g`
and :math:`G` are unaffected by how cubes are grouped; per-channel results,
however, are partial (a band contributes to its own channel only in the
cubes where it was integrated alone).

Detection
---------
For each adjacent pair :math:`(n, n+1)` with gap
:math:`g = W_{n+1} - W_n \ge 0`, the ratio

.. math::

    d = \frac{g}{\lvert\nabla g\rvert}

estimates the distance from a grid node to the nearest point where the pair
touches: near a cone :math:`g` grows linearly with that distance and
:math:`\lvert\nabla g\rvert` is the cone's slope. (At an avoided crossing
:math:`\nabla g \approx 0` at the minimum, so the ratio is large there.)
Nodes closer than ``alpha`` grid spacings are *flagged*; flagged nodes are
grouped into periodic connected components, and a component is an extended
contact if it spans more than ``max_point_span`` nodes along some axis (a
point contact gives a compact cluster whose size does not grow with
:math:`N`). A cube *needs* the pair treatment for :math:`(n, n+1)` if any of
its 8 corners is flagged as part of an extended contact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import _core
from .grid import BandGrid


@dataclass(frozen=True)
class ContactComponent:
    """One periodic connected cluster of flagged grid nodes."""

    n_nodes: int
    span: int  # max number of distinct node indices along one axis
    extended: bool


@dataclass(frozen=True)
class PairContact:
    """Diagnosis of one adjacent band pair :math:`(n, n+1)`."""

    pair: tuple[int, int]
    min_gap: float
    min_distance: float  # min estimated distance to a contact, in cells
    n_flagged: int
    components: tuple[ContactComponent, ...]
    # (Na, Nb, Nc) nodes in extended contacts
    extended_mask: np.ndarray = field(repr=False)
    # (Na, Nb, Nc) estimated distance to a contact, in cells
    distance: np.ndarray = field(repr=False)

    @property
    def kind(self) -> str:
        """'extended', 'point' or 'none'."""
        if any(c.extended for c in self.components):
            return "extended"
        return "point" if self.components else "none"


@dataclass(frozen=True)
class DegeneracyReport:
    """The diagnosis of every adjacent band pair (see
    :func:`diagnose_degeneracies`)."""

    grid_shape: tuple
    alpha: float
    max_point_span: int
    contacts: tuple[PairContact, ...]
    # triple_distance[n]: (Na, Nb, Nc) estimated distance (in cells) to a
    # point where bands n, n+1, n+2 all meet, from their spread
    # W_(n+2) - W_n.
    triple_distance: tuple[np.ndarray, ...] = field(default=(), repr=False)
    summary_text: str = field(default="", repr=False)

    @property
    def extended_pairs(self) -> tuple[tuple[int, int], ...]:
        """The pairs with an extended contact."""
        return tuple(c.pair for c in self.contacts if c.kind == "extended")

    def summary(self) -> str:
        """The diagnosis, as text."""
        return self.summary_text

    @classmethod
    def _from_core(cls, raw, shape, alpha, max_point_span):
        contacts_raw, triple, text = raw
        contacts = tuple(
            PairContact(
                pair=(n, n + 1),
                min_gap=float(min_gap),
                min_distance=float(min_dist),
                n_flagged=int(n_flagged),
                components=tuple(
                    ContactComponent(
                        n_nodes=int(a), span=int(b), extended=bool(c)
                    )
                    for a, b, c in comps
                ),
                extended_mask=ext,
                distance=dist,
            )
            for n, (
                min_gap,
                min_dist,
                n_flagged,
                comps,
                ext,
                dist,
            ) in enumerate(contacts_raw)
        )
        return cls(
            grid_shape=tuple(shape),
            alpha=float(alpha),
            max_point_span=int(max_point_span),
            contacts=contacts,
            triple_distance=tuple(triple),
            summary_text=text,
        )


def periodic_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label the 26-connected components of a periodic (Na, Nb, Nc) boolean
    array. Returns (labels, n_components); labels are 1..n, 0 = background."""
    labels, n = _core.periodic_components(np.asarray(mask, dtype=bool))
    return labels, int(n)


def diagnose_degeneracies(
    grid: BandGrid,
    alpha: float = 1.0,
    max_point_span: int = 5,
) -> DegeneracyReport:
    r"""Find which adjacent band pairs touch, and whether on extended sets.

    Uses only the band data (values and gradients on the grid); see the
    module docstring for the criterion.

    Parameters
    ----------
    grid : BandGrid
        Bands sorted by value at each node (the usual output of a
        diagonalization).
    alpha : float, default 1.0
        A node is flagged when its estimated distance to a contact,
        :math:`g/\lvert\nabla g\rvert` measured in grid cells (each reduced
        axis in units of its own spacing), is below ``alpha``.
        ``alpha = 1`` catches every node within one spacing of a conical
        contact, so every cube the contact passes through has a flagged
        corner.
    max_point_span : int, default 5
        Clusters of flagged nodes spanning at most this many node indices
        along every axis are treated as point contacts. The cluster around
        an isolated quadratic contact (e.g. acoustic bands at
        :math:`\Gamma`) spans about 4-5 nodes independently of :math:`N`.
    """
    raw = _core.diagnose_degeneracies(
        grid.values, grid.gradients, float(alpha), int(max_point_span)
    )
    return DegeneracyReport._from_core(raw, grid.shape, alpha, max_point_span)


@dataclass(frozen=True)
class ChannelPlan:
    r"""Which treatment each cube gets.

    Attributes
    ----------
    pair_cubes : dict (n, n+1) -> (Na, Nb, Nc) bool
        Cubes where that pair goes through its effective block.
    single_cubes : (n_bands, Na, Nb, Nc) bool
        Cubes where each band is integrated on its own.
    triple_cubes : (Na, Nb, Nc) bool
        Cubes next to a point where three bands meet (unsupported: those
        bands stay per-band there).
    conflict_cubes : (Na, Nb, Nc) bool
        Cubes reached by two different contacts sharing a band (e.g.
        (n-1, n) and (n, n+1) at different places), so that neither pair is
        isolated there: those bands stay per-band there.
    rejected_cubes : dict (n, n+1) -> (Na, Nb, Nc) bool
        Cubes planned for a pair but moved back to per-band because the
        pair's subspace is not continuous over the cube's stencil.
    acoustic_cubes : (Na, Nb, Nc) bool, optional
        Cubes around :math:`\Gamma` where the three acoustic bands (0, 1, 2)
        go through their effective 3×3 block (:mod:`tres_serols.acoustic`);
        None when that treatment was not requested.
    acoustic_rejected_cubes : (Na, Nb, Nc) bool, optional
        Cubes of the :math:`\Gamma` region left to the other treatments
        because the
        acoustic subspace is not continuous over the cube's stencil (or an
        acoustic band is degenerate with an optical one there).
    """

    pair_cubes: dict
    single_cubes: np.ndarray = field(repr=False)
    triple_cubes: np.ndarray = field(repr=False)
    conflict_cubes: np.ndarray = field(repr=False)
    rejected_cubes: dict = field(default_factory=dict, repr=False)
    acoustic_cubes: np.ndarray | None = field(default=None, repr=False)
    acoustic_rejected_cubes: np.ndarray | None = field(
        default=None, repr=False
    )
    summary_text: str = field(default="", repr=False)

    def summary(self) -> str:
        """The plan, as text."""
        return self.summary_text

    @classmethod
    def _from_core(cls, raw):
        pairs, single, triple, conflict, rejected, ac, ac_rej, text = raw
        return cls(
            pair_cubes=dict(pairs),
            single_cubes=single,
            triple_cubes=triple,
            conflict_cubes=conflict,
            rejected_cubes=dict(rejected),
            acoustic_cubes=ac,
            acoustic_rejected_cubes=ac_rej,
            summary_text=text,
        )


def _extended_masks(report: DegeneracyReport) -> np.ndarray:
    return np.array(
        [c.extended_mask for c in report.contacts], dtype=np.uint8
    ).reshape((-1,) + tuple(report.grid_shape))


def plan_channels(
    report: DegeneracyReport,
    n_bands: int,
    allowed_pairs: Sequence[tuple[int, int]] | None = None,
) -> ChannelPlan:
    r"""Per-cube treatment from a diagnosis.

    A cube *needs* pair :math:`(n, n+1)` if one of its corners is flagged as
    part of an extended contact of that pair. The pair can go through its
    2×2 block in that cube only if it is isolated there, i.e. if the cube
    does not also need :math:`(n-1, n)` or :math:`(n+1, n+2)`: a third band
    touching one of the pair's bands inside the cube makes the pair's
    subspace (and so its block) discontinuous there. When a cube needs two
    pairs sharing a band:

    - if the three bands actually meet near the cube (their spread
      :math:`W_{n+1} - W_{n-1}` puts a triple contact within ``alpha`` grid
      spacings of a corner) it is counted as a *triple* cube;
    - otherwise the two contacts are at different places and it is counted
      as a *conflict* cube.

    Either way the bands involved stay per-band in that cube.

    ``allowed_pairs`` restricts the pair treatment to those pairs (cubes
    needing another pair keep those bands per-band, and still count for
    isolation).
    """
    triple_distance = np.array(report.triple_distance, dtype=float).reshape(
        (-1,) + tuple(report.grid_shape)
    )
    return ChannelPlan._from_core(
        _core.plan_channels(
            _extended_masks(report),
            triple_distance,
            float(report.alpha),
            int(n_bands),
            (
                None
                if allowed_pairs is None
                else [tuple(p) for p in allowed_pairs]
            ),
        )
    )


def plan_channels_from_symmetry(
    contacts,
    n_bands: int,
    report: DegeneracyReport | None = None,
    dilate: int = 0,
    allowed_pairs: Sequence[tuple[int, int]] | None = None,
) -> ChannelPlan:
    """Per-cube plan from symmetry-enforced contacts (see
    :func:`tres_serols.symmetry.symmetry_contacts`).

    A cube needs pair :math:`(n, n+1)` if it contains (or, with
    ``dilate > 0``, is
    within ``dilate`` cubes of) a grid segment on which that pair is
    degenerate by symmetry; cubes next to a point where three or more bands
    meet are *triple* cubes. Symmetry labels the pair wherever it is
    degenerate, so a cube needing two pairs that share a band only happens
    where contacts genuinely come close: those are *conflict* cubes. Both
    kinds keep the bands involved per-band.

    Degeneracies that symmetry does not enforce (accidental ones) are taken
    from the numerical diagnosis ``report`` if given: its extended contacts
    count only in cubes farther than ``dilate + 1`` cubes from every
    symmetry contact (near those, the numerical flags are the same contacts
    seen through a finite tolerance).
    """
    return ChannelPlan._from_core(
        _core.plan_channels_from_symmetry(
            contacts.pair_cubes,
            np.asarray(contacts.triple_cubes, dtype=bool),
            int(n_bands),
            None if report is None else _extended_masks(report),
            int(dilate),
            (
                None
                if allowed_pairs is None
                else [tuple(p) for p in allowed_pairs]
            ),
        )
    )
