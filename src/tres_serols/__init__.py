"""
TresSerols: Brillouin-zone integration of densities of states and Green's
functions of band structures (phonons, electrons, ...) from tricubic
interpolation on a periodic grid.

Given each band's values and reduced-coordinate gradients at the nodes of a
periodic grid over the Brillouin zone, computes the cumulative count N(E),
the density of states g(E) = dN/dE and the Green's function
G(E) = Re G(E) + i Im G(E), Im G = -pi g, per band and in total, along
two paths that each cost only what they return: N and g, or Re G and Im G.

>>> from tres_serols import BandGrid, band_dos, band_greens
>>> grid = BandGrid(values, gradients)          # (n_bands, Na, Nb, Nc), (..., 3)
>>> d = band_dos(grid, energies, degeneracy=2.0)
>>> g = band_greens(grid, energies, degeneracy=2.0)
>>> d.N.total, d.dos.per_band, g.re_g.per_band, g.im_g.total

For phonons, :func:`phonon_dos` (in the frequency omega) and
:func:`phonon_greens` (in W = omega^2) add the joint treatment of touching
bands and of the acoustic bands at Gamma:

>>> from tres_serols import PhononGrid, phonon_dos, phonon_greens
>>> grid = PhononGrid(W, grad_W, eigenvectors=U, velocity_matrices=V)
>>> d = phonon_dos(grid, omega, gamma_acoustic_radius=2)
>>> g = phonon_greens(grid, W_query, gamma_acoustic_radius=2)
>>> print(d.summary()); d.dos.total, g.re_g.per_channel

The work is done by the C++ library libtres_serols, which can also be used
directly from C and C++.
"""

from ._degeneracy import ChannelPlan, DegeneracyReport, diagnose_degeneracies
from ._pairs import remove_position_phases, velocity_matrices_to_periodic_gauge
from ._phonopy import phonopy_grid
from ._validation import hilbert_transform_re
from .exceptions import (
    GammaIsolationError,
    GridShapeError,
    IntegrationError,
    InvalidInput,
    TresSerolsError,
    TresSerolsWarning,
)
from .grid import BandGrid, PhononGrid
from .phonons import (
    AcousticModel,
    BlockOptions,
    ChannelResolved,
    JointAcousticModel,
    LowDimRun,
    PhononDeltaWeights,
    PhononDos,
    PhononGreens,
    PhononGreensMatrix,
    PhononPdos,
    PhononProgress,
    PhononRun,
    PhononVelocityDos,
    phonon_delta_weights,
    phonon_dos,
    phonon_greens,
    phonon_greens_matrix,
    phonon_pdos,
    phonon_velocity_dos,
)
from .spectra import (
    BandDeltaWeights,
    BandDos,
    BandGreens,
    BandResolved,
    BandVelocityDos,
    band_delta_weights,
    band_dos,
    band_greens,
    band_patches,
    band_velocity_dos,
)
from .subperiodic import (
    layer_mirror,
    line_through_zone,
    reduced_gradients,
    reduced_velocity_matrices,
    section_vectors,
    zone_section,
)
from .three_phonon import (
    ThreePhononIntegrator,
    ThreePhononWeights,
    acoustic_velocity_box,
    three_phonon_weights,
)

__all__ = [
    "ChannelPlan",
    "DegeneracyReport",
    "diagnose_degeneracies",
    "hilbert_transform_re",
    "phonopy_grid",
    "remove_position_phases",
    "velocity_matrices_to_periodic_gauge",
    "BandGrid",
    "BandResolved",
    "BandDos",
    "BandGreens",
    "BandDeltaWeights",
    "BandVelocityDos",
    "band_dos",
    "band_greens",
    "band_delta_weights",
    "band_velocity_dos",
    "band_patches",
    "PhononGrid",
    "BlockOptions",
    "PhononRun",
    "LowDimRun",
    "AcousticModel",
    "JointAcousticModel",
    "PhononDos",
    "PhononGreens",
    "PhononPdos",
    "PhononGreensMatrix",
    "PhononDeltaWeights",
    "PhononVelocityDos",
    "PhononProgress",
    "ThreePhononWeights",
    "ThreePhononIntegrator",
    "three_phonon_weights",
    "acoustic_velocity_box",
    "ChannelResolved",
    "phonon_dos",
    "phonon_greens",
    "phonon_pdos",
    "phonon_greens_matrix",
    "phonon_delta_weights",
    "phonon_velocity_dos",
    "reduced_gradients",
    "reduced_velocity_matrices",
    "zone_section",
    "line_through_zone",
    "layer_mirror",
    "section_vectors",
    "GammaIsolationError",
    "TresSerolsError",
    "TresSerolsWarning",
    "InvalidInput",
    "GridShapeError",
    "IntegrationError",
]

__version__ = "1.0.0b16"
