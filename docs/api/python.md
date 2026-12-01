# Python API

Everything is exported by the package itself (``import tres_serols``):
the grids, the two paths of the per-band engine and of the phonon functions,
their projected and transport variants, three-phonon weights, the helpers
for phonopy and for subperiodic systems, and the exceptions.

```{eval-rst}
.. currentmodule:: tres_serols
```

## Grids

```{eval-rst}
.. autoclass:: BandGrid
   :members:

.. autoclass:: PhononGrid
   :members:

.. autofunction:: phonopy_grid
```

## Any band structure

```{eval-rst}
.. autofunction:: band_dos

.. autofunction:: band_greens

.. autoclass:: BandDos
   :members:

.. autoclass:: BandGreens
   :members:

.. autoclass:: BandResolved
   :members:

.. autofunction:: band_delta_weights

.. autoclass:: BandDeltaWeights
   :members:

.. autofunction:: band_velocity_dos

.. autoclass:: BandVelocityDos
   :members:

.. autofunction:: band_patches
```

## Phonons

```{eval-rst}
.. autofunction:: phonon_dos

.. autofunction:: phonon_greens

.. autoclass:: PhononDos
   :members:

.. autoclass:: PhononGreens
   :members:

.. autofunction:: phonon_pdos

.. autofunction:: phonon_greens_matrix

.. autoclass:: PhononPdos
   :members:

.. autoclass:: PhononGreensMatrix
   :members:

.. autofunction:: phonon_delta_weights

.. autofunction:: phonon_velocity_dos

.. autoclass:: PhononVelocityDos
   :members:

.. autoclass:: PhononDeltaWeights
   :members:

.. autoclass:: PhononProgress
   :members:

.. autoclass:: PhononRun
   :members:

.. autoclass:: LowDimRun

.. autoclass:: AcousticModel

.. autoclass:: JointAcousticModel

.. autoclass:: ChannelResolved
   :members:

.. autoclass:: BlockOptions
   :members:
```

## Touching bands and the gauge of the eigenvectors

```{eval-rst}
.. autofunction:: diagnose_degeneracies

.. autoclass:: DegeneracyReport
   :members:

.. autoclass:: ChannelPlan
   :members:

.. autofunction:: remove_position_phases

.. autofunction:: velocity_matrices_to_periodic_gauge
```

## Three-phonon processes

```{eval-rst}
.. autofunction:: three_phonon_weights

.. autoclass:: ThreePhononIntegrator
   :members:

.. autoclass:: ThreePhononWeights
   :members:

.. autofunction:: acoustic_velocity_box
```

## Subperiodic systems and sections of a zone

```{eval-rst}
.. automodule:: tres_serols.subperiodic

.. autofunction:: tres_serols.reduced_gradients

.. autofunction:: tres_serols.reduced_velocity_matrices

.. autofunction:: tres_serols.zone_section

.. autofunction:: tres_serols.line_through_zone

.. autofunction:: tres_serols.section_vectors

.. autofunction:: tres_serols.layer_mirror
```

## Exceptions

```{eval-rst}
.. automodule:: tres_serols.exceptions
   :members:
```

## Checks

```{eval-rst}
.. autofunction:: tres_serols.hilbert_transform_re
```
