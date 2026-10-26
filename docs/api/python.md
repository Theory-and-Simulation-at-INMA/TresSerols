# Python API

Everything most calculations need is exported by the package itself:
the grids, the two paths of the per-band engine and of the phonon driver,
and the exceptions. The submodules below expose the drivers' building
blocks, for diagnostics and for custom workflows.

```{eval-rst}
.. currentmodule:: tres_serols
```

## Grids

```{eval-rst}
.. autoclass:: BandGrid
   :members:

.. autoclass:: PhononGrid
   :members:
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

.. autoclass:: PhononRun
   :members:

.. autoclass:: ChannelResolved
   :members:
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

## Validation

```{eval-rst}
.. automodule:: tres_serols.validation
   :members:
```

## Building blocks

### Degeneracy detection and the per-cube plan

```{eval-rst}
.. automodule:: tres_serols.degeneracy
   :members:
```

### Touching band pairs

```{eval-rst}
.. automodule:: tres_serols.pairs
   :members:
```

### The acoustic bands at Γ

```{eval-rst}
.. automodule:: tres_serols.acoustic
   :members:
```

### Crystal symmetry

```{eval-rst}
.. automodule:: tres_serols.symmetry
   :members:

.. autoclass:: tres_serols.symmetry.CrystalSymmetry
   :members:
   :no-index:
```
