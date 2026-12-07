<p align="center">
  <img src="https://theory-and-simulation-at-inma.github.io/TresSerols/_static/logo.svg" alt="TresSerols logo" width="360">
</p>

# TresSerols

[![tests](https://github.com/Theory-and-Simulation-at-INMA/TresSerols/actions/workflows/gnu.yml/badge.svg?branch=trunk)](https://github.com/Theory-and-Simulation-at-INMA/TresSerols/actions/workflows/gnu.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24716915.svg)](https://doi.org/10.5281/zenodo.24716915)
[![arXiv](https://img.shields.io/badge/arXiv-2612.07767-b31b1b.svg)](https://arxiv.org/abs/2612.07767)
[![docs](https://img.shields.io/badge/docs-online-055473.svg)](https://theory-and-simulation-at-inma.github.io/TresSerols/)
[![PyPI](https://img.shields.io/pypi/v/tres-serols.svg)](https://pypi.org/project/tres-serols/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/Theory-and-Simulation-at-INMA/TresSerols/blob/trunk/LICENSE)

Brillouin-zone integration of densities of states and Green's functions
of band structures (phonons, electrons or any other quasiparticle) from
tricubic interpolation on a periodic grid, with no smearing.

Given each band's values and gradients at the nodes of a periodic grid,
TresSerols computes the cumulative count $`N(E)`$, the density of states
$`g(E)`$ and the Green's function $`G(E)`$, with $`\mathrm{Re}\,G`$
computed directly rather than as the Hilbert transform of $`g`$, per band
and in total. For phonons it treats touching bands through their
effective 2×2 blocks and the acoustic bands at $`\Gamma`$ through a model
of their 3×3 block, and it gives projected densities of states, the
Green's matrices of supercells, velocity-weighted densities of states for
transport, the delta-function weights of the grid's nodes and of
three-phonon processes. Grids may be three-, two- or one-dimensional.

The work is done by **libtres_serols**, a C++17 library with C, C++ and
Fortran 2018 interfaces; the Python package is a thin layer over it.

## Installation

From PyPI:

```
pip install tres-serols
```

or, with [uv](https://docs.astral.sh/uv/), from the repository root:

```
uv sync
```

Either way the C++ library and the Python module are built from source:
a C++17 compiler with OpenMP, CMake ≥ 3.24 and network access to fetch
the pinned C/C++ dependencies are needed, and the first build takes a
few minutes. The
[installation guide](https://theory-and-simulation-at-inma.github.io/TresSerols/guide/installation.html)
covers the build options, the C++ library alone and the Fortran
interface.

## A first calculation

```python
import phonopy
import numpy as np
from tres_serols import phonon_dos, phonon_greens, phonopy_grid

ph = phonopy.load("phonopy_params.yaml")
grid = phonopy_grid(ph, 12)  # W = omega^2, gradients, eigenvectors

omega = np.linspace(0.0, 1.05 * np.sqrt(grid.values.max()), 500)
dos = phonon_dos(grid, omega, gamma_acoustic_radius=2)       # N, g
greens = phonon_greens(grid, omega**2, gamma_acoustic_radius=2)  # Re G, Im G
print(dos.summary())
```

Any other band structure goes through `BandGrid`, `band_dos` and
`band_greens` with the values and reduced-coordinate gradients of its
bands.

## Documentation

The documentation (a user guide, a gallery of worked examples and the
Python, C++ and C API) is online at <https://theory-and-simulation-at-inma.github.io/TresSerols/>. Its sources are
in `docs/`; to build it locally (Doxygen and LaTeX with dvisvgm are
needed):

```
uv run --group docs sphinx-build docs docs/_build/html
```

`validation/` holds the scripts that compare TresSerols with phonopy's
tetrahedron method, BoltzTraP2, almaBTE and ShengBTE.

ShengBTE 2.1.0 with the TresSerols integration
(<https://doi.org/10.5281/zenodo.24687176>) uses the three-phonon weights
of TresSerols, with no smearing, for its three-phonon processes.

## Testing

```
uv run pytest                                   # Python
ctest --test-dir build/cpp                      # C++, after building it
```

## Citing

If you use TresSerols in published work, please cite the article that
describes it:

> J. Carrete and M. Raya-Moreno, "TresSerols: High-Fidelity Band
> Integration for Densities of States, Green's Functions, and Phonon
> Scattering", arXiv:2612.07767 [physics.comp-ph] (2026),
> <https://arxiv.org/abs/2612.07767>.

Release 1.0.0 is
archived on Zenodo: <https://doi.org/10.5281/zenodo.24716915>.

## License

TresSerols is licensed under the [Apache License, Version 2.0](https://github.com/Theory-and-Simulation-at-INMA/TresSerols/blob/trunk/LICENSE).
Third-party components keep their own licenses, listed in [NOTICE](https://github.com/Theory-and-Simulation-at-INMA/TresSerols/blob/trunk/NOTICE)
with their full texts under `licenses/`: Eigen (MPL-2.0), fmt (MIT),
Boost.Math (BSL-1.0), OpenBLAS (BSD 3-Clause) with the LAPACK and LAPACKE it bundles (BSD-style),
all fetched at build time and compiled into the library; pybind11 (BSD
3-Clause), compiled into the Python extension; algoim (BSD-style, LBNL), from which the Bernstein subdivision in
`cpp/src/bernstein.hpp` is adapted; phonopy's silicon example dataset in
`data/silicon/` (BSD 3-Clause); and the WS₂ nanotube data in
`data/WS2_nanotube_6_6/`, from the PULGON project's `transmission`
repository (Apache-2.0); the TiNiSn data from PhononDB in `data/tinisn/`
and the BAs data of Fava et al. in `data/bas/` (both CC BY 4.0).
