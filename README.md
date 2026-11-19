<p align="center">
  <img src="docs/_static/logo.svg" alt="TresSerols logo" width="360">
</p>

# TresSerols

[![tests](https://github.com/Theory-and-Simulation-at-INMA/TresSerols/actions/workflows/tests.yml/badge.svg?event=push)](https://github.com/Theory-and-Simulation-at-INMA/TresSerols/actions/workflows/tests.yml)
![DOI: pending](https://img.shields.io/badge/DOI-pending-lightgrey.svg)
![PyPI: coming soon](https://img.shields.io/badge/PyPI-coming_soon-lightgrey.svg)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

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

With [uv](https://docs.astral.sh/uv/), from the repository root:

```
uv sync
```

This builds the C++ library and the Python module (a C++17 compiler,
CMake ≥ 3.24 and, on the first build, network access to fetch the pinned
C/C++ dependencies are needed). The installation guide
([docs/guide/installation.md](docs/guide/installation.md)) covers the
build options, the C++ library alone and the Fortran interface.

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
Python, C++ and C API) is in `docs/`; to build it (Doxygen and LaTeX with
dvisvgm are needed):

```
uv run --group docs sphinx-build docs docs/_build/html
```

`validation/` holds the scripts that compare TresSerols with phonopy's
tetrahedron method, BoltzTraP2, almaBTE and ShengBTE.

## Testing

```
uv run pytest                                   # Python
ctest --test-dir build/cpp                      # C++, after building it
```

## Citing

If you use TresSerols in published work, please cite the article that
describes it (reference to be added on publication).

## License

TresSerols is licensed under the [Apache License, Version 2.0](LICENSE).
Third-party components keep their own licenses, listed in [NOTICE](NOTICE)
with their full texts under `licenses/`: Eigen (MPL-2.0), fmt (MIT),
OpenBLAS (BSD 3-Clause), all fetched at build time and compiled into the
library; algoim (BSD-style, LBNL), from which the Bernstein subdivision in
`cpp/src/bernstein.hpp` is adapted; phonopy's silicon example dataset in
`data/silicon/` (BSD 3-Clause); and the WS₂ nanotube data in
`data/WS2_nanotube_6_6/`, from the PULGON project's `transmission`
repository (Apache-2.0).
