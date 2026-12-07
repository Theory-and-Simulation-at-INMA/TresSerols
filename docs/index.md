# TresSerols

**Brillouin-zone integration of densities of states and Green's functions
of band structures** — phonons, electrons or any other quasiparticle — from
tricubic interpolation on a periodic grid.

Given each band's values $E_n$ and gradients at the nodes of a periodic grid
over the Brillouin zone, TresSerols computes, per band and in total, the
cumulative count $N(E)$, the density of states $g(E) = dN/dE$ and the
Green's function $G(E) = \mathrm{Re}\,G(E) + i\,\mathrm{Im}\,G(E)$, with
$\mathrm{Im}\,G = -\pi g$ and $\mathrm{Re}\,G$ computed directly rather than
through the Hilbert transform of $g$.

:::::{container} feature-grid
::::{container}
Two paths, each costing only what it returns

The **DOS path** gives $N$ and $g$; the **Green's-function path** gives
$\mathrm{Re}\,G$ and $\mathrm{Im}\,G$. The DOS path skips
$\mathrm{Re}\,G$ entirely and does no work where a region's bands do not
reach the energy.
::::
::::{container}
Accurate on coarse grids

One tricubic Hermite patch per band and cube, integrated with
certified-monotone line integrals: no broadening, no tetrahedra, and a
12³ grid of phonons goes a long way.
::::
::::{container}
Phonons done right

Touching bands go through their effective 2×2 blocks, and the three
acoustic bands at $\Gamma$ through their 3×3 block, from grid data only
(eigenvectors and velocity matrices).
::::
::::{container}
C++ core, four interfaces

The work is done by **libtres_serols**, a C++17 library with OpenMP. Use it
from Python (a thin layer over the library), from C++, through its C
interface, or from Fortran.
::::
:::::

```python
import numpy as np
from tres_serols import PhononGrid, phonon_dos, phonon_greens

grid = PhononGrid(W, grad_W, eigenvectors=U, velocity_matrices=V)
d = phonon_dos(grid, omega, gamma_acoustic_radius=2)     # N(ω), g(ω)
g = phonon_greens(grid, W_query, gamma_acoustic_radius=2)  # Re G(W), Im G(W)
print(d.summary())
```

Start with {doc}`guide/installation` and the {doc}`guide/quickstart`; the
{doc}`guide/phonons` page covers the phonon-specific treatments, the
{doc}`auto_examples/index` work through calculations of each kind, and
{doc}`guide/accuracy` says how to check a result.

```{toctree}
:caption: Getting started
:maxdepth: 2
:hidden:

guide/installation
guide/quickstart
```

```{toctree}
:caption: User guide
:maxdepth: 2
:hidden:

guide/phonons
guide/low_dimensional
guide/accuracy
guide/how_it_works
guide/performance
guide/parallelization
guide/c_cpp
guide/fortran
```

```{toctree}
:caption: Examples
:maxdepth: 1
:hidden:

auto_examples/index
```

```{toctree}
:caption: API reference
:maxdepth: 2
:hidden:

api/python
api/cpp
api/c
```

## Source code

The source code, the issue tracker and the validation scripts are on
GitHub: <https://github.com/Theory-and-Simulation-at-INMA/TresSerols>.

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

TresSerols is licensed under the Apache License, Version 2.0. Third-party
components keep their own licenses (Eigen: MPL-2.0; fmt: MIT; Boost.Math:
BSL-1.0; OpenBLAS:
BSD 3-Clause, with the LAPACK and LAPACKE it bundles: BSD-style; pybind11:
BSD 3-Clause; algoim, from which the Bernstein subdivision is adapted:
BSD-style, LBNL; phonopy's silicon example dataset: BSD 3-Clause; the
TiNiSn and BAs datasets: CC BY 4.0; the WS₂ nanotube dataset, from
PULGON: Apache-2.0).

## Reference

R. I. Saye, "High-order quadrature on multi-component domains implicitly
defined by multivariate polynomials," *Journal of Computational Physics*
**448**, 110720 (2022).
