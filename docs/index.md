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
{doc}`guide/phonons` page covers the phonon-specific treatments, and
{doc}`guide/how_it_works` the method. The mathematics in full is in the
book *The Mathematics of TresSerols*, in the repository's `math/`
directory.

```{toctree}
:caption: User guide
:maxdepth: 2
:hidden:

guide/installation
guide/quickstart
guide/phonons
guide/low_dimensional
guide/how_it_works
guide/parallelization
guide/c_cpp
guide/fortran
```

```{toctree}
:caption: API reference
:maxdepth: 2
:hidden:

api/python
api/cpp
api/c
```

```{toctree}
:caption: Technical notes
:maxdepth: 1
:hidden:

change_of_basis
acoustic_gamma_block
symmetry
low_frequency_reference
benchmark_silicon
re_g_ripple
```

## License

TresSerols is licensed under the Apache License, Version 2.0. Third-party
components keep their own licenses (Eigen: MPL-2.0; fmt: MIT; OpenBLAS and
spglib: BSD 3-Clause; phonopy's silicon example dataset: BSD 3-Clause).

## Reference

R. I. Saye, "High-order quadrature on multi-component domains implicitly
defined by multivariate polynomials," *Journal of Computational Physics*
**448**, 110720 (2022).
