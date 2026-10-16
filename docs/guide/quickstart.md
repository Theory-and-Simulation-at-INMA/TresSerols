# Quickstart: any band structure

The per-band engine integrates each band on its own, as given at each node
(normally sorted by value). It works for any band structure: electrons,
phonons, magnons…

## The input

```python
import numpy as np
from tres_serols import BandGrid, band_dos, band_greens

# values:    E_n at each node, per band            (n_bands, Na, Nb, Nc)
# gradients: (dE/du, dE/dv, dE/dw) at the nodes    (n_bands, Na, Nb, Nc, 3)
grid = BandGrid(values, gradients)
```

The gradients are with respect to the **reduced** coordinates, not
Cartesian ones. With $\mathbf k = u\,\mathbf b_1 + v\,\mathbf b_2 +
w\,\mathbf b_3$,

$$
\frac{\partial E}{\partial u_i} = \nabla_{\mathbf k} E \cdot \mathbf b_i .
$$

**Grid convention.** Supply data on the *fundamental domain*
$u = 0, 1/N_a, \ldots, (N_a-1)/N_a$ (likewise $v$, $w$): do **not** include
the redundant periodic image at $u = 1$; periodicity is handled internally.
The number of points may differ between axes (a layered crystal typically
needs few along $c^*$).

The arrays are read in place by the C++ core, whatever their memory layout
(C or Fortran order, strided views).

## The two paths

```python
energies = np.linspace(values.min() - 0.1, values.max() + 0.1, 500)

d = band_dos(grid, energies, degeneracy=2.0)   # e.g. spin-degenerate electrons
d.dos.total, d.dos.per_band    # g(E): (n_E,), (n_bands, n_E)
d.N.total, d.N.per_band        # cumulative count

g = band_greens(grid, energies, degeneracy=2.0)
g.re_g.total, g.re_g.per_band  # Re G(E)
g.im_g.total, g.im_g.per_band  # Im G(E) = -π g(E)
```

{py:func}`~tres_serols.band_dos` returns a {py:class}`~tres_serols.BandDos`,
{py:func}`~tres_serols.band_greens` a {py:class}`~tres_serols.BandGreens`. Ask
for the DOS path when you do not need $\mathrm{Re}\,G$: it is several times
cheaper (see {doc}`../benchmark_silicon`).

## Units and normalization

By default each band's $N(E)$ rises from 0 to 1 over its range: each band
holds one state, and the zone has volume 1 in reduced coordinates.
`degeneracy` and `volume_prefactor` multiply every result; for instance
`volume_prefactor=V_BZ / (2 * np.pi)**3` gives states per unit volume.

## Options

`max_depth`
: octant subdivision depth for cubes where no axis can be certified
  monotone (only next to critical points of a band); default 6.

`num_threads`
: OpenMP threads; 0 means OpenMP's default.

`mask`
: a boolean array (n_bands, Na, Nb, Nc) selecting the (band, cube) pairs to
  integrate.

## Checking convergence

The sum rule ($N$ above all bands equals the number of bands, with the
default normalization) and the Hilbert-transform cross-check
{py:func}`tres_serols.validation.hilbert_transform_re` are the right tools
to judge whether the grid and `max_depth` are fine enough:

```python
from tres_serols.validation import hilbert_transform_re

re_g_ht = hilbert_transform_re(energies, -g.im_g.total / np.pi)
```

The transform's own trapezoidal integral needs a reasonably fine energy
grid to resolve a sharply featured $g$.
