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

## Velocity-weighted DOS

Transport needs $\delta(E - E_n)$ weighted by the band velocities, for
instance the transport distribution of an isotropic crystal,
$\Xi(E) = \frac13 \sum_n \int |\nabla_{\mathbf k} E_n|^2
\delta(E - E_n)\,d^3u$.
{py:func}`~tres_serols.band_velocity_dos` evaluates, per band, the
symmetric tensor $\int v_a v_b\,\delta(E - E_n)\,d^3u$ with the velocity
taken from each band's own patch at the delta function's quadrature points:

```python
from tres_serols import band_velocity_dos

lattice = ...                  # direct lattice vectors as rows, (3, 3)
v = band_velocity_dos(grid, energies, lattice=lattice, degeneracy=2.0)
v.tensor                       # (n_bands, 3, 3, n_E): grad_k E (k = 2π q)
xi = v.trace.total / 3         # Ξ(E) of an isotropic crystal
v.dos.total                    # g(E) from the same points, as band_dos's
```

Without `lattice` the tensor is in reduced coordinates,
$\partial E/\partial u_a$, as the library returns it; with it, it is
converted after the integration to $A^T M A / (2\pi)^2$. Where a band is
smooth its error follows the patch gradient's, and it falls with the grid
spacing as fast as $g$'s. Where sorted bands cross, the patch smooths the
kink and its gradient is wrong over the crossing cubes: in the energy
window of the crossing the result carries a bias of the order of the grid
spacing (an underestimate), of the same order as, and somewhat larger than,
the error of the trilinear alternative,
`band_delta_weights` contracted with $|\nabla E|^2$ at the nodes.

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
