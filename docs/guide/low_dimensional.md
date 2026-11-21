# One and two dimensions

The same functions handle zones of lower dimension: the dimension is that
of the data. In Python, {py:class}`~tres_serols.BandGrid` takes it from
the rank of `values`; in C++ the functions are overloaded on the grid type
({cpp:class}`tres_serols::BandGrid2D`, {cpp:class}`tres_serols::BandGrid1D`);
in Fortran, `band_dos` and `band_greens` are generic, resolved by the rank
of the arrays; in C, where nothing can be overloaded, the functions carry a
suffix (`tsrls_band_dos_2d`, `tsrls_band_dos_1d`).

## Two dimensions

```python
from tres_serols import BandGrid, band_dos, band_greens

# values: E_n at the nodes (i/Na, j/Nb)       (n_bands, Na, Nb)
# gradients: dE_n/du_a, reduced coordinates   (n_bands, Na, Nb, 2)
grid = BandGrid(values, gradients)
d = band_dos(grid, energies)
g = band_greens(grid, energies)
```

The three-dimensional algorithm one transverse level down. Each band is
interpolated by one bicubic Hermite patch per grid square, from the values
and gradients at its corners and the mixed derivatives (symmetrized
periodic central differences of the gradients). Each square is split into
leaves on which the band is certified monotone along an axis by the
Bernstein coefficients of its derivative (quadrants down to `max_depth`
where no axis can be certified, next to critical points); along that axis
every line is integrated exactly, from the roots of the cubic, and across
it by Gauss-Legendre with the smoothstep substitution, split where the
isocontour meets the leaf's faces. On the Green's-function path the
transverse rule is refined by bisection, since $\mathrm{Re}\,G$ along the lines is
logarithmically peaked wherever the isocontour meets a face or passes just
outside a leaf.

On the nearest-neighbour square lattice, $E = -2(\cos 2\pi u + \cos 2\pi
v)$, whose $g$ and $\mathrm{Re}\,G$ are complete elliptic integrals, the
RMS errors over the band at 8, 16 and 32 nodes per axis are
$1.2\times10^{-4}$, $7.4\times10^{-6}$, $4.6\times10^{-7}$ in $N$;
$2.1\times10^{-4}$, $1.8\times10^{-5}$, $1.0\times10^{-6}$ in $g$; and
$7.4\times10^{-4}$, $5.4\times10^{-5}$, $6.0\times10^{-6}$ in
$\mathrm{Re}\,G$. In two dimensions $g$ has a step at band edges and a
logarithmic divergence at saddle points; exactly at a saddle point's energy
the result is large and finite, as with any quadrature.

{py:func}`~tres_serols.band_delta_weights` returns the quadrature weights
of $\delta(E - E_n)$ at the nodes (node $(i, j)$), from the points of the
same rule: for any $f_n$ interpolated bilinearly from the nodes, $\int f_n
\delta(E - E_n)\,d^2k = \sum_m w_{nm}(E) f_n(\mathbf k_m)$, and summed over
the nodes they are $g$. In C, `tsrls_band_delta_weights_2d`; in Fortran,
`band_delta_weights` is generic, with `nodes(2, :)`.

{py:func}`~tres_serols.phonon_velocity_dos` does the same for phonons, a
(2, 2) or (1, 1) tensor per channel, with the velocity of each channel's
own model: the squares' patches, the touching pairs' blocks, the acoustic
models at $\Gamma$ (one per band, or the joint one, where $\nabla W =
-\nabla_{\mathbf x} P / P_W$ from $\det(W - H) = 0$); `lattice` takes the
in-plane vectors of a layer or the period of a wire. In C,
`tsrls_phonon_velocity_dos_2d` and `_1d`; in Fortran, the generic
`phonon_velocity_dos`.

{py:func}`~tres_serols.band_velocity_dos` works on layers and wires too,
with a (2, 2) or (1, 1) tensor per band and energy and, for the Cartesian
conversion, the in-plane lattice vectors as a (2, 2) `lattice` (the period
of a wire as (1, 1)); in C, `tsrls_band_velocity_dos_2d` and `_1d`.

## One dimension

```python
import numpy as np
from tres_serols import BandGrid, band_dos, band_greens

# values: E_n at the nodes u = i/N            (n_bands, N)
# gradients: dE_n/du, reduced coordinate      (n_bands, N) or (n_bands, N, 1)
grid = BandGrid(values, gradients)
d = band_dos(grid, energies)      # N(E), g(E) per band
g = band_greens(grid, energies)    # Re G(E), Im G(E) per band
```

Each band is interpolated by one cubic Hermite segment between
neighbouring nodes, from the values and derivatives at both ends (no finite
differences), and every segment is integrated exactly, in closed form, from
the roots of the cubic: the formulation of almaBTE's one-dimensional
Green's functions. As in three dimensions the zone has length 1 in the
reduced coordinate, so each band holds one state per unit cell.

The only error is the interpolation's: $O(h^4)$ in $N$ (and in
$\mathrm{Re}\,G$ outside the bands), $O(h^3)$ in $g$ and in
$\mathrm{Re}\,G$ inside them, which feel the interpolant's slope at the
crossings. At the edges of a band $g$ diverges as $1/\sqrt{|E - E_0|}$, the
van Hove singularity of one dimension.

## Phonons in one dimension

```python
from tres_serols import PhononGrid, phonon_dos, phonon_greens

# W = omega^2 and dW/du on the nodes u = i/N (+ offset)    (n_bands, N)
grid = PhononGrid(W, dW)
d = phonon_dos(grid, omega, gamma_acoustic_radius=2)   # N, g per band
g = phonon_greens(grid, W_query, gamma_acoustic_radius=2)
print(d.summary())
```

Every branch $W_n(q)$ is analytic and even in one dimension (so, unlike in
three dimensions, the acoustic bands need no joint treatment at
$\Gamma$), but a quasi-one-dimensional system (a nanowire or nanotube) has
**four** acoustic branches: a longitudinal and a torsional one, $W \propto
q^2$, and two flexural ones, $W \propto q^4$. No cubic segment from
$\Gamma$ can follow $q^4$: the Hermite cubic through $W = W' = 0$ at
$\Gamma$ and $(q/h)^4$ at the next node is $2x^3 - x^2$, negative over half
the segment, so the plain segments put spurious imaginary modes next to
$\Gamma$ and get the low-frequency DOS wrong (the run warns).

With `gamma_acoustic_radius` $= m$, every acoustic branch (one with $W = 0$
at $\Gamma$: four in a nanotube, three on a line through a crystal) is
replaced within $m$ segments of $\Gamma$ by the even polynomial $W(u) =
a_1 u^2 + a_2 u^4 + a_3 u^6 + a_4 u^8$ through the data (exactly with $m =
2$: values and derivatives at two nodes), integrated exactly from its
roots. Four terms are needed: with three, the $u^2$ term of a flexural
branch absorbs the higher orders and dominates at small $u$. The models
are in `d.lowdim.acoustic_models` and the summary.

On a WS₂ (6,6) nanotube (36 atoms, 64 points along the axis), $N(f)$
below 0.2 THz agrees with a dense count to $1.4 \times 10^{-4}$ with the
model, against $7 \times 10^{-3}$ without it.

:::{important}
**Rotational invariance.** The flexural branches go like $q^4$ only if the
force constants satisfy the rotational sum rules (Born–Huang) and the
Huang invariances, which finite-supercell calculations of low-dimensional
systems usually break: the flexural branches then turn imaginary (or
linear) near $\Gamma$. The library cannot repair that from the bands; it
warns when the acoustic bands go negative near $\Gamma$ or a model has a
negative $u^2$ term (in two dimensions, when a model goes negative).
Correct the force constants first (e.g. with hiphive
for two-dimensional systems, or pulgon_tools for one-dimensional ones).
:::

In C, `tsrls_phonon_dos_1d` and `tsrls_phonon_greens_1d` take a
`tsrls_phonon_grid_1d`; in Fortran, `phonon_dos` and `phonon_greens` are
generic, with `values(N, n_bands)` and a scalar `offset`.

## Phonons in two dimensions

```python
# W = omega^2 and its gradients on the nodes (i/Na, j/Nb) (+ offset)
grid = PhononGrid(W, dW)            # (n_bands, Na, Nb), (n_bands, Na, Nb, 2)
d = phonon_dos(grid, omega, gamma_acoustic_radius=2)
g = phonon_greens(grid, W_query, gamma_acoustic_radius=2)
```

The flexural (ZA) branch of a layer goes like $q^4$, and the bicubic
patches next to $\Gamma$ fail as the cubic segments do in one dimension:
along any line through $\Gamma$ they are $2x^3 - x^2$, negative over half
the square (the run warns). With `gamma_acoustic_radius` $= m$, every
acoustic branch is replaced within $m$ squares of $\Gamma$ by an even
polynomial in the reduced coordinates, $W = \sum_{d = 2, 4, 6, 8}
\sum_{p+q=d} c_{pq}\, x_1^p x_2^q$ with $x_a = u_a / u_{\max,a}$ (degrees
2 and 4 only for $m = 1$), fitted by least squares to the values and
gradients at the window's nodes. It follows the $q^4$ of the flexural
branch and the $q^2$ of the in-plane ones at leading order in every
direction, as long as their angular dependence is polynomial. Along each
ray from $\Gamma$ the model is a polynomial of degree at most 4 in $s =
r^2$, integrated exactly from its roots; across the rays, Gauss–Legendre
refined by bisection, split where the isocontour meets the window's edge.

A single acoustic branch need not be polynomial in the direction: in an
anisotropic layer the in-plane branches' $q^2$ coefficients are the
eigenvalues of the Christoffel matrix, with square roots in their angular
dependence (on a square lattice with springs 1 and 2 along x and y, the
per-band models get the low-frequency DOS 4 % wrong). What is polynomial
is the acoustic bands' effective dynamical matrix $H(\mathbf q)$, and
with it the coefficients of $\det(W - H)$. So the acoustic bands are
modelled jointly, a channel of their own within the window (as in three
dimensions, the channels' rows are partial and add up to the totals):

- **With the eigenvectors** (`PhononGrid(W, dW, eigenvectors=U)`, best
  with `velocity_matrices` too): their block $H(\mathbf x)$, in a frame
  aligned with the acoustic subspace at $\Gamma$, as a matrix polynomial
  fitted to its values and gradients (by the Frobenius norm of the misfit,
  which does not depend on the frame, so that the model does not depend on
  the basis of the degenerate acoustic subspace the eigensolver returned
  at $\Gamma$). Along each ray $\det(W - H)$ is a
  polynomial, integrated exactly from its roots, and the projected
  quantities follow from $\mathrm{adj}(W - H)$: the polarizations'
  direction-dependent limit at $\Gamma$ comes from the model, not from the
  (arbitrary) eigenvectors at the $\Gamma$ node.
- **Without them**, the acoustic bands of order $q^2$ (not the flexural
  ones, marked or growing like $q^4$ next to $\Gamma$: with them the
  polynomial's smallest root would carry the large relative error of its
  last coefficient) through the coefficients of their characteristic
  polynomial, the symmetric functions of their eigenvalues, each fitted
  as an even polynomial; but only where these fit the window's nodes
  better than the per-band models (products of bands compound their
  higher-order terms, so for nearly isotropic branches, as in graphene,
  the per-band models are better).

On the anisotropic square lattice (24 × 24 nodes) the low-frequency DOS
is then right to $10^{-6}$ (the block) or $10^{-8}$ (the characteristic
polynomial), against 4 % per band, and the projected DOS to $2 \times
10^{-6}$, against 10 %. `d.lowdim.acoustic_joint` describes the
joint model; the run falls back to per-band models (with a warning) when
another band touches the acoustic ones within the window, or, for the
block, when their subspace turns too far there for an aligned frame.

On graphene (24 × 24 nodes, `gamma_acoustic_radius=2`), the ZA branch's
count $N(f)$ (f the frequency) agrees with an exact ray-by-ray reference to $6 \times
10^{-4}$ at 0.05 THz and better above; the plain patches are 24 % off
there (3 % at 36 × 36). On the hiphive-corrected MoS₂ monolayer the
model's error at 0.05 THz is $2 \times 10^{-3}$, against 11 % without it;
with the uncorrected constants the run warns that the acoustic band is
negative next to $\Gamma$, and the spurious imaginary region inflates the
ZA count at 0.05 THz fivefold.

In C, `tsrls_phonon_dos_2d` and `tsrls_phonon_greens_2d` take a
`tsrls_phonon_grid_2d`; in Fortran, `phonon_dos` and `phonon_greens` are
generic, with `values(Na, Nb, n_bands)`, `gradients(2, Na, Nb, n_bands)`
and `offset(2)`.

### Touching pairs

In two dimensions two bands generically meet at isolated points, Dirac
cones (graphene's ZA and ZO, and its LA and LO, at K), and along lines
where symmetry protects it. Next to a contact each band has a conical
kink that no bicubic patch can follow. With the eigenvectors, the
squares with a corner within `alpha` cells of a contact (the Newton
estimate $g / \lvert\nabla g\rvert$ of the distance, $g$ the gap) go
through the pair's 2 × 2 block instead, $H = S/2 + \mathbf v \cdot
\boldsymbol\sigma / 2$ in a frame aligned with the pair's subspace, whose
components are smooth through the contact. They are interpolated
bicubically, from the velocity matrices or by finite differences
(`fd_order`), and $\det(W - H)$ along a line, a polynomial of degree 6,
is integrated exactly from its roots, on leaves of the square where it is
certified monotone along the lines. Unlike in three dimensions, point
contacts get this treatment too: a cone's squares are not a negligible
part of the zone.

```python
grid = PhononGrid(W, dW, eigenvectors=U, velocity_matrices=V)
d = phonon_dos(grid, omega)
d.channels        # ((0,), (0, 1), (1,), ...): band 0 alone, the pair, ...
d.lowdim.pair_squares  # {(0, 1): 64}: the squares through each pair's block
d.lowdim.notes         # what the plan left per band, and why
```

As in three dimensions the channels are partial: band 0's row holds its
squares integrated alone, the pair's row its block's squares, and they
add up to the totals. A square stays per band when two pairs sharing a
band need it (three bands meeting), when another band comes within a
numerical tolerance of the pair in its stencil, or when the pair's
subspace turns too far from the first corner's for an aligned frame
(overlap below `min_overlap`); `allowed_pairs` restricts the treatment.
Without the eigenvectors every band goes on its own and the contacts are
only noted.

On a model with four Dirac cones (24 × 24 nodes) the pair's $N$ is right
to $2 \times 10^{-5}$, against $10^{-3}$ per band; on graphene (48 × 48,
against 96 × 96) the largest DOS error drops from $3.8 \times 10^{-2}$ to
$7 \times 10^{-3}$.

### Layers with a horizontal mirror

A layer symmetric about its mid-plane (graphene, h-BN, an MoS₂ monolayer,
any slab with a horizontal mirror $\sigma_h$) has a dynamical matrix that
commutes with $\sigma_h$ at every in-plane $\mathbf q$: its modes split
into an even and an odd sector, which do not interact, so their bands
cross exactly, along lines of the zone (in graphene, the out-of-plane ZO
crosses the in-plane TA and LA). Sorted by energy across the sectors, the
bands have kinks along those lines; the touching pairs take most of them,
but not the squares where three bands meet. Given the mirror, the bands are
sorted within each sector instead, and the crossings between sectors
disappear:

```python
from tres_serols import PhononGrid, layer_mirror

M = layer_mirror(cell, scaled_positions, numbers)   # (3 n_atoms, 3 n_atoms)
grid = PhononGrid(W, dW, eigenvectors=U, velocity_matrices=V, mirror=M)
d = phonon_dos(grid, omega, gamma_acoustic_radius=2, n_flexural=1)
d.lowdim.sectors   # (4,): bands 0-3 even (in plane), 4-5 odd, for graphene
d.channel_labels   # ('even-0', ..., 'odd-1')
```

`layer_mirror` finds the mirror plane of a layer whose cell has $\mathbf
a_1$ and $\mathbf a_2$ in the xy plane and $\mathbf a_3$ along z, and
returns the permutation of the atoms it swaps times diag(1, 1, −1) per
atom (for graphene, just a sign on the z components; for MoS₂, the two S
atoms exchanged). At each node the eigenvectors of degenerate bands are
rotated to definite parity, with the velocity matrices (without them the
gradients at those nodes are taken by finite differences of the sorted
bands, with a warning), and the bands renumbered: the even sector first,
each sector sorted by energy. Pairs and the acoustic bands' block stay
within a sector: in graphene TA and LA are modelled jointly in the even
sector and ZA alone in the odd one. The run checks that the matrix is an
orthogonal involution and commutes with the dynamical matrix at every
node; a layer without $\sigma_h$ (buckled, AB-stacked, on a substrate) has
avoided crossings instead, for the pairs. In C the mirror is the `mirror`
field of `tsrls_phonon_grid_2d`; in Fortran, the optional `mirror(n, n)`
argument of the two-dimensional procedures.

## Flexural branches

```python
d = phonon_dos(grid, omega, gamma_acoustic_radius=2, flexural_bands=[0])
```

The models above are fitted, so the $q^2$ term of a flexural branch is not
exactly zero. It is small and shrinks quickly with the grid, but at low
enough frequencies it dominates the $q^4$: a positive one makes the branch
too stiff there (too few states), a negative one too soft. Since $N$
itself goes to zero, the relative error grows without bound as
$\omega \to 0$. `flexural_bands` names the flexural branches (0-based, in
one and two dimensions, with `gamma_acoustic_radius`), and their models
then have no $q^2$ term ($a_1 = 0$ in one dimension, no terms of degree 2
in two). The library does not decide by itself that a branch is
flexural (an in-plane or torsional one genuinely has a $q^2$ term), so this
is the caller's choice; marking a band that is not acoustic is an error.
Instead of naming them, `n_flexural=1` (a layer) or `n_flexural=2` (a
nanowire or nanotube) marks that many: the acoustic bands growing fastest
next to $\Gamma$, by $\mathbf x \cdot \nabla W / W$ at the nodes next to
it (2 for a branch like $q^2$, 4 for one like $q^4$; the summary shows
which). The diagnosis of broken rotational invariance still uses the free
fit.

The ZA branch's $N(f)$ on graphene, relative to the exact ray-by-ray
reference:

| Grid | | 0.01 THz | 0.02 THz | 0.05 THz | 0.2 THz |
|---|---|---|---|---|---|
| 12 × 12 | fitted | +68 % | +29 % | +9.8 % | +1.8 % |
| | flexural | $-1.3 \times 10^{-3}$ | $-1.3 \times 10^{-3}$ | $-1.3 \times 10^{-3}$ | $-1.2 \times 10^{-3}$ |
| 24 × 24 | fitted | $+4.1 \times 10^{-3}$ | $+1.9 \times 10^{-3}$ | $+6.4 \times 10^{-4}$ | $+4.6 \times 10^{-5}$ |
| | flexural | $-3.4 \times 10^{-5}$ | $-3.4 \times 10^{-5}$ | $-3.4 \times 10^{-5}$ | $-3.3 \times 10^{-5}$ |

In C, the options' `flexural_bands` and `n_flexural_bands`, or
`n_flexural`; in Fortran, the allocatable `flexural_bands` of
`phonon_options_t` (1-based, as every band index there), or `n_flexural`.

## Projected quantities

```python
grid = PhononGrid(W, dW, eigenvectors=U)   # U: (N, n, n) or (Na, Nb, n, n)
p = phonon_pdos(grid, omega, gamma_acoustic_radius=2)        # (n_modes, n)
gm = phonon_greens_matrix(grid, W_query, (3, 3), gamma_acoustic_radius=2)
dw = phonon_delta_weights(grid, W_query, gamma_acoustic_radius=2)
```

The projected DOS, the supercell Green's matrix and the delta-function
weights work as in three dimensions (see {doc}`phonons`): the phase
$e^{2 \pi i \mathbf q \cdot \mathbf R}$ is integrated exactly along each
line (or ray), the eigenvector products are interpolated between the
nodes (linearly in one dimension, bilinearly in two), and the bands are
integrated one by one, so the weights are diagonal in band space. The
supercell has a single size (an int) in one dimension and two sizes in
two. Against the integrals of the exact dynamical matrix of a diatomic
chain and of a square lattice, $\Gamma^{PV}$ and $\Gamma^\delta$ converge
at second order: $3.2 \times 10^{-3}$ and $8.0 \times 10^{-4}$ with 32
and 64 nodes in one dimension, $1.8 \times 10^{-3}$ and $6.3 \times
10^{-4}$ on 12 × 12 and 24 × 24 nodes in two.

At $\Gamma$ the acoustic bands are degenerate, so the eigenvectors there
are arbitrary within their subspace. The products' limit at $\Gamma$ is
well defined, but depends on the direction.

In one dimension, within two nodes of $\Gamma$, each acoustic band's
product is $f_b(u) = \mathrm{Tr}[\Pi_b(u)\,\tilde A(u)]$.
- $\tilde A = F^\dagger A F$ is the operator in the acoustic frame closest
  to $\Gamma$'s eigenvectors. It is smooth through $\Gamma$, so it is the
  polynomial through the five nodes $-2 \dots 2$, $\Gamma$'s own value
  $\tilde A(0) = T^\dagger A T$ included.
- $\Pi_b$ is the band's projector in that frame, smooth on each side of
  $\Gamma$. It is the quadratic through that side's nodes 1, 2 and 3,
  which is exact for the even quadratic variation of rotating
  polarizations.

In two dimensions the window's acoustic block gives the limit. The
projected operator in the aligned frame, smooth through $\Gamma$, is fitted
by a polynomial over the window's nodes, with its constant term taken from
the $\Gamma$ node. It is then contracted with $\mathrm{adj}(W - H)$ along
each ray. On graphene (24 × 24 nodes, with the velocity matrices) the x and
y shares of the low-frequency projected DOS, equal by symmetry, agree to
$6 \times 10^{-4}$, against 30 % with the plain patches; without the
velocity matrices, to $8 \times 10^{-3}$.

Where the block cannot be used (on 12 × 12 nodes graphene's acoustic
subspace turns too far within the window for an aligned frame), the
per-band products are a polar fit over the window's nodes instead,
$\sum_j \sigma^{2j} f_j(\phi)$ with trigonometric $f_j$. It is cruder (7 %
there). A band alone at $W = 0$ in its sector, such as a layer's flexural
band in the odd sector, has a unique eigenvector at $\Gamma$. Its fit takes
the limit from $\Gamma$'s node, $f_b(\Gamma) + \sum_{j \ge 1} \sigma^{2j}
f_j(\phi)$.

These constructions use $\Gamma$'s own data for what the operator does at
$\Gamma$. That matters for operators that annihilate the rigid translations,
such as a defect's bond perturbation: their acoustic products vanish there
and grow like $q^2$. Linear interpolation, an extrapolated value at
$\Gamma$, or a fit free to choose its constant all leave a lower-order
error, which dominates at low frequency. On a diatomic chain, with $b$ the
two atoms' displacement against each other, $b^\dagger \Gamma^\delta b$
was 13 % to 930 % too large on 16 nodes as $W$ fell from $0.02$ to
$3 \times 10^{-4}$. It is now within $3 \times 10^{-5}$ of the exact value
throughout (with `gamma_acoustic_radius=2`). Without that radius the bands
near $\Gamma$ are cubic patches, and it is within $5 \times 10^{-3}$.
Where a band is modelled on its own but is degenerate with other acoustic
bands at $\Gamma$ in its sector, the 2D polar fit is not anchored, and a
warning says so.

In C, `tsrls_phonon_pdos_1d`, `tsrls_phonon_greens_matrix_1d`,
`tsrls_phonon_delta_weights_1d` and their `_2d` counterparts, read with the
three-dimensional accessors; in Fortran, `phonon_pdos`,
`phonon_greens_matrix` and `phonon_delta_weights` are generic, with
`eigenvectors(n, n, N)` or `(n, n, Na, Nb)`.

## Three-phonon processes in layers

{py:func}`~tres_serols.three_phonon_weights` and
{py:class}`~tres_serols.ThreePhononIntegrator` take a two-dimensional
{py:class}`~tres_serols.PhononGrid` as they take a three-dimensional one
(see {doc}`phonons`): the weights of
$\delta(\omega - \omega_k(\mathbf q + s\mathbf q') + s\,\omega_j(\mathbf
q'))$ at the nodes $\mathbf q' = (i, j)$, for any quantity interpolated
bilinearly between them. Where an acoustic branch goes to zero, the
squares around the cone are split into two triangles with their apex at
it, in coordinates $(\rho, t)$ with logarithmic radial panels, whose
cells are interpolated bicubically; there the acoustic branches come from
the same models at $\Gamma$ as the phonon paths' (the block of the
acoustic bands of one sector, per-band models for the others), fitted
within `gamma_acoustic_radius` steps, the `n_flexural` flexural ones with
no terms of degree 2. A layer's ZA branch, $\omega \propto q^2$, is then
treated along its own rays, where the smearing of ShengBTE-like codes has
the least to work with (its width follows the group velocity, which
vanishes at $\Gamma$).

```python
from tres_serols import PhononGrid, ThreePhononIntegrator, layer_mirror

grid = PhononGrid(W, grad_W, eigenvectors=U,      # (n, Na, Nb), ...
                  velocity_matrices=V, mirror=layer_mirror(cell, pos, num))
integrator = ThreePhononIntegrator(grid, n_flexural=1)
r = integrator.weights((i, j), -1, omega)          # node r.node: (i, j)
```

With the grid's `mirror`, the composite bands are built from the bands
sorted within its even and odd sectors, whose crossings (in graphene, ZO
with TA and LA) are then no kinks; the weights are still reported in the
grid's band numbering, node by node. On graphene, the phase space of the
modes at $\mathbf q = (1/4, 1/6)$ is at most 0.9 %, 0.2 % and 0.01 % off
at 24, 48 and 96 nodes per axis (against 192); without the sectors, up to
5.6 % off at 24 and still 2.8 % at 48. ShengBTE's adaptive Gaussians on the
same grids stay 1-4 % off (`scalebroad` 1) and tens of percent off
(`scalebroad` 0.1). A query costs 0.01 to 0.1 s from 24 to 192 nodes per
axis.

In C, `tsrls_three_phonon_weights_2d` and the
`tsrls_three_phonon_integrator_2d_*` functions (`acoustic_velocities`
of shape (2r + 1, 2r + 1, 2, 3, 3)); in Fortran, `three_phonon_weights`
and the integrator's `init` are generic, with `q(2)` and `nodes(2, :)`.

## Subperiodic systems and sections of a zone

A layer, a wire or a tube has its atoms in three dimensions but only one
or two periodic directions, and codes such as phonopy give Cartesian
group velocities $\partial\omega/\partial\mathbf q$ and velocity matrices
$U^\dagger (\partial D/\partial\mathbf q) U$. The grids take derivatives
with respect to the reduced coordinates $u_a$ of $\mathbf q = \mathbf q_0
+ \sum_a u_a \mathbf b_a$, which these helpers produce from the periodic
reciprocal vectors $\mathbf b_a$ (the rows of `b`, (d, 3)):

```python
from tres_serols import reduced_gradients, reduced_velocity_matrices

b = np.linalg.inv(cell).T[:2]               # a layer: the in-plane b_1, b_2
dW = reduced_gradients(omega, v, b)         # 2 |omega| v . b_a, (n_bands, Na, Nb, 2)
V = reduced_velocity_matrices(Vq, b)        # (Na, Nb, 2, n, n) from (Na, Nb, 3, n, n)
grid = PhononGrid(np.sign(omega) * omega**2, dW, eigenvectors=U,
                  velocity_matrices=V)
```

`b` must be in the units of the wave vector the derivatives are taken
with respect to. Phonopy's group velocities (THz Å) are derivatives with
respect to $\mathbf q$ in 1/Å without the factor $2\pi$, so `b` is the
rows of `inv(cell).T`, `cell` the lattice vectors as rows (checked against
finite differences of graphene's frequencies in `tests/test_subperiodic.py`).

A section of a crystal's zone, a line or a plane at fixed transverse wave
vector (the one-dimensional problem of almaBTE's `Green1d_factory`), is
periodic along integer combinations $\mathbf G_a$ of the crystal's
reciprocal vectors. `zone_section(q0, G, shape)` lays out its nodes
$\mathbf q_0 + \sum_a (i_a/n_a) \mathbf G_a$ (reduced coordinates, in the
grids' order; node 0 is $\mathbf q_0$, so with $\mathbf q_0 = 0$
$\Gamma$ is a node at offset 0), `line_through_zone(q0, G, n)` is the
one-dimensional case, and `section_vectors(G, B)` gives the
$\mathbf G_a$ in Cartesian coordinates, the `b` of `reduced_gradients`:

```python
G = [0, 0, 1]
line = line_through_zone([0.1, 0.2, 0.0], G, 48)    # (48, 3), reduced
omega, v = ...                                      # at the Cartesian line @ B
dW = reduced_gradients(omega, v, section_vectors([G], B))[..., 0]
d = phonon_dos(PhononGrid(np.sign(omega) * omega**2, dW), omega_query)
```

As in three dimensions, the results count one state per band and unit
cell, the section's zone having measure 1. In C the helpers are
`tsrls_reduced_gradients`, `tsrls_reduced_velocity_matrices`,
`tsrls_zone_section` and `tsrls_section_vectors`; in Fortran,
`reduced_gradients(omega, v, b, dw)` with `v(3, n)`, `b(3, d)` and
`dw(d, n)` (flattened grids, reshaped back with `reshape`),
`reduced_velocity_matrices(cartesian, b, reduced)` on `(n, n, 3, :)`,
`zone_section(q0, G, n, points)` with `G(3, d)` and `points(3, n_1 ...
n_d)` in the grids' order (the first index fastest), and
`section_vectors(G, recip, vectors)` with the reciprocal vectors as
columns.

## Comparisons on real force constants

Four scripts in `validation/` exercise the one- and two-dimensional paths
on real force constants (from `data/` in the repository, one
directory per system with a README on its origin). Each writes a PDF;
`validation/lowdim_phonopy.py` samples phonopy's dynamical matrix on a
section of the zone, in the gauge periodic in reduced coordinates, with the
velocity matrices. Frequencies are $f$ in THz where they come from phonopy,
and $\omega = 2\pi f$ in rad/ps where almaBTE's units are used.

| Example | Compared with | Result |
|---|---|---|
| `lowdim_graphene_demo.py`: graphene, 24 × 24 nodes | phonopy's tetrahedra on 600 × 600; an exact ray-by-ray count at low $f$ | mean DOS error 1.6 % (tetrahedra on 24 × 24: 8.2 %); projected DOS in and out of plane on top of the reference; the acoustic count right to $10^{-4}$ below 0.4 THz (plain patches: 24 % at 0.05 THz) |
| `lowdim_mos2_demo.py`: MoS₂, raw and hiphive-corrected constants, 24 × 24 | the same | the raw constants warned about (imaginary ZA), the corrected ones clean; acoustic count to $8 \times 10^{-4}$ (plain: 33 %; raw: 5 times too many states at 0.03 THz); mean DOS error 0.26 % (tetrahedra: 6.4 %) |
| `lowdim_ws2_nanotube_demo.py`: WS₂ (6,6) tube, 64 nodes, `n_flexural=2` | dense sampling; phonopy's tetrahedra on 1 × 1 × 4096 | acoustic count to $3 \times 10^{-3}$ at 0.005 THz (plain: 25 %, tetrahedra on 64 nodes: −99 %); mean DOS error 3.6 % (tetrahedra: 9.9 %) |
| `almabte_line_crosscheck.py`: a line through graphene's zone, against almaBTE's `Green1d_factory` | almaBTE on the same nodes, through `validation/almabte/greens1d_driver.cpp` | within a cell the two agree to $10^{-11}$ (the same cubic Hermite segments); between cells 0 and 7 the exact phases give mean errors 4 to 8 times smaller than almaBTE's node phases (7.8 % against 59 % on 16 nodes, 1.2 % against 5.3 % on 64) |

The phonopy references need memory: phonopy's tetrahedron weights take
about 90 bytes per q-point and frequency for graphene's six bands (32 GB
for 600 × 600 and 1000 frequencies at once), so
`lowdim_phonopy.mesh_dos` computes them in chunks of frequencies (2–3 GB
at the peak).
