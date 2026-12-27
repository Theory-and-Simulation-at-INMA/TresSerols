# Phonons

Phonon bands get two joint treatments on top of the per-band engine:
touching bands go through their effective 2×2 blocks, and the three
acoustic bands at $\Gamma$ through their 3×3 block. In polar crystals the
optical bands can also be integrated near $\Gamma$ through their
direction-dependent part ({ref}`polar crystals
<phonons-nonanalytic-gamma>`).

## Why $W = \omega^2$, not $\omega$

Acoustic branches go like $\omega \sim c|\mathbf k|$ near $\Gamma$, which is
not differentiable there. $W = \omega^2 \sim c^2|\mathbf k|^2$ has a
continuous gradient there (a quadratic minimum), and that is what the
tricubic Hermite interpolation needs. (With a direction-dependent sound
velocity $c(\hat{\mathbf k})$ the individual acoustic bands are still not
twice differentiable at $\Gamma$; their 3×3 block is, which is why
{ref}`the acoustic bands at Γ <phonons-acoustic-gamma>` are treated
jointly.) The grid therefore holds $W$ and its gradients. From
$\omega$ and $\nabla\omega$, convert first: $W = \omega^2$,
$\nabla W = 2\omega\,\nabla\omega$. The conversion is exact, and
$\nabla W \to 0$ as $\omega \to 0$.

$W$ may be negative (soft or unstable modes): nothing in the integration
assumes $W \ge 0$.

## The grid

```python
from tres_serols import PhononGrid

grid = PhononGrid(
    W, grad_W,               # (n, Na, Nb, Nc), (n, Na, Nb, Nc, 3)
    eigenvectors=U,          # (Na, Nb, Nc, n, n), periodic gauge
    velocity_matrices=V,     # (Na, Nb, Nc, 3, n, n): U^H dD/du U
    offset=0.0,              # reduced position of node (0, 0, 0)
)
```

- The **eigenvectors** must be in a gauge periodic in reduced coordinates.
  Codes such as phonopy attach atomic-position phases;
  {py:func}`tres_serols.remove_position_phases` removes them.
- The **velocity matrices** $U^\dagger\,\partial D/\partial u_a\,U$ (e.g. from
  phonopy's `DerivativeOfDynamicalMatrix`) make the blocks' gradients exact
  instead of finite differences over the grid, and are needed for the
  treatment at $\Gamma$. Only each block's own elements are read.

## The two paths

```python
from tres_serols import phonon_dos, phonon_greens

d = phonon_dos(grid, omega)      # N(ω), g(ω); ω < 0: imaginary modes
print(d.summary())               # which pairs touch, which cubes got which treatment
d.dos.total, d.dos.per_channel, d.N.total
d.sum_rule_error()

g = phonon_greens(grid, W_query)  # Re G(W), Im G(W)
g.re_g.total, g.im_g.per_channel
```

The DOS path takes frequencies and returns
$g(\omega) = 2|\omega|\,g_W(\omega^2)$ and $N(\omega) = N_W(\omega^2)$; the
Green's-function path takes $W$, the variable $G$ is naturally a function of.
Internally both integrate in $W$.

Results are **per channel**: a band on its own (in the cubes where it was
integrated alone), a pair (in its block's cubes) or the acoustic bands (in
the $\Gamma$ treatment's cubes). The rows are partial and add up to the
totals; `channels` and `channel_labels` say which is which.

What a run finds questionable but survives (a model that cannot follow a
band, a fallback taken) it reports in the result's `warnings` and, in
Python, as a `TresSerolsWarning`, a `UserWarning` of its own:
`warnings.simplefilter("error", TresSerolsWarning)` makes every one an
error, without touching other packages' warnings.

## Projected quantities

Two more paths weight the integrals by the eigenvectors $U(\mathbf q)$ (of
the mass-weighted dynamical matrix, columns in band order); both need the
eigenvectors.

```python
from tres_serols import phonon_pdos, phonon_greens_matrix

p = phonon_pdos(grid, omega)          # (n_modes, n_omega)
p.pdos[3 * atom + axis], p.total      # the modes add up to the DOS

m = phonon_greens_matrix(grid, W_query, supercell=(2, 2, 2))
m.pv, m.delta             # (n_W, dim, dim), Hermitian
m.greens                               # G = pv - i pi delta
```

- The **projected DOS** is, per mode $a$ (a row of the eigenvectors: an
  atom's Cartesian component),
  $g_a(\omega) = 2|\omega| \int \sum_n |U_{an}|^2\,
  \delta(\omega^2 - W_n)\,d^3q$.
- The **supercell Green's matrix** is $G = (W - D)^{-1}$ between the modes
  of a supercell of $L_1 \times L_2 \times L_3$ unit cells, of dimension
  $n L_1 L_2 L_3$ (rows and columns: the cell $(l_1, l_2, l_3)$ in C order,
  then the mode). Its block between cells $c$ and $c'$ is
  $\int e^{2\pi i\,\mathbf q\cdot(\mathbf R_c - \mathbf R_{c'})}\,
  U (W - \Lambda)^{-1} U^\dagger\,d^3q$, for a dynamical matrix in the
  periodic gauge
  $D(\mathbf q) = \sum_\mathbf{R} D(0, \mathbf R)\,
  e^{2\pi i\,\mathbf q\cdot\mathbf R}$. It comes as the two Hermitian
  matrices of $G = \Gamma^{PV} - i\pi\,\Gamma^\delta$.

The quadrature is the same as for the scalar paths, with an extra
factor in the integrand: the products of eigenvector components are
interpolated trilinearly between the nodes (for jointly treated bands, the
projections onto their block's frame, rotated into each node's
eigenvectors), and the phase $e^{2\pi i\,\mathbf q\cdot\mathbf R}$ is
integrated exactly. The traces are the scalar paths' results to rounding;
the off-diagonal elements converge at second order in the grid spacing.
The grid resolves $|R_i| < N_i/2$ only (beyond, $\mathbf R$ aliases with
$\mathbf R - \mathbf N$); a warning flags supercells reaching past
$N_i/4$. In three dimensions the cubes are integrated slab by slab (the
cubes $(i, \cdot, \cdot)$ for one $i$): a plane of nodes is complete once
the slabs on both sides of it are done, and is then contracted into
$\Gamma(\mathbf R)$ and released, so that only three planes of per-node
weights are held at a time. Energies are processed in chunks so that
these weights stay within `projected_memory_mb`.

These paths can take hours on fine grids with large supercells, so they
report their progress on request: the stage, the chunk, the fraction of
the work done and the time elapsed. The stages are `setup`, then per
chunk of energies `Gamma model` (with the acoustic model at Γ) and
`cubes` (in one and two dimensions `weights` and `contraction`), and
finally `done`. A report is made at the start of each
stage of each chunk and, within a stage, every `progress_interval`
seconds (default 10). The fraction counts the cubes integrated (in one and
two dimensions, the energies). It is an estimate, because cubes differ in
cost, so the time left derived from it is approximate. In Python, `progress=True` prints a
line per report to stderr:

```text
tres_serols: cubes, chunk 2/4 (energies 1/4), 31.2 %, 9 h 41 min elapsed, about 21 h 22 min left
```

A callable instead receives a `PhononProgress`. In C++ the callback is
`PhononOptions::progress`. In C it is `tsrls_phonon_options.progress` with
`progress_data`, and `tsrls_progress_stderr` is the printer above. In
Fortran, `phonon_options_t` has `progress = .true.` or a `progress_callback`
of your own (`c_funloc` of a `bind(c)` module procedure: some compilers,
flang among them, cannot call an internal procedure through its C
address). Reports are always made on the calling thread, so the callback
needs no locking. Raising an exception from it (C++, Python) or returning
nonzero (C, Fortran: status `tsrls_stopped`) stops the computation. In
Python, Ctrl-C stops it at the same moments, whether or not `progress` is
given.

Around $\Gamma$ (with `gamma_acoustic_radius`) the acoustic bands' products
are not interpolated trilinearly. Projected onto the acoustic block's frame,
they are fitted by a polynomial over the model's box, and the fit takes its
constant term from the $\Gamma$ node itself. This matters for operators
that annihilate the rigid translations, such as a defect's bond
perturbation contracted with $\Gamma^\delta$ for a Born or $t$-matrix
scattering rate. Their projections onto the acoustic modes vanish at
$\Gamma$ and grow like $q$, so their spectral weight vanishes as a power of
$\omega$ (as $\omega^3$ for $b^\dagger \Gamma^\delta b$ in three
dimensions). A fit free to choose its constant term would add one of the
order of what the polynomial cannot represent over the box. That error
does not vanish with $\omega$, so at low frequency it dominates, with
either sign, and scattering rates can come out negative. Anchored, these
quantities keep their power law, and their error is the ordinary mesh
error. The same holds in one and two dimensions (see
{doc}`low_dimensional`). The library takes the translations to be the
eigenvectors of the acoustic bands at $\Gamma$, so the force constants must
obey the acoustic sum rule. The operator must annihilate that subspace too,
which can be checked as $\lVert V U_A(\Gamma) \rVert$, with $U_A(\Gamma)$
the acoustic columns of `grid.eigenvectors` at $\Gamma$. Positivity is not
guaranteed in general: a polynomial fit is not a positive functional, so
check the sign on coarse grids.

### The delta function's weights at the nodes

Both paths contract per-node weights: at each energy, Hermitian band-space
matrices $\mathrm{Wt}_m$ at the nodes $m$, in the basis of the node's
eigenvectors $U_m$ (a band's own entry, and the entries between the bands
of a pair or of the acoustic block where those are integrated jointly).
{py:func}`~tres_serols.phonon_delta_weights` returns them, sparsely, with
the one-cell $\Gamma^{PV}$ and $\Gamma^\delta$:

```python
from tres_serols import phonon_delta_weights

d = phonon_delta_weights(grid, W_query)
d.pv, d.delta              # (n_W, n, n), as for one cell
s = slice(d.start[w], d.start[w + 1])  # the entries of energy w:
d.node[s], d.row[s], d.col[s], d.value[s]  # (Wt at node (i, j, k))[row, col]
```

They are the quadrature weights of the delta function, with no smearing:
for any matrix $A$ interpolated trilinearly from its values $A_m$ at the
nodes,
$\int \mathrm{Tr}[A(\mathbf q)\,\delta(W - D(\mathbf q))]\,d^3q
= \sum_m \mathrm{Tr}[\mathrm{Wt}_m\,U_m^\dagger A_m U_m]$, and
$\Gamma^\delta = \sum_m U_m \mathrm{Wt}_m U_m^\dagger$. They resolve an
integral over an isoenergy surface by the grid's modes, e.g. the
transition rates from a state to each mode of the grid in elastic
scattering. They are nonzero only at the corners of the cubes that the
isosurface crosses.

### Degenerate nodes

At a node where several bands have the same $W$ (at $\Gamma$, at the
zone's high-symmetry points, along symmetry lines), their eigenvectors are
not unique: any orthonormal basis of the degenerate subspace is an equally
valid output of an eigensolver. A band integrated on its own gives the node
a weight $w_n$ of its own, so the node's contribution
$\sum_n w_n\,|e_n\rangle\langle e_n|$ depends on the basis the eigensolver
happened to return, unless the $w_n$ of the group agree. The projected
results (the projected DOS, the supercell Green's matrix, the delta
weights) inherit that dependence, by up to a few per cent of the largest
entry of the one-cell Green's matrix; the traces, and so the DOS, do not.

By default (`average_degenerate=True`) each such weight is replaced by its
mean over the band's degenerate group at the node. The node's contribution is
then the mean times the projector onto the degenerate subspace, the same in
every basis, and the group's total weight, hence the DOS, is unchanged.
Bands integrated jointly (a touching pair, the acoustic block, the acoustic
model at $\Gamma$) already turn with the basis and keep their weights. A
group is a run of consecutive bands whose $W$ differ by at most
`degenerate_tolerance` (default $10^{-8}$) times the largest $|W|$ on the
grid; degeneracies required by symmetry come out of an eigensolver split
only by rounding, far inside it.

The single bands' weights are held apart until their means are taken,
which takes about a third more memory for the node weights in three
dimensions and twice as much in one and two (within
`projected_memory_mb`). With the option off, the weights are those of
each band in the eigensolver's basis:

```python
m = phonon_greens_matrix(grid, W_query, (2, 2, 2), average_degenerate=False)
```

What the averaging cannot reach is a degenerate group that straddles two
jointly treated pairs. In silicon, bands 3 and 4 (LO and TO) are
degenerate at some nodes while the plan treats the pairs (2, 3) and
(4, 5) jointly: a change of basis within {3, 4} mixes a band of one pair
with a band of the other, and both pairs' frames change with it. The
dependence left is small (of the order of $10^{-4}$ of the largest entry
of the one-cell Green's matrix in silicon); with the pairs off
(`allowed_pairs=()`) only rounding remains.

## Velocity-weighted DOS

For thermal transport,
{py:func}`~tres_serols.phonon_velocity_dos` integrates the group velocities
against the delta function: per channel, the symmetric tensor
$M_{ab}(\omega) = \sum_\lambda \int v_a v_b\,
\delta(\omega - \omega_\lambda)\,d^3u$, whose trace over three, with the
modes' heat capacity and lifetime, gives the conductivity of an isotropic
crystal in the relaxation-time approximation:

```python
from tres_serols import phonon_velocity_dos

lattice = ...   # direct lattice vectors as rows
v = phonon_velocity_dos(grid, omega, lattice=lattice,
                        gamma_acoustic_radius=2)
v.tensor        # (n_channels, 3, 3, n_omega): grad_k omega (k = 2 pi q)
v.trace.total   # three times the transport distribution
v.dos.total     # g(omega), as phonon_dos's
```

The velocity at each quadrature point of $\delta(\omega - \omega_\lambda)$
(those of `phonon_dos`'s $g$) comes from the channel's own model: a band's
patch, or the eigenvalue's gradient of a touching pair's or the acoustic
block's $H$ (Hellmann-Feynman), or of the $\Gamma$ model, so that touching
bands keep their joint treatment. Internally the tensor is integrated in
$W = \omega^2$ and converted, $M(\omega) = M^W(\omega^2)/2|\omega|$; it
vanishes at $\omega = 0$. Without `lattice` it is in reduced coordinates.
Layers and wires work the same way (see {doc}`low_dimensional`).

The tensor is more sensitive than $g$ to which cubes go through the pair
treatment, since it weights the steep parts of the bands, and the anisotropy
of a cubic crystal shows that treatment's error directly. Two of the
{py:class}`~tres_serols.BlockOptions` decide it (passed as `blocks=`):

- `alpha` sets which cubes are paired. A node is flagged when
  $g/\lvert\nabla g\rvert$, the estimated distance to a contact of the two
  bands ($g$ their gap), is below `alpha` grid cells. A cube is paired
  when one of its corners is flagged as part of an extended contact (the
  article describes the detection). The default, 1, pairs every cube that a
  conical contact passes through, and some neighboring cubes that hold
  none, which per-band patches would integrate just as well.
- `pair_max_depth` sets how finely the pair quadrature resolves leaves in
  which neither sheet is monotone along any axis. There some lines touch
  the isosurface tangentially and the transverse quadrature loses weight,
  of the order of a per cent of the pair cubes' $\int g\,d\omega$ at the
  default depth, 1. Depth 3 reduces that loss severalfold and the
  tensor's anisotropy error about tenfold, at about 20 times the cost of
  the pair cubes; depth 2 lies in between. On grids of $12^3$ or so the
  interpolation error usually dominates the quadrature's, so the default
  is the cheapest depth.

To check a material, compare the results against
`blocks=BlockOptions(pair_max_depth=3)`, and against `allowed_pairs=()`,
which integrates every band on its own. A large difference from the first
points to the quadrature in the pair cubes, one from the second to the
pairs themselves; refining the grid reduces both.

## Three-phonon processes

For an incoming phonon at the node $\mathbf q$ and a sign $s = \pm 1$,
energy conservation in the processes with a second phonon of band $j$ at
$\mathbf q'$ and a third of band $k$ at $\mathbf q + s\mathbf q'$ reads
$\omega = E_{jk}(\mathbf q')$, with the composite band

$$
E_{jk}(\mathbf q') = \omega_k(\mathbf q + s\mathbf q') - s\,\omega_j(\mathbf q')
$$

($s = +1$: absorption, $\omega + \omega_j = \omega_k$; $s = -1$: emission,
$\omega = \omega_j + \omega_k$). Since $\mathbf q$ is a node, so is
$\mathbf q + s\mathbf q'$ for every node $\mathbf q'$: the composite bands
are known at the nodes with their gradients.
{py:func}`~tres_serols.three_phonon_weights` returns, sparsely, the
quadrature weights of $\delta(\omega - E_{jk})$ at the nodes, with no
smearing: for any $f_{jk}$ interpolated trilinearly between the nodes,
$\int f_{jk}(\mathbf q')\,\delta(\omega - E_{jk}(\mathbf q'))\,d^3q' =
\sum_m w_{jkm}(\omega)\,f_{jk}(\mathbf q'_m)$. Multiplied by the squared
matrix elements and the occupation factors at the nodes, they give the
scattering rates. ShengBTE 2.1.0 with the TresSerols integration
(<https://doi.org/10.5281/zenodo.24687176>) computes its three-phonon
processes this way.

```python
from tres_serols import three_phonon_weights

r = three_phonon_weights(grid, q, -1, omega)  # emission, at the omega given
s = slice(r.start[w], r.start[w + 1])        # the entries of omega[w]:
r.second[s], r.third[s], r.node[s], r.value[s]
```

For many incoming nodes, {py:class}`~tres_serols.ThreePhononIntegrator`
prepares the grid once (the frequencies, their patches and the acoustic
block's model) and answers each query with
{py:meth}`~tres_serols.ThreePhononIntegrator.weights`. Of the velocity
matrices it needs only the acoustic block at the $5^3$ nodes within two
steps of $\Gamma$ ({py:func}`~tres_serols.acoustic_velocity_box`), in the
basis of the grid's eigenvectors, and it keeps no reference to the
caller's arrays:

```python
from tres_serols import ThreePhononIntegrator

integrator = ThreePhononIntegrator(grid, acoustic_velocities)
for q in irreducible_nodes:
    for sign in (+1, -1):
        r = integrator.weights(q, sign, omega_at[q])
```

The composite bands are integrated band by band, except where an acoustic
branch goes to zero, at $\mathbf q' = 0$ ($j$ acoustic) or at
$\mathbf q + s\mathbf q' = 0$ ($k$ acoustic). There the composite band has
a cone, $\omega \approx c(\hat{\mathbf k})|\mathbf k|$, at a node, which no
tricubic patch represents. In the 8 cubes around each cone, every cube is
split into three pyramids with their apex at the cone (cubes with two cones
first into octants), in whose coordinates $(\rho, s, t)$, $d^3x = \rho^2\,
d\rho\,ds\,dt$, the cone is smooth. Their cells (log-spaced radial panels,
`cone_panels`) are interpolated tricubically from the acoustic branches of
the model of the acoustic block around $\Gamma$ (fitted to the nodes within
two steps of $\Gamma$, as for {ref}`the acoustic bands at Γ
<phonons-acoustic-gamma>`) and the other branch's patch, and integrated by
the same certified quadrature; the Jacobian and the trilinear functions of
the original cube turn the result into node weights.

The model requires the acoustic block to be isolated from the other bands
within two steps of $\Gamma$. Where a soft optical mode crosses it closer to
$\Gamma$ than any affordable grid resolves, `acoustic_block=False` leaves the
model out: every cube, including those at the cones, goes through the
per-band patches. These smooth the cones over, which changes only the
weights of the 8 cubes around each, so the difference shrinks as the grid is
refined: for silicon, the sum of the weights of a mode changes by up to 0.4 %
on a 16 × 16 × 16 grid and 0.2 % on 24 × 24 × 24. Convergence with the grid
must be checked.

The grid needs the eigenvectors and the velocity matrices, and must pass
through $\Gamma$; imaginary frequencies are rejected.

## Touching band pairs

Two bands that are degenerate along lines or surfaces (e.g. the TA pair of
a cubic crystal) each have a conical kink there, which a per-band patch
cannot represent. The driver detects such contacts from the grid data and,
cube by cube, integrates the pair jointly through its effective 2×2 block
$H_\text{eff} = \tfrac{S}{2}\,\one + \tfrac12\,\mathbf v\cdot\boldsymbol\sigma$:
$S$ and the three components of $\mathbf v$ are interpolated instead of the
two bands, and $N$, $g$ and $G$ of the pair follow from
$\det(W - H_\text{eff})$. Everything else goes through the per-band path.
The article gives the derivation and the detection rules.

The pair treatment also helps in cubes where the two bands come close
without touching: the sorted bands, $\tfrac12(S \mp \lvert\mathbf
v\rvert)$, have a branch point where $\lvert\mathbf v\rvert^2$ vanishes,
possibly at complex wavevectors, and within about a cube of it per-band
patches lose accuracy while $S$ and $\mathbf v$ stay smooth. A cube can
need two pairs that share a band, bands $b, b+1$ and $b+1, b+2$. By
default (`BlockOptions(resolve_conflicts=True)`, three dimensions only) it
keeps the pair with the smaller gap at its corners and integrates the
third band on its own, at no extra cost. With `resolve_conflicts=False` it
integrates all three on their own, which is usually less accurate where
three bands crowd together (in boron arsenide's acoustic range, for
instance).

(phonons-acoustic-gamma)=

## The acoustic bands at $\Gamma$

At $\Gamma$ the three acoustic bands vanish together, each going as
$c(\hat{\mathbf k})^2|\mathbf k|^2$ (or $|\mathbf k|^4$ for a flexural
branch), which no per-band or pair patch can represent. With
`gamma_acoustic_radius=r` (the grid must go through $\Gamma$), the three
bands are integrated jointly through their smooth 3×3 block:

- over the 64 cubes within two steps of $\Gamma$, through a polynomial
  model of the block fitted to the nodes there and integrated radially from
  $\Gamma$;
- for $r \ge 2$, in the layers of cubes beyond, through tricubic patches of
  the block.

Linear and quadratic branches are both handled without being declared. The
acoustic bands are set to exactly 0 at $\Gamma$; the run notes the
frequencies the input had there (in `notes` and the summary), with a
warning if they exceed rounding ($|W|$ above $10^{-9}$ of the largest, a
sign of an acoustic sum rule not enforced) and an error if they exceed
$10^{-6}$ of it (then $\Gamma$ is likely not the node the offset says).
The calculation also stops with
{py:class}`~tres_serols.GammaIsolationError` if an acoustic band meets
another one within the nodes read: the grid must then be refined. The
article derives this treatment.

The window is for the cubes around $\Gamma$. A radius that makes it reach
the zone boundary (on a coarse grid, $r \ge 2$ with 6 nodes per axis) is
noted in `notes` and the summary: at zone-boundary nodes where two of the
three bands touch with zero slope, the 3×3 block can be inaccurate at
energies within about $10^{-8}$ (relative) of theirs, which the per-band
and pair treatments resolve. Keep $r$ below half the grid.

(phonons-nonanalytic-gamma)=

## Polar crystals: bands non-analytic at $\Gamma$

In a polar crystal the long-range dipole interaction makes the optical
bands non-analytic at $\Gamma$: their limit there depends on the direction
of approach (the LO–TO splitting), and in two dimensions so does their
slope. Measured in grid steps, the neighborhood of $\Gamma$ looks the same
on every grid, so patches never resolve it, and the error they leave
there does not shrink with refinement as it does elsewhere. With
`nonanalytic_at_gamma=True` (the grid must go through $\Gamma$, with at
least 7 nodes along each axis), every band but the acoustic ones (zero at
$\Gamma$, they stay with the acoustic treatment or the patches) is
integrated differently within two steps of $\Gamma$:

- near $\Gamma$ the band is fitted, from its values and gradients at the
  nodes within three steps, in polar coordinates; the fit is split into a
  polynomial and a direction-dependent part $M$;
- the band is taken as $M$ plus the usual patches of what remains, which
  is smooth there; at $\Gamma$ itself the fit's value replaces the node's,
  which is not a limit of the band;
- the result is integrated along rays from $\Gamma$, exactly on each cell
  a ray crosses, and across the rays by adaptive quadrature.

A band that is smooth at $\Gamma$ leaves $M$ at the level of the fit's
error, and comes out as accurate as without the option. More than two
bands degenerate at $\Gamma$ (a cubic crystal's optical triplet without a
non-analytic correction) are not: their sorted bands have kinks there that
neither their own fits nor a pair's block follow, so such a group, found
from the $\Gamma$ node's values (the same for the group, and within the
range of each band's limits, which a band split off by a correction
leaves), stays with the patches, with a warning. So does a band whose
model leaves the range of its data near $\Gamma$ (bands crossing or
crowding within three steps, on too coarse a grid).

Two adjacent bands whose limits cross as the direction turns (sorted
bands then have kinks) are taken jointly, through the fit of their 2×2
block, wherever that block follows them better than their own fits do.
In three dimensions the band along each line through $\Gamma$ is even in
the signed distance, and $M$ keeps only even radial orders; in two
dimensions the dipole term is linear in $|\mathbf q|$ and $M$ keeps the
odd ones too.

The option applies to every path (DOS, Green's function, projected
quantities, the velocity-weighted DOS) in one, two and three dimensions,
and to the three-phonon weights, where a composite band $\omega_k(\mathbf
q'') \pm \omega_j(\mathbf q')$ takes the direction-dependent part of
whichever band has $\Gamma$ as its argument near that node. It costs a
few times the time of the cells it replaces: a fraction of a second per
band and call.

What it improves is the region around $\Gamma$, a few cells out of the
whole zone; quantities concentrated near the optical bands' values at
$\Gamma$ (a projected DOS, $\operatorname{Re} G$ there, processes with an
optical phonon near $\Gamma$) gain the most, a three-dimensional crystal's
total DOS the least. Not reached: a band whose limit meets two others as
the direction turns (it still has kinks), and the shells beyond two
steps, which stay with the patches.

## From phonopy

{py:func}`~tres_serols.phonopy_grid` builds the whole input from a phonopy
calculation ($W$, its gradients, and the eigenvectors and velocity
matrices in the periodic gauge):

```python
import phonopy
from tres_serols import phonon_dos, phonopy_grid

ph = phonopy.load("phonopy_params.yaml")
grid = phonopy_grid(ph, 12)  # a Gamma-centered 12 x 12 x 12 grid
dos = phonon_dos(grid, omega, gamma_acoustic_radius=2)
```

For a polar crystal with phonopy's non-analytic correction set, add
`nonanalytic_at_gamma=True` (see {ref}`polar crystals
<phonons-nonanalytic-gamma>`). Each node is evaluated at its image nearest
$\Gamma$, as in phonopy's own meshes: the correction is not periodic in
$\mathbf q$ (that of Wang et al., J. Phys.: Condens. Matter 22, 202201
(2010), is far from it), so the image matters.

The {doc}`../auto_examples/index` work through silicon's DOS, Green's
function, projected DOS, transport distribution, a mass defect and
three-phonon phase space this way. `validation/phonopy_silicon_demo.py`
compares the results with phonopy's tetrahedron method.
