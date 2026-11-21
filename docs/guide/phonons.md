# Phonons

Phonon bands get two joint treatments on top of the per-band engine:
touching bands go through their effective 2×2 blocks, and the three
acoustic bands at $\Gamma$ through their 3×3 block.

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
weights) inherit that dependence; the traces, and so the DOS, do not. On
the simple-cubic test crystal of the library's tests, with every band on
its own, a random choice of basis at the degenerate nodes moves the
one-cell Green's matrix by up to 4.5 % of its largest entry.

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
each band as the eigensolver's basis gives them, as before version
1.0.0b13:

```python
m = phonon_greens_matrix(grid, W_query, (2, 2, 2), average_degenerate=False)
```

What the averaging cannot reach is a degenerate group that straddles two
jointly treated pairs. In silicon, bands 3 and 4 (LO and TO) are
degenerate at some nodes while the plan treats the pairs (2, 3) and
(4, 5) jointly: a change of basis within {3, 4} mixes a band of one pair
with a band of the other, and both pairs' frames change with it. On
silicon's 6³ grid (pairs on, no model at $\Gamma$) a random basis at the
degenerate nodes moves the one-cell Green's matrix by 1 % to 1.5 % ($\Gamma^\delta$)
and 2 % to 3.5 % ($\Gamma^{PV}$) of its largest entry without the option,
and by $10^{-5}$ to a few times $10^{-4}$ with it, depending on the
basis, all of it from those 12 nodes; with the pairs off
(`allowed_pairs=()`) the option leaves only rounding. The acoustic model at $\Gamma$ keeps a smaller dependence of its
principal-value part on a large change of basis of the acoustic bands, of
the order of $10^{-10}$ of the largest entry on the simple-cubic test
crystal.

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
  conical contact passes through. It also pairs some neighbouring cubes
  that hold no contact; per-band patches would integrate those just as
  well. Where contacts are dense (CsCl's bands 3 and 4 at $N = 16$), only
  about a quarter of the paired cubes contain one.
- `pair_max_depth` sets how finely the pair quadrature resolves leaves in
  which neither sheet is monotone along any axis. There some lines touch
  the isosurface tangentially and the transverse quadrature loses weight:
  at depth 1, $\int g\,d\omega$ over CsCl's pair cubes comes out 1–2 %
  short. Depth 3 brings that to about 0.4 % and cuts CsCl's anisotropy
  about tenfold, but costs about 20× in the pair cubes. It changes
  silicon's $g$ and $\operatorname{Re} G$ by under 0.1 points. Depth 2
  is the middle ground: at $N = 12$, against depth 3, it cuts the
  quadrature error of $g$ and $\operatorname{Re} G$ about threefold in
  silicon, BAs and TiNiSn (silicon's $g$ 0.30 → 0.06 %, relative L2 over
  energies), for 31 % (DOS path) to 48 % (Green's path) more time in
  silicon. It is not better everywhere: BAs's $\operatorname{Re} G$ gets
  worse (0.12 → 0.19 %), where cubes related by symmetry near the top of
  a band pair err with the same sign at depth 2 and no longer cancel. At
  such grids the interpolation error usually dominates anyway (silicon
  0.5 % against the tetrahedron method on $64^3$, BAs and TiNiSn several
  per cent), which is why the default stays at 1.

Typical errors in CsCl (σ = 0.05 smearing, against a brute-force sum), with
the default plan at depth 1 → 3: in the trace, 1.4 → 0.6 % at $N = 16$ and
0.9 → 0.5 % at $N = 24$; in the anisotropy, $1.4 \to 0.5 \cdot 10^{-3}$
and $0.8 \to 0.2 \cdot 10^{-3}$. To check a material, compare against
`blocks=BlockOptions(pair_max_depth=3)`, and against `allowed_pairs=()`, which integrates every
band on its own. The defaults are the best compromise for $g$ and
$\operatorname{Re} G$ in silicon. Pairing only the cubes that actually
contain a contact makes CsCl's tensor 2–3× more accurate, but silicon's $g$
and $\operatorname{Re} G$ less accurate (0.6 → 0.8 % and 0.7 → 1.5 % at
$N = 12$). For that reason no criterion is used beyond `alpha`.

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
scattering rates.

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
the original cube turn the result into node weights. The grid needs the
eigenvectors and the velocity matrices, and must pass through $\Gamma$;
imaginary frequencies are rejected.

## Touching band pairs

Two bands that are degenerate along lines or surfaces (e.g. the TA pair of
a cubic crystal) each have a conical kink there, which a per-band patch
cannot represent. The driver detects such contacts from the grid data and,
cube by cube, integrates the pair jointly through its effective 2×2 block
$H_\text{eff} = \tfrac{S}{2}\,\one + \tfrac12\,\mathbf v\cdot\boldsymbol\sigma$:
$S$ and the three components of $\mathbf v$ are interpolated instead of the
two bands, and $N$, $g$ and $G$ of the pair follow from
$\det(W - H_\text{eff})$. Everything else goes through the per-band path.
See the article (touching pairs) for the derivation and the detection rules.

The pair treatment also helps in cubes where the two bands come close
without touching: the sorted bands, $\tfrac12(S \mp \lvert\mathbf
v\rvert)$, have a branch point where $\lvert\mathbf v\rvert^2$ vanishes,
possibly at complex wavevectors, and within about a cube of it per-band
patches lose accuracy while $S$ and $\mathbf v$ stay smooth. A cube can
need two pairs that share a band, bands $b, b+1$ and $b+1, b+2$. By
default (`BlockOptions(resolve_conflicts=True)`, three dimensions only) it
keeps the pair with the smaller gap at its corners and integrates the
third band on its own. With `resolve_conflicts=False` it integrates all
three on their own. On $12^3$ grids, against $24^3$, the default halves the
error of boron arsenide's $g$ and $\operatorname{Re} G$ over the acoustic
bands' range (0.87 → 0.61 % and 1.41 → 0.66 %), improves TiNiSn by 1–3 %
and leaves silicon unchanged, at no cost in runtime.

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
acoustic bands are set to exactly 0 at $\Gamma$, and the calculation stops
with {py:class}`~tres_serols.GammaIsolationError` if an acoustic band meets
another one within the nodes read: the grid must then be refined. See
the article (the acoustic bands at Gamma).

## From phonopy

{py:func}`~tres_serols.phonopy_grid` builds the whole input from a phonopy
calculation ($W$, its gradients, and the eigenvectors and velocity
matrices in the periodic gauge):

```python
import phonopy
from tres_serols import phonon_dos, phonopy_grid

ph = phonopy.load("phonopy_params.yaml")
grid = phonopy_grid(ph, 12)  # a Gamma-centred 12 x 12 x 12 grid
dos = phonon_dos(grid, omega, gamma_acoustic_radius=2)
```

The {doc}`../auto_examples/index` work through silicon's DOS, Green's
function, projected DOS, transport distribution, a mass defect and
three-phonon phase space this way. `validation/phonopy_silicon_demo.py`
compares the results with phonopy's tetrahedron method.
