<p align="center">
  <img src="docs/_static/logo.svg" alt="TresSerols logo" width="360">
</p>

# TresSerols

Brillouin-zone integration of densities of states and Green's functions
of band structures (phonons, electrons or any other quasiparticle) from
tricubic interpolation on a periodic grid, with no smearing.

Given each band's values $`E_n`$ and gradients at the nodes of a periodic
grid covering the Brillouin zone, TresSerols computes, per band and summed
over all bands:

- $`N(E)`$, the cumulative density of states;
- $`g(E) = dN/dE`$, the density of states;
- $`\mathrm{Im}\,G(E) = -\pi g(E)`$;
- $`\mathrm{Re}\,G(E)`$, computed directly, not through the Hilbert
  transform of $`g`$ (see "How it works"),

along two paths, each costing only what it returns: the **DOS path**
($`N`$ and $`g`$) and the **Green's-function path**
($`\mathrm{Re}\,G`$ and $`\mathrm{Im}\,G`$). The DOS path skips
$`\mathrm{Re}\,G`$ entirely and does no work at the energies a
region's bands do not reach.

Two levels are offered:

- **Any band structure** (`BandGrid`; `band_dos`, `band_greens`): each band
  on its own, as given at each node (sorted by value), with an optional
  degeneracy factor (e.g. 2 for spin).
- **Phonons** (`PhononGrid`; `phonon_dos` in the frequency $`\omega`$,
  `phonon_greens` in $`W = \omega^2`$): adds the joint treatment of
  touching bands through their effective 2×2 blocks and of the three
  acoustic bands at $`\Gamma`$ through a model of their 3×3 block.

Beyond the DOS and the Green's function, the phonon level gives projected
densities of states and the matrix Green's function of a supercell, the
quadrature weights of $`\delta(E - E_n)`$ at the nodes, and the
delta-function weights of three-phonon processes (see "Beyond the density
of states"). Grids may be three-, two- or one-dimensional: layers, wires
and nanotubes are supported, flexural branches included (see "Layers,
wires and sections").

The work is done by **libtres_serols**, a C++17 library with a C
interface, usable directly from C and C++, and a Fortran 2018 interface on
top of the C one (`-DTRES_SEROLS_BUILD_FORTRAN=ON`, see
[docs/guide/fortran.md](docs/guide/fortran.md)); the Python package is a
thin layer over it. The mathematics is explained from the ground up in a
book, *The Mathematics of TresSerols*, in [math/](math/README.md).

## Why W = ω², not ω

Acoustic phonon branches go as $`\omega \sim c\,|\mathbf k|`$ near
$`\Gamma`$, which is not differentiable there ($`|\mathbf k|`$ itself has a
kink at the origin). $`W = \omega^2 \sim c^2 |\mathbf k|^2`$ has a
continuous gradient there (a quadratic minimum), which is what the tricubic
Hermite interpolation needs. With a direction-dependent sound velocity
$`c(\hat{\mathbf k})`$, the individual acoustic bands are still not twice
differentiable at $`\Gamma`$; their 3×3 block is, and the treatment at
$`\Gamma`$ interpolates it (see "Phonons" below). If you have $`\omega`$
and $`\nabla\omega`$, convert first: $`W = \omega^2`$ and
$`\nabla W = 2\omega\,\nabla\omega`$. The conversion is exact, and
$`\nabla W \to 0`$ as $`\omega \to 0`$, so it does not reintroduce the
non-smoothness.

$`W`$ may be negative (soft or unstable modes): nothing in the integration
assumes $`W \ge 0`$; that is a physical question for the caller, not
something the package enforces.

## Installation

With [uv](https://docs.astral.sh/uv/), from the repository root:

```
uv sync
```

This builds the C++ library and the Python module, and installs the
pinned development tools (pytest, phonopy, matplotlib, pre-commit;
`uv.lock`). Building needs a C++17 compiler, CMake ≥ 3.24 and network
access on the first build: the C/C++ dependencies are fetched at pinned
versions (checked by SHA-256) into the build directory, and nothing is
installed system-wide:

- [Eigen](https://eigen.tuxfamily.org) 5.0.1 (linear algebra);
- [OpenBLAS](https://www.openblas.net) 0.3.34 behind Eigen, built from
  source without a Fortran compiler, single-threaded for reproducible
  results (the library parallelizes over cubes with OpenMP) and with
  locking, since the library's threads call it concurrently
  ([docs/guide/parallelization.md](docs/guide/parallelization.md);
  `-DTRES_SEROLS_WITH_OPENBLAS=OFF` leaves Eigen on its own kernels);
- [fmt](https://fmt.dev) 12.2.0 (string formatting);
- [GoogleTest](https://github.com/google/googletest) 1.18.0 (C++ tests
  only).

OpenMP is used if the compiler supports it.

`-DTRES_SEROLS_NATIVE=ON` compiles for the build machine's CPU
(`-march=native`, fixed at compile time: the binary then runs only on CPUs
with the same instruction set). It is off by default: on Si it gives no
speed-up, and it changes the rounding (Eigen's vectorized paths), which
moves $`g`$ and $`\mathrm{Re}\,G`$ by up to about $`10^{-3}`$ of
their maxima at single energies where the quadrature is ill-conditioned,
so results would depend on the machine. Floating-point contraction is
always off (`-ffp-contract=off`) for the same reason.

The editable install does not rebuild on import: after changing C++
sources, run `uv sync --reinstall-package tres-serols`.

The C++ library alone (with its tests):

```
cmake -S . -B build/cpp -G Ninja && ninja -C build/cpp && ctest --test-dir build/cpp
```

## Input contract

```python
import numpy as np
from tres_serols import BandGrid, band_dos, band_greens

# values: E_n at each grid node, per band               (n_bands, Na, Nb, Nc)
# gradients: (dE/du, dE/dv, dE/dw) at the same nodes   (n_bands, Na, Nb, Nc, 3)
#   -- REDUCED-coordinate derivatives, not Cartesian. From grad_k E:
#      dE/du_i = grad_k(E) . b_i, with b_i the reciprocal lattice vectors
#      (k = u*b1 + v*b2 + w*b3).
grid = BandGrid(values, gradients)

energies = np.linspace(values.min() - 0.1, values.max() + 0.1, 500)
d = band_dos(grid, energies, degeneracy=2.0)     # e.g. spin-degenerate electrons
d.dos.total, d.dos.per_band     # g(E): (n_E,), (n_bands, n_E)
d.N.total, d.N.per_band         # cumulative count

g = band_greens(grid, energies, degeneracy=2.0)
g.re_g.total, g.re_g.per_band
g.im_g.total, g.im_g.per_band   # -pi g(E)
```

Ask for the DOS path when you do not need $`\mathrm{Re}\,G`$: it is
several times cheaper (see
[docs/benchmark_silicon.md](docs/benchmark_silicon.md)).

The arrays are read in place by the C++ core, whatever their memory layout
(C or Fortran order, strided views). For phonons, pass $`W = \omega^2`$ as
the values (see above). The dimension of the grid is that of `values` after
the band axis: `(n_bands, Na, Nb)` for a layer, `(n_bands, N)` for a wire.

**Grid convention**: supply data on the *fundamental domain*
$`u = 0, 1/N_a, \ldots, (N_a - 1)/N_a`$ (and likewise $`v`$, $`w`$ with
$`N_b`$, $`N_c`$); do **not** include the redundant periodic-image plane at
$`u = 1`$ (etc.): periodicity is handled internally. The number of points
per axis is up to you and may differ between axes (a layered crystal
typically needs few along $`c^*`$).

**Units and normalization**: by default each band's $`N(E)`$ rises from 0
to 1 over its full range (each band holds exactly one state; the zone has
volume 1 in reduced coordinates). `degeneracy` and `volume_prefactor`
multiply every result, e.g. `volume_prefactor=V_BZ/(2*pi)**3` for states
per unit volume.

## How it works

A summary; the full mathematics is in the book in `math/` (*The
Mathematics of TresSerols*, LuaLaTeX; see `math/README.md` to build it).

1. **Interpolation** (`cpp/src/band_patches.cpp`, `hermite.cpp`): a
   tricubic Hermite patch per band per grid cube, built on the fly inside
   the scan (patches are never stored for the whole grid). Only $`W`$ and
   $`\nabla W`$ are assumed available: the patch's mixed partials
   ($`W_{uv}, W_{vw}, W_{wu}, W_{uvw}`$) are estimated by periodic central
   finite differences, which preserve the patch's $`O(h^4)`$ accuracy.
   This matches what a DFPT or finite-displacement phonon calculation
   provides.
2. **Safe-axis certification** (`cpp/src/bernstein_bridge.cpp`): rather
   than reducing the 3D integral along a fixed axis (which fails near folds
   and critical points of $`W`$), each cube certifies, rigorously via the
   range enclosure of the Bernstein basis and not by sampling, a direction
   along which $`W`$ is monotonic, using de Casteljau sub-box restriction
   and differentiation in the Bernstein basis (`cpp/src/bernstein.hpp`, the
   same operations as in Saye's [algoim](https://github.com/algoim/algoim)).
   Cubes where no direction qualifies (only near a critical point of a
   band) are bisected into octants and re-tested, down to `max_depth`
   levels. This is Saye's height-function (dimension-reduction) quadrature
   (see References), specialized to the tricubic case.
3. **Quadrature** (`cpp/src/quadrature.cpp`): on each certified leaf, a 2D
   Gauss–Legendre quadrature over the two free coordinates, with an exact
   (Cardano) cubic root-find along the safe axis at each node, gives
   $`N(W)`$, $`\mathrm{Re}\,G(W)`$ (in closed form, by partial
   fractions) and $`g(W)`$ *directly* (via $`1/|\partial W/\partial x|`$ at
   the same root, the surface-integral form of
   $`\int\delta(W - W(\mathbf k))\,d^3k`$, rather than by differentiating
   $`N(W)`$), all three from the *same* roots in one pass. The two free
   coordinates are not a fixed grid: the inner one is split where the
   leaf's boundary-value polynomials ($`\widetilde W`$ at the safe axis' two
   ends) cross the query $`W`$, found exactly by the same root-finder; the
   outer one where those crossings meet the leaf's inner edges and where the
   crossing curves turn back (the *turning points*, where $`\widetilde W`$
   is stationary along the inner axis: Saye's branch points one level down,
   traced once per leaf independently of $`W`$). The rule is graded towards
   each such point, $`x = s + (b - s)\tau^k`$: $`k = 2`$ on the outer
   segments (square roots in $`N`$ and $`g`$), $`k = 4`$ on the first
   quarter of the inner ones (the logarithm in $`\mathrm{Re}\,G`$), the
   plain rule elsewhere. A crossing just outside a segment grades it too,
   towards the crossing; a conjugate pair $`c \pm i d`$ just off the real
   axis grades the first quarter of the segment by $`x = c + d\sinh u`$,
   which makes its logarithm analytic in $`u`$. A turning curve that comes
   close to an energy without reaching it is treated alike (the complex
   crossings of its extremum, or of its tangent past a leaf's end). This
   covers the energies just outside a leaf's range, where the band comes
   close to them. So no $`W`$-dependent feature moves underneath a fixed
   grid (see "Known limitations" for what is still approximate).
4. **Scan and assembly** (`cpp/src/bands.cpp`, `band_dos` / `band_greens`):
   steps 1–3 for every (band, cube) pair, parallelized over OpenMP threads,
   then the volume, prefactor and degeneracy scaling, with no numerical
   differentiation anywhere in the pipeline.

$`N(W)`$, $`\mathrm{Re}\,G(W)`$ and $`g(W)`$ share the *same* leaf
decomposition per (band, cube), built once and used for all three.

## Known limitations

$`g(W)`$ is computed directly per leaf (see "How it works"), not by
differentiating $`N(W)`$, so a band edge's $`|W - W_0|^{3/2}`$-type
non-analyticity in $`N(W)`$ produces no overshoot in $`g(W)`$. Two
limitations remain, shared by $`N(W)`$ and $`\mathrm{Re}\,G(W)`$:

- **The transverse quadrature within each leaf.** *Both* free (transverse)
  coordinates are split at every point where the integrand stops being
  smooth (step 3 above): the crossings of the boundary-value polynomials,
  their meetings with the inner edges, and their turning points. This
  removes the ripple a fixed grid produces in *either* direction. What
  remains is smooth but can be sharply curved, and the fixed rule on each
  piece resolves it the worse the larger the leaf. Against an independent
  error-controlled reference (`tres_serols_oracle`, see Testing) on cubes
  of Si, TiNiSn, CsCl and a tetragonal crystal and on random tricubics,
  a cube's $`g`$ and $`\mathrm{Re}\,G`$ are within a few $`10^{-6}`$ of
  their maxima at the 99th percentile (medians $`10^{-7}`$ to
  $`10^{-10}`$), and within about $`10^{-4}`$ at worst: on cubes
  certified whole, and on half-cube leaves next to a mirror face (where
  the band's normal derivative vanishes); cut into eight, such a leaf's
  error falls by two to three orders. The 3D sampling of uncertified leaves (step 2
  above) is coarser still, though smooth in $`W`$; the default `max_depth`
  makes their volume negligible, while an explicitly shallow `max_depth`
  leaves a visible error (on Si at depth 3, up to $`2 \times 10^{-4}`$ of
  $`\mathrm{Re}\,G`$ and $`g`$; see
  [docs/re_g_ripple.md](docs/re_g_ripple.md)).
- **Genuine non-smoothness at a true critical point.** Near a 3D band
  extremum, $`g(W) \propto \sqrt{W - W_0}`$, so $`dg/dW`$ itself diverges
  as $`W \to W_0`$: a feature of the physics, not a numerical artifact. No
  finite quadrature makes a sampled $`g(W)`$ look smooth arbitrarily close
  to $`W_0`$, and no `max_depth` or grid choice removes this; refining only
  shrinks the neighbourhood of $`W_0`$ where it is visible.

Because $`g(W)`$ carries no implicit smoothing, a *coarse* `W_query` shows
its own resolution error in downstream numerical work that consumes
$`g(W)`$: `tres_serols.validation.hilbert_transform_re`, for instance,
needs a reasonably fine `W_query` to resolve a sharply featured $`g(W)`$,
as any numerical integration would.

`PhononDos.sum_rule_error()` ($`N`$ at the top frequency against the
number of bands) and the Hilbert-transform cross-check
(`tres_serols.validation.hilbert_transform_re`) are the right tools for
judging whether the grid and `max_depth` are fine enough, rather than the
apparent smoothness of $`g(W)`$ at an edge.

## Phonons

### Touching band pairs (effective 2×2 block)

Two bands that are degenerate along lines or surfaces (e.g. the TA pair of
a cubic crystal) each have a conical kink there, which a per-band tricubic
patch cannot represent. `tres_serols.degeneracy` detects such contacts from
the grid data and, cube by cube, integrates the pairs involved jointly
through their effective 2×2 block
$`H_\mathrm{eff} = \tfrac{S}{2}\mathbb 1 + \tfrac12\mathbf v\cdot\boldsymbol\sigma`$
(`tres_serols.pairs`): $`S`$ and the three components of $`\mathbf v`$ are
interpolated instead of the two bands, and $`N`$, $`g`$ and $`G`$ of the
pair follow from $`P = \det(W - H_\mathrm{eff})`$. Everything else goes
through the per-band path.

Only grid data is used: $`W`$ and $`\nabla W`$ as usual, plus the
eigenvectors at the same nodes (in a gauge periodic in reduced coordinates;
see `tres_serols.pairs.remove_position_phases` for codes such as phonopy that attach
atomic-position phases):

```python
from tres_serols import PhononGrid, phonon_dos, phonon_greens

grid = PhononGrid(W, grad_W, eigenvectors=U)   # U: (Na, Nb, Nc, n, n)
d = phonon_dos(grid, omega)      # N(omega), g(omega); omega < 0: imaginary modes
print(d.summary())               # which pairs touch, which cubes got which treatment
d.dos.total, d.dos.per_channel, d.N.total

g = phonon_greens(grid, W_query)  # Re G(W), Im G(W), W = omega^2
g.re_g.total, g.im_g.per_channel
```

The DOS path takes frequencies $`\omega`$ and returns
$`g(\omega) = 2|\omega|\,g_W(\omega^2)`$; the Green's-function path takes
$`W`$, the natural variable of $`G`$. Internally both integrate in $`W`$.

Pass `velocity_matrices=` to `PhononGrid` ($`U^\dagger (\partial D/\partial u_a) U`$
at the same nodes, e.g. from phonopy's `DerivativeOfDynamicalMatrix`) to
take the gradients of the blocks from them instead of finite differences
over the grid. Only each block's own elements are read (the 2×2 block of a
pair, the 3×3 block of the acoustic bands), never those between a block and
the other bands.

Only the treated pairs' totals are available (per-channel rows are
partial). See [docs/change_of_basis.md](docs/change_of_basis.md) for the
derivation, exactly what is interpolated, the detection rules, and results
on Si.

### The acoustic bands at Γ (3×3 block)

At $`\Gamma`$ the three acoustic bands all vanish and each goes as
$`c(\hat{\mathbf k})^2 |\mathbf k|^2`$ (or as $`|\mathbf k|^4`$ for a
quadratic, flexural-like branch), which no per-band or pair patch can
represent; in Si, without this treatment, it dominates the error below about
1.5 THz. Passing `gamma_acoustic_radius=r` (the grid must go through
$`\Gamma`$; `PhononGrid(..., offset=...)` gives the reduced position of
node (0, 0, 0)) integrates the three acoustic bands jointly through their
smooth 3×3 block: over the 64 cubes within 2 steps of $`\Gamma`$, through a
polynomial model of the block fitted to the nodes there (the $`C^1`$
stencil of the cubes that touch $`\Gamma`$) and integrated in radial
coordinates from $`\Gamma`$; for $`r \ge 2`$, in the layers of cubes
beyond, through tricubic patches of the block. Linear and quadratic
branches are both handled without being declared. The acoustic bands are
set to exactly 0 at $`\Gamma`$, and the calculation is rejected
(`GammaIsolationError`) if an acoustic band meets another band within the
nodes read: the grid must then be refined. See
[docs/acoustic_gamma_block.md](docs/acoustic_gamma_block.md) for the
derivation (from the eigenbasis to 2×2 and 3×3 blocks), the ground rules
and results. Polar crystals, whose dynamical matrix is not analytic at
$`\Gamma`$, are outside its scope.

### The C and C++ interfaces

The phonon driver is in the C++ library (`tres_serols/phonons.hpp`:
`PhononGrid`, `PhononOptions`, `phonon_dos`, `phonon_greens`, and the
functions of the next sections) and in its C interface (`tsrls_phonon_dos`,
`tsrls_phonon_greens`, `tsrls_phonon_pdos`, `tsrls_phonon_greens_matrix`,
`tsrls_phonon_delta_weights`; results through an opaque
`tsrls_phonon_result` handle, read with `tsrls_phonon_result_dos`, `tsrls_phonon_result_greens` and the like). The
per-band engine is `band_dos` / `band_greens` in C++ and `tsrls_band_dos` /
`tsrls_band_greens` in C; the one- and two-dimensional versions carry the
suffixes `_1d` and `_2d` in C.

## Beyond the density of states

- **Projected quantities**: `phonon_pdos(grid, omega)` gives the density of
  states projected on each mode (one Cartesian component of one atom), and
  `phonon_greens_matrix(grid, W, supercell)` the matrix Green's function
  between the cells of a supercell, as needed for defects (the $`t`$
  matrix). The eigenvector products are interpolated trilinearly per cube
  and the phase $`e^{2\pi i\,\mathbf q\cdot\mathbf R}`$ is integrated
  exactly; where bands are integrated jointly, their weights are matrices in
  band space.
- **Delta-function weights at the nodes**: `band_delta_weights(grid, E)`
  and `phonon_delta_weights(grid, W)` give sparse weights $`w_{nm}(E)`$
  such that $`\int f_n\,\delta(E - E_n)\,d^3u = \sum_m w_{nm} f_n(\mathbf u_m)`$
  for any $`f`$ known at the nodes: Fermi's golden rule with no smearing.
- **Velocity-weighted DOS**: `band_velocity_dos(grid, E, lattice=A)` gives
  per band the tensor $`\int v_a v_b\,\delta(E - E_n)\,d^3u`$, with the
  velocity taken from the band's own patch at the delta function's
  quadrature points; its trace over three is the transport distribution
  $`\Xi(E)`$ of an isotropic crystal. Where bands cross, the patch smooths
  the kink of the sorted bands, which limits the convergence in that energy
  window. For phonons, `phonon_velocity_dos(grid, omega, lattice=A)` does
  the same in $`\omega`$, with the velocity of each channel's own model
  (touching pairs and the acoustic block at $`\Gamma`$ included), for
  crystals, layers and wires.
- **Three-phonon processes**: `three_phonon_weights(grid, q, sign, omega)`
  gives the delta-function weights of absorption and emission processes at
  the node `q`, with the cones of the acoustic branches integrated in their
  own coordinates; `ThreePhononIntegrator(grid)` prepares the grid once for
  many queries.

## Layers, wires and sections

A `BandGrid` or `PhononGrid` with two- or one-dimensional arrays is
integrated by the corresponding engine (bicubic patches on squares, cubic
segments on a line). For phonons, the acoustic bands near $`\Gamma`$ are
replaced by a polynomial model (`gamma_acoustic_radius`), flexural branches
($`W \propto q^4`$) are declared with `flexural_bands` or chosen with
`n_flexural`, and the horizontal mirror of a layer (`layer_mirror`, passed
as `PhononGrid(..., mirror=...)`) sorts the bands within its even and odd
sectors, which removes the kinks of their exact crossings. Planes and lines
through a crystal's three-dimensional zone are periodic too:
`zone_section`, `line_through_zone`, `reduced_gradients` and
`reduced_velocity_matrices` lay out such sections and convert the
derivatives. The force constants of the examples (graphene, an MoS₂
monolayer and a WS₂ nanotube) are in [lowdim_data/](lowdim_data); see
[docs/guide/low_dimensional.md](docs/guide/low_dimensional.md).

## What this package does *not* do

- It does not compute $`W(\mathbf k)`$ or $`\nabla W(\mathbf k)`$ itself:
  no dynamical matrix, no force constants. Those are your input.
- It does not relabel bands. Bands sorted by value have kinks where
  physical branches cross; touching pairs are integrated through their
  blocks, and the crossings between the mirror sectors of a layer through
  `mirror`, but other crossings of sorted bands (in three dimensions, where
  no symmetry separates them) are integrated band by band, with the reduced
  accuracy of a kink.
- It does not locate or classify van Hove points.
- It does not treat polar crystals at $`\Gamma`$ (the non-analytic
  dipole–dipole term).
- Runtime scales as $`O(n_\mathrm{bands} \times N^3 \times n_W)`$ (the DOS
  path skips the energies a cube does not reach). For silicon on a
  Γ-centred 12³ grid with all phonon treatments, the DOS path takes about
  35 s for 1000 frequencies and the Green's-function path about 80 s for
  999 energies on 20 threads, with about 35 MiB of memory
  ([docs/benchmark_silicon.md](docs/benchmark_silicon.md)).

## Package layout

```
CMakeLists.txt          top-level build: libtres_serols, its tests, the Python
                        module, the Fortran interface
cmake/Dependencies.cmake  pinned third-party C/C++ dependencies (Eigen, OpenBLAS,
                        fmt, GoogleTest)
cpp/
    include/tres_serols/  public C++ headers and the C API (tres_serols.h)
        bands.hpp           BandGrid, band_dos, band_greens: the per-band engine (3D)
        bands_2d.hpp, bands_1d.hpp    the same in two and one dimensions
        phonons.hpp         PhononGrid, phonon_dos, phonon_greens, projected
                            quantities, delta weights: the phonon driver (3D)
        phonons_2d.hpp, phonons_1d.hpp  the phonon driver in two and one dimensions
        three_phonon.hpp    three-phonon delta-function weights
        subperiodic.hpp     layers, wires, sections of a 3D zone
        degeneracy.hpp      contact detection and the per-cube plan
        gauge.hpp           eigenvectors / velocity matrices to the periodic gauge
        grid.hpp, strided_view.hpp, errors.hpp
        tres_serols.h       C interface (explicit strides; C and Fortran order)
    src/                  the library
        bands.cpp           per-band scan over (band, cube), OpenMP
        band_integrals.hpp  the scan shared by both paths (want_re_g switch)
        band_patches.*      tricubic patches built on the fly per (band, cube)
        hermite.*           64x64 tricubic Hermite basis
        bernstein.hpp       Bernstein-basis subdivision and derivative
        bernstein_bridge.*  safe-axis certification + leaf decomposition
        cardano.*           analytic cubic root solver (Cardano, cancellation-free)
        cubic_line.hpp      line integrals of a cubic: N, g, Re G (partial fractions)
        quadrature.*        per-leaf integration: the transverse quadrature
        blocks.*            effective 2x2 / 3x3 blocks: frames, gradients,
                            window patches, stencil guard
        block_patches.*     pair (S, v) and 3x3 patches over the grid
        pair_quadrature.*   band-pair leaf decomposition, degree-6 line integrals
        block3_quadrature.* 3x3-block leaf decomposition, degree-9 line integrals
        gamma.*             the Gamma treatment: rules, region, model fit
        gamma_quadrature.*  the acoustic model around Gamma: radial (pyramid)
                            quadrature
        line_tools.hpp, poly3.hpp, poly_interval.hpp, poly_roots.*
                            shared polynomial helpers (Aberth-Ehrlich roots)
        projected.cpp, corner_weights.hpp, phase_line.hpp, phase_moments.hpp
                            projected quantities and the exact phase integrals
        three_phonon.cpp, three_phonon_2d.cpp   three-phonon weights
        bands_2d.cpp, patch_2d.hpp, bands_1d.cpp, segment_1d.hpp
                            the two- and one-dimensional engines
        phonons_2d.cpp, phonons_2d_plan.hpp, acoustic_2d.*, pairs_2d.*,
        sectors_2d.*, phonons_1d.cpp, flexural.hpp, lowdim_projected.hpp
                            the two- and one-dimensional phonon paths
        subperiodic.cpp     sections of a zone, reduced derivatives, mirrors
        degeneracy.cpp      contact detection, per-cube plan
        gauge.cpp           periodic gauge of eigenvectors / velocity matrices
        phonon_setup.hpp, phonons.cpp   the phonon driver
        grid.cpp            grid validation
        c_api.cpp           the C interface
    python/bindings.cpp   pybind11 module -> tres_serols._core
    tests/                GoogleTest unit tests (ctest), and
                          transverse_oracle.cpp: tres_serols_oracle, an
                          independent reference for the certified leaves
                          (TRES_SEROLS_BUILD_ORACLE)
fortran/                the Fortran interface (TRES_SEROLS_BUILD_FORTRAN)
    src/tres_serols.f90   module tres_serols: natural-order arrays, options,
                          results, stat/errmsg
    src/tres_serols_c.f90 module tres_serols_c: the C interface, bind(C)
    tests/                Fortran tests (ctest)
src/tres_serols/
    grid.py             BandGrid (any band structure), PhononGrid (phonons)
    spectra.py          band_dos, band_greens, band_delta_weights,
                        band_velocity_dos, band_patches: the per-band engine
    phonons.py          phonon_dos, phonon_greens, phonon_pdos,
                        phonon_greens_matrix, phonon_delta_weights,
                        phonon_velocity_dos: the phonon driver
    three_phonon.py     three_phonon_weights, ThreePhononIntegrator
    subperiodic.py      zone_section, line_through_zone, reduced_gradients,
                        layer_mirror, ...: layers, wires and sections
    pairs.py            touching band pairs via their effective 2x2 block
                        (docs/change_of_basis.md)
    degeneracy.py       detects touching pairs, per-cube plan (diagnostics)
    acoustic.py         the three acoustic bands around Gamma via their 3x3
                        block (docs/acoustic_gamma_block.md)
    validation.py       Hilbert-transform cross-check
    exceptions.py       TresSerolsError, InvalidInput, GridShapeError,
                        IntegrationError, GammaIsolationError
tests/
    fixtures.py           synthetic multi-band test models (not part of the package)
    conftest.py           pytest configuration
    test_reference.py     regression against tests/reference/ (see generate.py there)
    test_core.py          unit tests for each building block
    test_integration.py   end-to-end sum-rule / Hilbert-transform cross-checks
    test_pairs.py         effective-block pair integration (synthetic touching pair)
    test_degeneracy.py    contact detection, per-cube plan, phonon driver
    test_acoustic.py      acoustic 3x3 block at Gamma (quadrature, patches,
                          model, radial quadrature, rules, driver)
    test_noncubic.py      end to end on a non-cubic grid (tetragonal crystal)
    test_projected.py     projected DOS and supercell Green's matrices
    test_weights.py       delta-function weights at the nodes
    test_three_phonon.py  three-phonon weights
    test_two_dimensional.py, test_one_dimensional.py
                          layers and wires, with the real materials of lowdim_data
    test_subperiodic.py   sections of a zone and their derivatives
examples/
    synthetic_phonon_demo.py   synthetic 6-branch model on an offset 12^3
                               grid: DOS against phonopy's tetrahedron method
    phonopy_silicon_demo.py    silicon (phonopy force constants), Gamma-
                               centred 12^3 grid, pairs + acoustic block:
                               DOS vs omega, Im G and Re G vs W, against
                               the tetrahedron method on 12^3 and 64^3
    phonopy_silicon_low_frequency_demo.py
                               silicon at omega = 0.01-5 rad/ps against a
                               self-checking reference from the exact
                               dynamical matrix (docs/low_frequency_reference.md)
    benchmark_silicon.py       timing and memory against phonopy's
                               tetrahedron DOS (docs/benchmark_silicon.md)
    phonopy_tinisn_demo.py, phonopy_graphite_demo.py
                               TiNiSn (12^3) and graphite (160x160x12); need
                               data that are not distributed (see the scripts)
    lowdim_phonopy.py          phonopy force constants on a section of the
                               zone as a PhononGrid (shared helper)
    lowdim_graphene_demo.py, lowdim_mos2_demo.py, lowdim_ws2_nanotube_demo.py
                               graphene, MoS2 (raw and corrected force
                               constants) and a WS2 nanotube, from lowdim_data
    almabte_line_crosscheck.py, almabte/
                               the one-dimensional path against almaBTE's
                               Green's functions (needs almaBTE)
    boltztrap2_si_dos.py       the electronic DOS of silicon against
                               BoltzTraP2 (needs BoltzTraP2)
    shengbte_inas_isotopes.py, run_shengbte_inas.sh
                               isotopic scattering rates of InAs from the
                               t matrix, against ShengBTE (needs ShengBTE)
    fortran/                   a Fortran example program (tight binding)
    si_phonopy_data/           phonopy's Si example dataset
                               (POSCAR-unitcell, FORCE_SETS)
lowdim_data/            force constants of graphene, an MoS2 monolayer and a
                        WS2 nanotube, with a README per system on its origin
math/                   the book The Mathematics of TresSerols (LuaLaTeX), its
                        figure data and the scripts that produce them
docs/                   Sphinx documentation: user's guide, design notes, API
```

## Documentation

The full documentation (user's guide, design notes, and the Python, C++
and C API extracted from the sources) is built with Sphinx; it also needs
Doxygen (for the C and C++ pages) and LaTeX with `dvisvgm` (the formulas
are rendered to SVG):

```
uv run --group docs sphinx-build docs docs/_build/html
```

Then open `docs/_build/html/index.html`. The book is built separately; see
[math/README.md](math/README.md).

## Testing

```
uv run pytest tests/                                   # Python, end to end
cmake -S . -B build/cpp -G Ninja && ninja -C build/cpp && ctest --test-dir build/cpp   # C++
```

With `-DTRES_SEROLS_BUILD_FORTRAN=ON`, `ctest` also runs the Fortran tests.

`tres_serols_oracle` (with `-DTRES_SEROLS_BUILD_ORACLE=ON`, off by default;
not run by `ctest`) is an independent reference for the certified leaves'
transverse quadrature, for checking it on patches that have no closed form.
For every certified leaf of each patch it integrates $`N`$, $`g`$ and
$`\mathrm{Re}\,G`$ with its own exact line integrals (in long double, and in
quadruple precision for lines whose roots nearly coincide, which is why it
needs the header-only Boost.Multiprecision) and an error-controlled
transverse rule (15-point Gauss–Kronrod panels bisected by their error
estimates, split only where the integrand is singular), and writes them
next to the library's result for that leaf:

```
cmake -S . -B build/cpp -G Ninja -DTRES_SEROLS_BUILD_ORACLE=ON
ninja -C build/cpp tres_serols_oracle
build/cpp/cpp/tests/tres_serols_oracle input output [tolerance] [max panels]
```

The input holds the number of patches, then for each its id, leaf depth and
number of energies, its 64 coefficients and its energies; the comment at
the top of `cpp/tests/transverse_oracle.cpp` gives the output's columns. It
takes some $`10^4`$ to $`10^5`$ lines per leaf and energy (at tolerance
$`10^{-6}`$, Re G within $`10^{-9}`$ of its maximum on the closed-form
cubes) and is meant for analysis only.

## References

R. I. Saye, "High-order quadrature methods for implicitly defined surfaces
and volumes in hyperrectangles," *SIAM Journal on Scientific Computing*
**37**, A993–A1019 (2015).

R. I. Saye, "High-order quadrature on multi-component domains implicitly
defined by multivariate polynomials," *Journal of Computational Physics*
**448**, 110720 (2022).

## License

TresSerols is licensed under the [Apache License, Version 2.0](LICENSE).
Third-party components keep their own licenses, listed in [NOTICE](NOTICE)
with their full texts under `licenses/`: Eigen (MPL-2.0), fmt (MIT),
OpenBLAS (BSD 3-Clause), all fetched at build time and compiled
into the library; phonopy's silicon example dataset in
`examples/si_phonopy_data/` (BSD 3-Clause); and the WS₂ nanotube data in
`lowdim_data/WS2_nanotube_6_6/`, from the PULGON project's `transmission`
repository (Apache-2.0).
