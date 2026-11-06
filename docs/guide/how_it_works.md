# How it works

This page summarizes the method. The full mathematics, derived from the
ground up with every numerical tool explained and every claim measured, is
in the book *The Mathematics of TresSerols*, in the repository's `math/`
directory (LuaLaTeX; `math/README.md` explains how to build it and how to
regenerate its figures from the library).

## The per-band engine

1. **Interpolation** (`cpp/src/band_patches.cpp`, `hermite.cpp`). One
   tricubic Hermite patch per band and grid cube, built on the fly inside
   the scan (patches are never stored for the whole grid). Only $W$ and
   $\nabla W$ are assumed available: the patch's mixed partials
   ($W_{uv}$, $W_{vw}$, $W_{wu}$, $W_{uvw}$) are estimated by periodic
   central finite differences. This mirrors what a real DFPT or
   finite-displacement phonon calculation provides.

2. **Safe-axis certification** (`cpp/src/bernstein_bridge.cpp`). Reducing
   the 3D integral along a fixed axis fails near folds and critical points.
   Instead, each cube certifies a direction along which the band is
   provably monotonic: rigorously, through the range-enclosure property of
   the Bernstein form, not by sampling. Cubes where no direction qualifies
   (only near a true critical point of a band) are bisected into octants and
   re-tested, down to `max_depth` levels. This is Saye's height-function
   (dimension-reduction) quadrature, specialized to the tricubic case.

3. **Quadrature** (`cpp/src/quadrature.cpp`). On each certified leaf, a 2D
   Gauss–Legendre rule over the two free coordinates, with an exact (Cardano)
   cubic root-find along the safe axis at each node. That gives $N(W)$,
   $\mathrm{Re}\,G(W)$ and $g(W)$ from the same roots in one pass; $g$
   comes *directly* from $1/|\partial W/\partial x|$ at each crossing (the
   surface-integral form of $\int \delta(W - W(\mathbf k))\,d^3k$), not by
   differentiating a fit to $N$. The transverse coordinates are split
   exactly where the integrand stops being smooth, so no $W$-dependent
   feature moves underneath a fixed grid: the inner one where the leaf's
   boundary-value polynomials (the band on its two faces across the safe
   axis) cross the query $W$; the outer one where those crossings meet the
   leaf's inner edges and where the crossing curves turn back (the
   *turning points*, where the band on a face is stationary along the inner
   axis -- Saye's branch points one level down). The turning points are
   traced once per leaf, independently of $W$, so each energy only locates
   its crossings. The rule is graded towards each such point $s$, $x = s +
   (b - s)\tau^k$ with Gauss nodes in $\tau$: $k = 2$ on the outer segments,
   which absorbs the square roots of $N$ and $g$ at a turning point, and
   $k = 4$ on the first quarter of an inner segment next to a crossing, where
   $\mathrm{Re}\,G$ has a logarithm (grading the whole segment would sample
   its far end poorly); the leaf's own ends, where nothing is singular, keep
   the plain rule. A crossing just outside a segment, or a pair of complex
   ones just off the real axis, makes the integrand
   nearly singular there, and the rule is graded towards it as well: for a
   real crossing as above, with $\tau$ starting above 0; for a pair $c
   \pm i d$, on the first quarter of the segment, by $x = c + d \sinh u$
   with Gauss nodes in $u$, which turns $\ln((x - c)^2 + d^2)$ into an
   analytic function. Near means inside the Bernstein ellipse of a real
   crossing a quarter of the segment past its end, on which the 6-point
   rule's error is ~$10^{-6}$. The outer rule is graded the same way where
   a turning curve comes close to $W$ without reaching it, at an extremum
   inside the face or just past its end. This covers the energies just
   outside a leaf's range, where the band comes close to them: the plain
   rule resolves them poorly, and shrinking the leaves does not help, a
   near miss being always next to the energy's level set.

4. **Scan and assembly** (`cpp/src/bands.cpp`). Steps 1–3 for every (band,
   cube) pair, parallelized with OpenMP, then the volume, prefactor and
   degeneracy scaling. No numerical differentiation anywhere.

## The two paths

Both paths run the same scan, with the $\mathrm{Re}\,G$ part switched on or
off.

- The **Green's-function path** needs every complex root along each line,
  for the partial fractions of $\mathrm{Re}\,G$. Where an energy lies outside a
  line's range, a Gauss–Legendre rule with a rigorous error bound replaces
  the root-finding.
- The **DOS path** needs only the real crossings. Where an energy lies
  outside a region's rigorous range (Bernstein bounds of a leaf, Gershgorin
  bounds of a 3×3 block), $g = 0$ and $N$ is a step: no work at all. This
  is what makes it several times cheaper.

## Blocks

Touching band pairs and the acoustic bands at $\Gamma$ go through the same
machinery applied to their effective blocks: the band values of a pair are
the roots of $\det(W - H_\text{eff})$, a degree-6 polynomial along a line;
those of the 3×3 block, a degree-9 one. The polynomials' roots are found by
Aberth–Ehrlich iteration. See {doc}`../change_of_basis` and
{doc}`../acoustic_gamma_block`.

## Known limitations

**The transverse quadrature within each leaf.** Both transverse
coordinates are split at every point where the integrand stops being
smooth, including the turning points of the crossing curves. What remains
is smooth but can be sharply curved, and the fixed rule on each piece
resolves it the worse the larger the leaf. Against an independent
error-controlled reference (`tres_serols_oracle`) on cubes of real
crystals and random tricubics, a cube's $g$ and $\mathrm{Re}\,G$ are
within a few $10^{-6}$ of their maxima at the 99th percentile (medians
$10^{-7}$ to $10^{-10}$), and within about $10^{-4}$ at worst: on cubes
certified whole, and on half-cube leaves next to a mirror face (where the
band's normal derivative vanishes). Cut into eight, such a leaf's error
falls by two to three orders.

**Cubes with no certified axis.** Below `max_depth`, a cube where no axis
can be certified (only at a true critical point of a band) falls back to a
dense-sample estimate. It is crude, but by the default depth it covers a
negligible volume. The samples are spread linearly onto equally spaced
energies across their range (a continuous, piecewise-linear density, zero
at the extreme values), and $N$, $g$ and $\operatorname{Re} G$ are that
density's exact integral, value and principal value, so they do not jump
or spike where an energy meets a sample. Energies outside such a cube's band range (a rigorous
Bernstein bound) do not need it: there $g = 0$, $N$ is 0 or the cube's
volume, and $\operatorname{Re} G$ is the integral of a smooth function,
done by a tensor Gauss rule whose size follows from an error bound (below
$10^{-15}$ of the integrand's scale, as for the far lines). On the
projected Green's matrices the same rule takes whole cubes whose range is
far from every energy, such as the optical bands at low frequency,
without any leaves.

**Genuine non-smoothness at a critical point.** Near a 3D band extremum,
$g(W) \propto \sqrt{W - W_0}$, so $dg/dW$ diverges as $W \to W_0$. That is
the physics, not a numerical artifact: no finite quadrature makes a sampled
$g$ look smooth arbitrarily close to $W_0$.

**Resolution of downstream integrals.** Because $g$ is not smoothed by a
fit, a coarse energy grid shows its own resolution error in downstream
numerical work, e.g. the trapezoidal integral of
{py:func}`~tres_serols.validation.hilbert_transform_re`.

The sum rule and the Hilbert-transform cross-check are the right tools to
judge whether the grid and `max_depth` are fine enough.

## What TresSerols does not do

- It does not compute $W(\mathbf k)$ or $\nabla W(\mathbf k)$: no dynamical
  matrix, no force constants. That is the caller's input.
- It does not reconnect bands across crossings. Bands sorted by value pick
  up kinks where physical branches cross; the phonon driver's pair
  treatment handles touching adjacent bands, but other band structures
  should be connected by continuity (e.g. eigenvector overlap) if that
  matters.
- No van Hove point detection or classification (straightforward to add on
  top of the same leaf decomposition).
- The cost scales as $O(n_\text{bands} \times N^3 \times n_E)$.
