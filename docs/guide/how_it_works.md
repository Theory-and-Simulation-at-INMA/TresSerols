# How it works

This page summarizes the method; the article derives it and measures
its accuracy.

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
   its crossings. The rule is graded toward each such point $s$, $x = s +
   (b - s)\tau^k$ with Gauss nodes in $\tau$: $k = 2$ on the outer segments,
   which absorbs the square roots of $N$ and $g$ at a turning point, and
   $k = 4$ on the first quarter of an inner segment next to a crossing, where
   $\mathrm{Re}\,G$ has a logarithm (grading the whole segment would sample
   its far end poorly); the leaf's own ends, where nothing is singular, keep
   the plain rule. A crossing just outside a segment, or a pair of complex
   ones just off the real axis, makes the integrand
   nearly singular there, and the rule is graded toward it as well: for a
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
   near miss being always next to the energy's level set. The same holds
   where the level set itself turns ($\partial W/\partial x = 0$ along the
   safe axis) just beyond a face: the lines' $1/|\partial W/\partial x|$
   then has a square-root singularity just past the ends of the
   transverse segments. That point is estimated to second order and
   refined by Newton's method on the tricubic; where it lies within reach
   of a segment's end, the rule there takes a piece of half its distance
   graded toward the end, then plain pieces doubling in length. The 2D
   quadrature (contours instead of surfaces) does the same on its
   transverse lines.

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
Aberth–Ehrlich iteration. The article derives both treatments, that of
the touching pairs and that of the acoustic bands at $\Gamma$.

The limits of each step, and how to check a result, are in {doc}`accuracy`.
