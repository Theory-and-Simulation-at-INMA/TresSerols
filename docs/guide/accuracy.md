# Accuracy and limits

TresSerols integrates the interpolated bands without smoothing: a result is
as accurate as the tricubic interpolation of the grid allows, and the
quadrature of that interpolation adds errors well below it almost
everywhere. The article measures both on crystals and closed-form models.
This page says how to check a calculation and where the method's limits
lie.

## Checking a result

- **The sum rule.** With the default normalization, $N$ above all bands
  equals the number of bands, to rounding on any grid; a deviation means
  energies that do not reach above the spectrum.
- **A finer grid.** $g$ and $\operatorname{Re} G$ converge as the grid is
  refined (the gallery's {doc}`../auto_examples/plot_10_convergence`): the
  difference between two grids estimates the error of the coarser one.
- **The Hilbert transform.** {py:func}`~tres_serols.hilbert_transform_re` of
  $g$ should follow the directly computed $\operatorname{Re} G$ wherever
  $g$ is smooth on the scale of the energy grid.
- **`max_depth`** (and, for phonons, `BlockOptions.pair_max_depth`,
  `acoustic_max_depth`): deeper subdivision only changes the cubes next to
  critical points; if raising it changes the result, those cubes matter.

## Known limits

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
$g(W) \propto \sqrt{W - W_0}$, so $dg/dW$ diverges as $W \to W_0$. This is
the physics, not a numerical artifact: no finite quadrature can make a
sampled $g$ look smooth arbitrarily close to $W_0$.

**Resolution of downstream integrals.** Because $g$ is not smoothed by a
fit, a coarse energy grid shows its own resolution error in downstream
numerical work, e.g. the trapezoidal integral of
{py:func}`~tres_serols.hilbert_transform_re`.

**Non-primitive cells.** Folding the bands into a smaller Brillouin zone
leaves the exact DOS per unit volume unchanged, but it can make the
interpolation less accurate: at the same spacing of the wave vectors, the
folded bands change order more often across the corners of a cell or the
stencil of its derivatives. Primitive cells are recommended.

**The acoustic bands at $\Gamma$.** Their model needs the three acoustic
bands to span a subspace that varies smoothly and stays apart from the
other bands at the nodes it reads, and force constants with the
invariances of the crystal: negative values of $W$ in the acoustic bands
near $\Gamma$ signal broken translational or rotational invariance. If the acoustic bands are
not isolated, a {py:class}`~tres_serols.GammaIsolationError` asks for a
finer grid.

## What TresSerols does not do

- It does not compute $W(\mathbf k)$ or $\nabla W(\mathbf k)$: no dynamical
  matrix, no force constants. That is the caller's input.
- It does not reconnect bands across crossings. Bands sorted by value pick
  up kinks where physical branches cross; the phonon driver's pair
  treatment handles touching adjacent bands, but other band structures
  should be connected by continuity (e.g. eigenvector overlap) if that
  matters.
- By default, it does not treat the non-analytic behavior of the optical
  bands of polar crystals at $\Gamma$: their limit there depends on the
  direction, which no interpolating polynomial can represent. The option
  `nonanalytic_at_gamma` does ({ref}`polar crystals
  <phonons-nonanalytic-gamma>`).
- No detection or classification of van Hove points.
