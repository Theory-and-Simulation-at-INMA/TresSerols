"""
The reference regression data: N, g and Re G for fixed inputs.

tests/test_reference.py recomputes each case with the current
implementation and compares at rounding level. The case definitions below
follow the current API; the inputs they use must stay the same. Each case
runs both paths: N from the DOS path (for phonons at omega = sign(W)
sqrt|W|), g = -Im G / pi and Re G from the Green's-function path at the
stored W. (The tests check the paths against each other: tests/fixtures.py,
band_both, phonon_both.)

History of the stored tests/reference/<case>.npz:

- generated from revision 6e78f0a (the Python implementation);
- re-baselined when the per-band patches moved to C++ (phase 1): the new
  patches equal the old ones to 4e-14 relative, and the old patches
  integrated by the new code reproduce the old data to 1e-15; the new
  rounding moves N by up to 2e-6 and g by up to 2.5e-4 of its maximum
  (single energies next to van Hove points, where g is ill-conditioned);
- re-baselined when the block patches moved to C++ (phase 2): frames and
  window data equal the Python ones to 1e-14, pair and 3x3 patches to
  1e-13, overlaps to 1e-15; the cases with blocks moved by up to 7e-8
  (N, Re G), those without are unchanged;
- re-baselined when the Gamma treatment moved to C++ (phase 4): the model's
  coefficients equal the Python ones to 7e-13 (the same minimum-norm least
  squares), the rule-4 checks to 2e-16, the radial integrals to 8e-12;
  CsCl moved by 3e-9 (g) and the tetragonal crystal by 9e-8 (Re G);
- silicon and tinisn re-baselined when the pair quadrature started
  building its lines from per-leaf polynomials in the transverse
  coordinates (the same coefficients summed in a different order): on the
  Si 12^3 pairs alone N stays within 6e-15 and g, Re G within 5e-9 of
  their maxima; the stored totals moved by 1.3e-9 (Si, g) and 1.2e-9
  (TiNiSn, Re G); the other cases are unchanged;
- cscl, silicon and tetragonal re-baselined when the root finder began
  exploiting the real coefficients (updating only the real roots and one
  member of each conjugate pair; the same roots, converged in a different
  order) and the pair quadrature summed conjugate partial fractions once:
  on the Si 12^3 pairs N stays within 1e-14 and g, Re G within 6e-9 of
  their maxima; the stored totals moved by 1.2e-9 (CsCl and Si, g) and
  3.7e-8 (tetragonal, Re G); the other cases are unchanged;
- cscl, flexural, silicon, tetragonal and tinisn re-baselined for a
  CORRECTION: the per-band far-line rule (energies outside a line's
  range: g = 0, N a step, Re G by a Gauss rule with a rigorous error
  bound) replaced the closed-form line integrals where they were wrong.
  Checked against exact or independent values: Si (a patch 5000 below W's
  range: the rule matches a dense long-double 128^3 Gauss reference to
  1e-16, the old value was 4.3% off; totals moved by 7e-7 of Re G's
  maximum); tetragonal (the rule 32.05926, dense reference 32.05942, old
  31.50151; 7e-4); flexural (exactly flat optical bands: Cardano on a
  constant cubic gave Re G(4.9) = +18474, the rule -11.28, as sum 1 / (W -
  W_n) says); CsCl (spurious crossings above a patch's range: old N
  0.99946 and g 2.2e-3 where the exact values are 1 and 0; 4e-7 in N).
  sixband is unchanged;
- cscl, flexural, silicon, tetragonal and tinisn re-baselined for a
  CORRECTION found by checking the new DOS path against the
  Green's-function path: Cardano's formula (cardano.cpp) took the root of the discriminant with
  the sign that cancels, so for cubics with a small depressed coefficient p
  (a2^2 ~ 3 a1 a3) all three roots were rounding noise (on a CsCl line:
  0.367 and 1.314 +- 0.546i instead of -0.0747 and 1.535 +- 0.929i; a
  "real root" inside the line where the band does not reach W). On that
  CsCl cube g was 2.5% off, now equal to the DOS path (which skipped the
  leaf by its Bernstein range) and to brute-force sampling. The stored
  totals moved by up to 3.6e-4 (CsCl, g and Re G), 2.9e-4 (tetragonal),
  1e-5 (Si), 3e-7 (TiNiSn) and 7e-10 (flexural) of their maxima; sixband is
  unchanged.
- all cases re-baselined for two per-band quadrature changes, checked
  against references from cubes split into 3^3 and 4^3 sub-cubes: outer
  breakpoints at the turning points of the face-crossing curves, with the
  smoothstep substitution on segments that end at breakpoints; and a
  CORRECTION, near-double roots merged only when their separation is
  negligible next to their distance from the interval's ends (a fixed
  threshold of 1e-3 merged a close conjugate pair next to an end -- a line
  grazing the isosurface on a mirror-plane face -- and lost its 1/sqrt
  behaviour: on a CsCl band-5 cube Re G 8.9 with the substitution, 1.67
  without, 1.724 exact). On the InAs (ShengBTE Test-VASP) 12^3 bands the
  per-band Re G error fell from 4.1e-3 to 4.2e-4 of its maximum and N's
  from 5.4e-6 to 2.7e-6; CsCl band 5 at W = 7.995 went from 1.6058 to
  1.6226 (exact 1.6228). The stored totals moved by up to 7.8e-6 (N),
  1.8e-3 (g) and 5.4e-3 (Re G) of their maxima.
- cscl, flexural, silicon, tetragonal and tinisn re-baselined for two
  CORRECTIONS of the Gamma model's face quadrature, checked against an
  independent integral of each fitted model (its eigenvalues and
  Hellmann-Feynman gradients on 129^3 nodes over the box, through the
  per-band engine; uncertain to about 1e-4 of g's maximum): (1) closed
  contours inside a pyramid's face (c9f9354): on the silicon model the
  error of g fell from 1.9e-3 to 1.6e-5; (2) radial folds, where a sheet
  is stationary along a ray inside the box and the face integrand
  diverges along the fold curves (the face quadrature now splits there):
  on the CsCl model the error of g fell from 0.26 to 1.8e-4, on the
  tetragonal one from 6.5e-2 to 2.0e-4, both inside their fold windows;
  the other models have no folds, and (2) leaves them bit-identical. The
  stored totals moved by up to 3.1e-5 (N), 1.1e-2 (g) and 4.1e-2 (Re G)
  of their maxima (CsCl and tetragonal; Si and TiNiSn by up to 1.3e-6,
  7.8e-4 and 1.2e-3; flexural by up to 6.8e-5).
- silicon and tinisn re-baselined for a CORRECTION of the per-band lines:
  Cardano's formula divided by a line's cubic coefficient even where it was
  rounding noise (1e-16 to 1e-12 of the others, on lines along which a
  patch is quadratic up to rounding), and lost those roots' digits; such
  lines are now solved in their actual degree. On TiNiSn at W = 457.87, g
  is the same to every printed digit with the switch anywhere between
  1e-12 and 1e-6 of the other coefficients, and the old value appears only
  when the noise-level lines go through Cardano. The stored totals moved by
  up to 1.9e-5 (Si, Re G) and 1.5e-4 (TiNiSn, Re G) of their maxima, at 2
  and 9 energies; the other cases are unchanged.
- tetragonal re-baselined when the symmetry-based pair detection was
  removed from the library: the case had used it, and now plans its cubes
  by the numerical detection like the others. The stored totals moved by
  up to 9.1e-5 (N, at 4 of 40 energies), 3.2e-3 (g, at 4) and 2.0e-3
  (Re G) of their maxima; the other cases are unchanged.
- all cases re-baselined when the uncertified leaves' energies outside
  their range took the far rule of boxes (a tensor Gauss rule with a
  rigorous error bound) instead of the equal-weight 24^3 samples, whose
  error at the cases' max_depth = 3 reached 1e-6 - 1e-5 of Re G. Checked
  against max_depth = 7 (the fallback leaves 16 times smaller per axis):
  flexural moved by more than 1e-9 at 5 energies, now within 6e-16 of depth 7 where the old values
  were off by up to 1.1e-8; CsCl and tetragonal moved nearer depth 7 at
  46 of 59 and 35 of 40 energies (the rest dominated by the energies
  inside the leaves' range, sampled as before). N and g are unchanged to
  rounding; Re G moved by up to 2.0e-5 (CsCl), 1.1e-5 (TiNiSn), 3.3e-6
  (tetragonal), 4.9e-7 (Si) and 1.2e-8 (flexural, sixband) of its
  maximum.
- cscl, flexural, silicon, tetragonal and tinisn re-baselined for a
  CORRECTION of the Gamma model's radial panels: their roots now do not
  depend on the root finder's starting guesses. Where a ray grazes the
  isosurface (two roots of a panel close together, real or a conjugate
  pair) the backward-stable roots were only good to ~1e-9, and g and even
  whether such a root counted as real depended on the previous ray's
  roots, i.e. on the order of the scan: on the old code, starting every
  ray cold instead moved g by 4e-7 (CsCl, W = 2.075) and 1.3e-5
  (tetragonal, W = 1.269) of its maximum. Those roots are now polished in
  double-double arithmetic, close pairs decided from the local quadratic,
  and the residues take P' from the same accurate evaluation instead of
  lead prod (z_i - z_j), which carried the far roots' errors (on the
  tetragonal panels with the largest change, against 50-digit principal
  values: 6e-7 relative error before, below 1e-9 after). Checked: warm
  starts along the old order, per pyramid and cold for every ray now agree
  to 2e-15 on every case. The stored totals moved by up to 1.5e-5 (CsCl,
  Re G), 1.4e-5 (tetragonal, g), 5.4e-8 (Si, Re G), 9.1e-9 (TiNiSn, Re
  G) and 8.2e-9 (flexural, Re G) of their maxima; sixband is unchanged.
- All six cases re-baselined when the
  uncertified leaves' Re G at energies inside their range became the exact
  principal value of their 24^3 samples spread linearly onto 48 nodes (a
  continuous density) instead of the samples' sum of 1 / (W - w), which
  spiked wherever W met a sample (on a linear band over a whole cube,
  against its exact Re G: errors up to 8 times Re G's scale before, within
  6 % after). Checked against max_depth = 7: the largest deviation of Re G
  fell from 1.1e-2 to 4.5e-5 (Si), 1.2e-2 to 7.2e-4 (TiNiSn), 3.3e-3 to
  1.5e-3 (CsCl) and 2.9e-3 to 4.8e-4 (tetragonal) of its maximum, the RMS
  by 2 to 240 times; flexural moved by 9e-9 at 2 energies. N and g are
  unchanged to rounding; Re G moved by up to 1.2e-2 (TiNiSn), 1.1e-2 (Si),
  3.0e-3 (CsCl), 2.5e-3 (tetragonal) and 9.5e-9 (flexural) of its maximum;
  sixband is unchanged.
- All six cases re-baselined when the
  uncertified leaves' N and g came from the same density as their Re G
  (its exact integral and value) instead of the samples' count below W and
  in a window of their typical spacing (about one sample: on the linear
  band of the test, g was off by up to 9 times its maximum, now within
  4 %), and that density's end nodes moved inside the samples' range (zero
  at the extreme values, so that g does not reach beyond them). Checked
  against max_depth = 7: the largest deviation of g fell from 3.2e-4 to
  1.6e-5 (Si), 9.2e-4 to 2.0e-4 (TiNiSn), 2.4e-3 to 1.0e-3 (CsCl) and
  8.7e-4 to 6.8e-4 (tetragonal) of its maximum; N and Re G stayed as near
  as before. g moved by up to 2.3e-3 (CsCl), 1.6e-3 (tetragonal), 9.2e-4
  (TiNiSn) and 3.1e-4 (Si), Re G by up to 6.8e-5 and N by up to 3.4e-8 of
  their maxima; flexural moved by 3.3e-9 (Re G), sixband is unchanged.
- All six cases re-baselined when the
  uncertified leaves' 24^3 samples moved to the centres of equal cells
  (the midpoint rule) from a lattice that included the leaf's faces with
  the same weight as its interior. On the linear band of the test the
  errors fell from 6.0 % to 0.68 % (Re G), 4.3 % to 0.45 % (g) and 1.2 %
  to 0.026 % of the volume (N). Checked against max_depth = 7: every case
  moved nearer, the largest deviation falling from 1.6e-6 to 6.9e-8 (CsCl,
  N), 1.0e-3 to 1.1e-4 (CsCl, g), 1.5e-3 to 3.2e-4 (CsCl, Re G), 6.8e-4 to
  1.2e-4 and 4.3e-4 to 4.3e-5 (tetragonal, g and Re G), 4.8e-5 to 5.3e-6
  (Si, Re G), 2.0e-4 to 3.3e-5 and 7.2e-4 to 6.4e-5 (TiNiSn, g and Re G),
  4.7e-7 to 4.4e-9 (flexural, Re G) of the maxima. The totals moved by up
  to 1.7e-6 (N), 1.0e-3 (g) and 1.5e-3 (Re G) of their maxima; sixband is
  unchanged.
- All six cases re-baselined when the
  certified leaves' transverse segments took the endpoint substitution
  only at the ends that need it (x = a + h t^2 at breakpoints inside the
  leaf, and at the leaf's own ends only when its certification margin is
  small; before, the smoothstep at both ends of every segment) and the
  energies just outside a leaf's range took a transverse grid graded
  towards the band's closest point. Checked against max_depth = 7: every
  case moved nearer, the largest deviation falling from 1.8e-6 to 6.9e-8
  (CsCl, N), 5.6e-4 to 1.2e-4 and 2.7e-4 to 4.2e-5 (tetragonal, g and Re
  G), 1.3e-4 to 5.1e-6 (Si, Re G), 4.5e-4 to 6.5e-5 (TiNiSn, Re G) and
  2.3e-5 to 4.4e-9 (flexural, Re G) and 3.9e-3 to rounding (sixband,
  Re G) of the maxima; against algoim's quadrature on 60 Si cubes
  (tests/test_algoim_reference.py) N moved from 2.0e-4 to 4.1e-5 of a
  cube's volume. The totals moved by up to 2.6e-6 (N), 5.6e-4 (g) and
  3.9e-3 (Re G) of their maxima.
- All six cases re-baselined when the certified leaves' transverse rule
  was graded towards every nearby crossing (x = s + (b - s) tau^k: k = 2
  on the outer segments, k = 4 on the first quarter of the inner ones;
  towards crossings just past a segment's end, conjugate pairs just off
  the real axis and the turning curves' near misses too, replacing the
  near-miss grid) and, a CORRECTION, a line's root counted as real only
  for |Im| < 1e-9 (1e-6 counted a conjugate pair next to a tangency as two
  crossings: CsCl's g 26 % high at one energy). Checked against max_depth
  = 7: every case moved nearer, the largest deviation falling from 4.1e-7
  to 6.9e-8 (CsCl, N), 3.0e-4 to 1.2e-4 and 2.9e-4 to 4.2e-5 (tetragonal,
  g and Re G), 2.8e-5 to 8.9e-6 and 4.2e-5 to 5.1e-6 (Si, g and Re G),
  1.2e-4 to 6.5e-5 (TiNiSn, Re G), 1.2e-5 to 4.4e-9 (flexural, Re G) and
  7.3e-4 to rounding (sixband, Re G) of the maxima; TiNiSn's g stayed as
  near (3.3e-5). The totals moved by up to 8.3e-7 (N), 3.0e-4 (g) and
  7.3e-4 (Re G) of their maxima.
- All six cases re-baselined when the transverse rule took the sinh map x
  = c + d sinh(u) towards conjugate pairs c +- i d (instead of the power
  map towards a real point d beyond) and counted a crossing as near by its
  Bernstein ellipse (a pair over a segment's middle up to 0.56 of its
  length off the axis, not 0.25). Checked against max_depth = 7: the
  largest deviations stayed as near or fell, N's from 1.5e-7 to 6.9e-8
  (CsCl), 3.2e-8 to rounding (sixband) and 6.6e-10 to rounding
  (flexural); the totals moved nearer at most energies, by up to 1.5e-7
  (N), 3.2e-6 (g) and 2.3e-5 (Re G) of their maxima.
- cscl, flexural, silicon, tetragonal and tinisn re-baselined when the
  own ends of leaves certified with a small margin lost the t^2
  substitution (no effect on a closed-form leaf with margin 0.048). The
  checks against max_depth = 7 cannot judge this: the leaves certified at
  depth 3 are the same at depth 7. The totals moved by up to 1.5e-7 (N),
  3.0e-6 (g) and 9.6e-6 (Re G) of their maxima; sixband is unchanged.
- All six cases re-baselined for a CORRECTION: a line's crossing is
  decided by the sign change of E - W between its ends (once, the leaf
  being certified monotonic), not by the imaginary parts of the roots: a
  real crossing next to a second real root just outside the leaf comes
  out as a pair ~1e-8 off the axis, and |Im| < 1e-9 lost it (on an Si
  cube, against the oracle tres_serols_oracle, N 1.75e-3 and g 1 % low).
  The totals moved by up to 1.2e-7 (N) and 2.1e-4 (g, tetragonal; TiNiSn
  6.8e-6, Si 7.3e-7) of their maxima; Re G is unchanged.
- silicon and tinisn re-baselined when the pair polynomial was assembled
  as (W - s/2)^2 - d/4 instead of W^2 - W s + (s^2 - d)/4, whose
  cancellation left rounding noise in P's small coefficients. One energy
  of each moved: TiNiSn at 2238.48 by 5.0e-8 (N), 1.0e-4 (g) and 6.3e-4
  (Re G) of the maxima, the old values noise (Re G jumped by up to 8e-4
  between neighbouring doubles; now smooth, the same alone or in the
  batch); Si at 8113.35 by 1.6e-5 (g) and 5.2e-6 (Re G), an energy
  sensitive to rounding either way (Re G jumps by 3e-5 at +-1e-9 relative
  before, 7e-6 after, and its value now depends on the batch by 6e-6).
- cscl and tetragonal re-baselined when the pair, 3x3 and Gamma paths
  moved to the shared line kernel (rational_line.hpp): Re G by 1.1e-8
  (CsCl) and 1.8e-6 (tetragonal, one energy) of the maxima, g by 9e-10;
  the other cases moved below 1e-9.

    python tests/reference/generate.py [repository root] [case ...]

regenerates the files; do it only after such a check, or when a change of
results is intended.
"""

import os
import sys
import time

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(
    sys.argv[1]
    if __name__ == "__main__" and len(sys.argv) > 1
    else os.path.join(OUT, "..", "..")
)
sys.path[:0] = [os.path.join(ROOT, "tests")]

from fixtures import (  # noqa: E402
    FlexuralModel,
    band_both,
    cscl_crystal,
    make_six_band_model,
    sample_on_grid,
    tetragonal_crystal,
)

from tres_serols import (  # noqa: E402
    BandGrid,
    PhononGrid,
    phonon_dos,
    phonon_greens,
)


def sixband():
    """The per-band path (as for any band structure), shifted 8^3 grid."""
    W, gW = sample_on_grid(make_six_band_model(), 8, delta=0.037)
    Wq = np.linspace(W.min() - 0.1, W.max() + 0.1, 150)
    r = band_both(BandGrid(W, gW), Wq)
    return dict(
        W_query=Wq,
        N=r.N.per_band,
        dos=r.dos.per_band,
        Re_G=r.re_g.per_band,
    )


def _auto(W, gW, U, V, Wq, **kw):
    grid = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    g = phonon_greens(grid, Wq, max_depth=3, **kw)
    d = phonon_dos(grid, np.sign(Wq) * np.sqrt(np.abs(Wq)), max_depth=3, **kw)
    return dict(
        W_query=Wq,
        N=d.N.total,
        dos=-g.im_g.total / np.pi,
        Re_G=g.re_g.total,
    )


def cscl():
    W, gW, U, V = cscl_crystal().grid_data(6)
    Wq = np.linspace(-0.05, W.max() * 1.05, 60)
    return _auto(W, gW, U, V, Wq, gamma_acoustic_radius=1)


def flexural():
    W, gW, U, V = FlexuralModel().grid_data(12)
    Wq = np.concatenate(
        [np.geomspace(1e-6, 1e-2, 20), np.linspace(0.02, W.max() * 1.05, 40)]
    )
    return _auto(W, gW, U, V, Wq, gamma_acoustic_radius=0)


def tetragonal():
    W, gW, U, V = tetragonal_crystal().grid_data((8, 8, 6))
    Wq = np.linspace(-0.05, W.max() * 1.05, 40)
    return _auto(W, gW, U, V, Wq, gamma_acoustic_radius=0)


def _phonopy_case(ph, grid, radius, W_low_max):
    from tres_serols import phonopy_grid

    g = phonopy_grid(ph, grid)
    W = g.values
    Wq = np.concatenate(
        [
            np.geomspace(1e-4, W_low_max, 30),
            np.linspace(0.0, W.max() * 1.05, 120),
        ]
    )
    return _auto(
        W,
        g.gradients,
        g.eigenvectors,
        g.velocity_matrices,
        Wq,
        gamma_acoustic_radius=radius,
    )


def silicon():
    import phonopy

    data = os.path.join(ROOT, "examples", "si_phonopy_data")
    ph = phonopy.load(
        unitcell_filename=os.path.join(data, "POSCAR-unitcell"),
        supercell_matrix=[2, 2, 2],
        primitive_matrix="auto",
        force_sets_filename=os.path.join(data, "FORCE_SETS"),
        is_nac=False,
        log_level=0,
    )
    return _phonopy_case(ph, 12, 2, 25.0)


def tinisn():
    import phonopy

    path = os.path.join(
        ROOT, "validation", "tinisn_data", "phonopy_params.yaml.xz"
    )
    if not os.path.exists(path):
        raise FileNotFoundError(f"TiNiSn data not found ({path})")
    return _phonopy_case(
        phonopy.load(path, is_nac=False, log_level=0), 12, 2, 25.0
    )


CASES = dict(
    sixband=sixband,
    cscl=cscl,
    flexural=flexural,
    tetragonal=tetragonal,
    silicon=silicon,
    tinisn=tinisn,
)

if __name__ == "__main__":
    for name in sys.argv[2:] or CASES:
        t0 = time.perf_counter()
        try:
            data = CASES[name]()
        except FileNotFoundError as e:
            print(f"{name}: skipped ({e})")
            continue
        np.savez_compressed(os.path.join(OUT, f"{name}.npz"), **data)
        print(f"{name}: {time.perf_counter() - t0:.0f} s")
