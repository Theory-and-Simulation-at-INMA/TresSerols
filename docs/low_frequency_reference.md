# A reference Green's function at very low frequency

*Implemented in `examples/phonopy_silicon_low_frequency_demo.py` (class
`LowFrequencyReference`). §6 gives its internal convergence, §12 the
example's self-checks and the comparison with TresSerols.*

This note describes how to compute a **reference** lattice Green's function
$G(W) = \operatorname{Re} G(W) + i \operatorname{Im} G(W)$ for
$W = \omega^2$ between $10^{-4}$ and $25\ (\mathrm{rad/ps})^2$, i.e.
**$\omega$ from 0.01 to 5 rad/ps**, with a relative error well below
**$10^{-6}$** in both $\operatorname{Re} G$ and $\operatorname{Im} G$. The
reference is independent of tres_serols. It uses the exact dynamical matrix,
with no interpolation and no band sorting, and it serves to assess
TresSerols' low-frequency results computed from coarse grids.

The method is general for any **non-polar**, dynamically stable crystal
whose force constants are available through phonopy. Si is the worked
example throughout.

---

## 1. Why another reference is needed

The usual reference is phonopy's linear tetrahedron DOS on a 64³
Γ-centred grid, with $\operatorname{Re} G$ from its Hilbert transform. It is
good above a few THz and cannot work at $\omega \lesssim 5$ rad/ps:

- **The isosurfaces are too small for the grid.** In Si the slowest sound
  velocity is $c_\text{TA} \approx 179$ and the fastest
  $c_\text{LA} \approx 516$ (rad/ps)·Å, in phonopy's $2\pi$-free units. An
  isosurface $W = \omega^2$ has radius $k \approx \omega/c$. At
  $\omega = 1$ rad/ps that is $k \approx 0.002$–$0.006$ Å⁻¹. One step of the
  64³ grid along a reciprocal vector is
  $\lvert\mathbf b\rvert/64 = 0.3169/64 \approx 0.005$ Å⁻¹. So the whole
  isosurface fits in about one grid cell, and the linear tetrahedron method
  cannot resolve it. At $\omega = 0.01$ rad/ps the isosurface is a hundred
  times smaller still. Resolving it on a uniform grid would need $N$ in the
  thousands to millions.
- **$\operatorname{Re} G$ inherits every error of $g$.** The Hilbert
  transform turns every error of $g(W)$, including those at the $\sqrt W$
  onset at $W = 0$, into an error of $\operatorname{Re} G$.

## 2. What the answer looks like

Notation and units follow the rest of the package. $\mathbf u$ are reduced
coordinates in the zone (volume 1); $\mathbf k = \mathbf u B$ are Cartesian
wavevectors in phonopy's $2\pi$-free convention (Å⁻¹), with $B$ the matrix
whose rows are the reciprocal vectors $\mathbf b_i$ (the rows of
$\text{inv(cell)}^T$); $V_\text{BZ} = \lvert\det B\rvert$
(0.024491 Å⁻³ for Si), so $d^3u = d^3k / V_\text{BZ}$. $D(\mathbf u)$ is the
dynamical matrix scaled so that its eigenvalues are $W = \omega^2$ in
$(\mathrm{rad/ps})^2$. In "natural units" each band holds one state:

$$
G(z) = \int \operatorname{Tr} (z - D(\mathbf u))^{-1}\, d^3u, \qquad
z = W + i0^+, \qquad \text{(2.1)}
$$

$$
\operatorname{Im} G(W) = -\pi g(W), \qquad
g(W) = \sum_n \int \delta(W - W_n(\mathbf u))\, d^3u.
$$

Near $W = 0$ only the three acoustic bands matter. There
$W_n(\mathbf k) \approx \mu_n(\hat{\mathbf k})\, \lvert\mathbf k\rvert^2$,
where $\mu_n(\hat{\mathbf k})$ are the eigenvalues of the Christoffel matrix
(the long-wavelength limit of the acoustic block of $D$, see
`docs/acoustic_gamma_block.md` §6). Two facts follow and give the reference
two built-in checks:

- **$\operatorname{Im} G \propto \sqrt W$.**
  $g(W) = A \sqrt W\, (1 + O(W))$, with

  $$
  A = \frac{1}{2 V_\text{BZ}} \int d\Omega \sum_{n=1}^{3}
  \mu_n(\hat{\mathbf k})^{-3/2}. \qquad \text{(2.2)}
  $$

  For Si, $A = 6.78021807 \times 10^{-5}$ (Lebedev quadrature of (2.2),
  converged).
- **$\operatorname{Re} G$ is smooth.** $g$ contains only half-integer powers
  of $W$ near 0, and those contribute only to $\operatorname{Im} G$. So
  $\operatorname{Re} G(W) =
  \operatorname{Re} G(0) + W \operatorname{Re} G'(0) + \dots$, with
  $\operatorname{Re} G(0) = -\int \sum_n 1/W_n\, d^3u$ (finite: the $1/k^2$
  at Γ is integrable in 3D). The slope is finite but is **not**
  $-\int \sum_n 1/W_n^2$, which diverges. At these frequencies
  $\operatorname{Re} G$ is therefore a nearly constant number
  ($-5.8613 \times 10^{-3}$ in Si) with a small slope
  ($\approx 2.5 \times 10^{-6}$ per $(\mathrm{rad/ps})^2$). A reference good
  to $10^{-6}$ relative must get that constant right to about
  $6 \times 10^{-9}$ absolute.

## 3. Overview of the procedure

The integrand of (2.1) is singular only on the isosurfaces
$W_n(\mathbf u) = W$. For $W \le 25\ (\mathrm{rad/ps})^2$ those lie in a small
ball around Γ. The zone is split with a smooth partition of unity:

$$
1 = \chi(\lvert\mathbf k\rvert) + (1 - \chi(\lvert\mathbf k\rvert)), \qquad
\chi = 1 \text{ for } \lvert\mathbf k\rvert \le S_1, \quad
\chi = 0 \text{ for } \lvert\mathbf k\rvert \ge S_2,
$$

$$
G(W) = G_\text{in}(W) + G_\text{out}(W),
$$

$$
\begin{aligned}
G_\text{in} &= \frac{1}{V_\text{BZ}} \int_{\lvert\mathbf k\rvert < S_2}
\chi(\lvert\mathbf k\rvert) \operatorname{Tr} (z - D(\mathbf k))^{-1}\, d^3k,
\\
G_\text{out} &= \int (1 - \chi(\lvert\mathbf k(\mathbf u)\rvert))
\operatorname{Tr} (W - D(\mathbf u))^{-1}\, d^3u. \qquad \text{(3.1)}
\end{aligned}
$$

- **$G_\text{out}$** has no singularity on its support: there every
  $W_n > W$. Its integrand is a smooth, real, periodic function of
  $\mathbf u$, so the plain trapezoid rule on a uniform grid converges faster
  than any power of $1/N$. It is real (it contributes nothing to
  $\operatorname{Im} G$).
- **$G_\text{in}$** is written in spherical coordinates around Γ. The angular
  part uses a Lebedev rule. The radial part is integrated along a **contour
  deformed into the complex plane** around the poles, which applies the
  retarded prescription $z = W + i0^+$ **exactly**, without a finite
  broadening $\eta$ and without extrapolating in $\eta$.

## 4. Ingredients

### 4.1 The dynamical matrix at complex wavevector

The contour deformation (§4.5) needs $D$ at complex $\mathbf q$. phonopy
builds $D(\mathbf q)$ as a Fourier sum over the force constants,

$$
D_{ij}(\mathbf q) = \sum_{t \in \text{terms}(i,j)}
\frac{\Phi_t}{\sqrt{m_i m_j}\, m_t}\, e^{2\pi i\, \mathbf q \cdot \mathbf r_t},
\qquad \text{(4.1)}
$$

where $t$ runs over the supercell images of atom $j$ seen from atom $i$:
$\mathbf r_t$ are the smallest vectors of the pair
(`Primitive.get_smallest_vectors()`), $m_t$ their multiplicity, $\Phi_t$ the
3 × 3 force-constant blocks (compact or full format). Each term is an entire
function of $\mathbf q$, so (4.1) extends to complex $\mathbf q$ as it
stands. Two details:

- **Hermitianization.** phonopy returns $(D + D^\dagger)/2$, which is not an
  analytic function of $\mathbf q$. Its analytic continuation, equal to
  phonopy's matrix for real $\mathbf q$, is

  $$
  D_h(\mathbf q) = \tfrac12 \bigl( D(\mathbf q) + D(\bar{\mathbf q})^\dagger
  \bigr). \qquad \text{(4.2)}
  $$

  For Si the rebuilt $D_h$ matches phonopy's dynamical matrix to
  $4 \times 10^{-16}$ (relative) at random real $\mathbf q$. Si has 70 terms
  and $\lvert\mathbf r_t\rvert \le 5.47$ Å.
- **Growth at complex $\mathbf q$.**
  $\lvert e^{2\pi i\, \mathbf q \cdot \mathbf r}\rvert =
  e^{-2\pi \operatorname{Im} \mathbf q \cdot \mathbf r}$. With the contour of
  §4.5, $\lvert\operatorname{Im} \mathbf k\rvert \le \alpha
  \lvert\mathbf k\rvert$, and the largest factor is below 3 for Si. That
  costs less than one significant digit of cancellation.
- **Units.** Multiply by $(2\pi \cdot \texttt{unit\_conversion\_factor})^2$
  so that the eigenvalues are $W$ in $(\mathrm{rad/ps})^2$, as in
  `examples/phonopy_silicon_demo.py`.

No property of the band structure is needed beyond $D$ itself: the trace in
(2.1) is independent of band order and of the eigenvector gauge.

### 4.2 Geometry of the inner ball

- **Cartesian distance to Γ.** For the outer grid, the distance of a point
  $\mathbf u$ to Γ is the minimum of
  $\lvert(\mathbf u - \mathbf G) B\rvert$ over the 27 lattice vectors
  $\mathbf G \in \{-1, 0, 1\}^3$. For a non-cubic reciprocal lattice (Si's is
  bcc) the nearest image is not the one given by wrapping $\mathbf u$ to
  $[-\frac12, \frac12)^3$.
- **The ball must fit in the zone.** $S_2$ must be smaller than the inradius
  of the Brillouin zone (the distance from Γ to the nearest zone face), so
  that balls around different Γ images do not overlap. For Si the nearest
  face is at L, 0.1584 Å⁻¹ (X is at 0.1829).
- **All poles must lie inside $\chi = 1$ with margin**, and no band may reach
  $W_\text{max}$ outside it:

  $$
  S_1\, e^{-\text{ramp}} > \rho\, \frac{\sqrt{W_\text{max}}}{c_\text{min}},
  \qquad
  \min_{\lvert\mathbf k\rvert \ge S_1} W_1(\mathbf k) > W_\text{max},
  \qquad \text{(4.3)}
  $$

  where $\rho \approx 1.3$ allows for dispersion softening ($c$ decreases
  with $\lvert\mathbf k\rvert$) and "ramp" is defined in §4.5. Both
  conditions are checked at run time, the second on the outer grid.
- **Si choice:** $S_1 = 0.10$, $S_2 = 0.15$ Å⁻¹. The poles for $W = 25$ are
  at $\lvert\mathbf k\rvert \le 5/179 = 0.028$, the window ends at
  $S_1/e = 0.037$, and the smallest band value beyond $S_1$ is
  $271\ (\mathrm{rad/ps})^2 \gg 25$ (measured over 1202 Lebedev directions at
  $\lvert\mathbf k\rvert = S_1$).

### 4.3 The partition of unity

$\chi$ must be $C^\infty$ so that the outer integrand is smooth and the
trapezoid rule converges fast. With the standard smooth step

$$
\varphi(x) = \begin{cases} e^{-1/x} & x > 0, \\ 0 & \text{otherwise},
\end{cases}
\qquad
\sigma(x) = \frac{\varphi(x)}{\varphi(x) + \varphi(1 - x)},
$$

$$
\chi(s) = 1 - \sigma\!\left(\frac{s - S_1}{S_2 - S_1}\right).
\qquad \text{(4.4)}
$$

$\sigma$ goes from 0 ($x \le 0$) to 1 ($x \ge 1$), with all derivatives
vanishing at both ends.

### 4.4 The outer integral

$$
G_\text{out}(W) = \frac{1}{N^3} \sum_{\mathbf u \in \Gamma\text{-centred } N^3
\text{ grid}} (1 - \chi(\lvert\mathbf k(\mathbf u)\rvert))
\sum_n \frac{1}{W - W_n(\mathbf u)}. \qquad \text{(4.5)}
$$

- **One diagonalization per grid point, for all $W$.** Each point needs the
  real eigenvalues of $D$ (`eigh` on phonopy's Hermitian matrix), done once;
  $\sum_n 1/(W - W_n)$ is then evaluated for every $W$ at negligible cost.
  Points with $\chi = 1$ (including Γ) are skipped.
- **Convergence.** The integrand is smooth and periodic, and its largest
  variations come from the ramp of $\chi$, which is
  $(S_2 - S_1)/\lvert\mathbf b\rvert \approx 16\%$ of a reciprocal vector
  wide. Si, $W \in [10^{-4}, 25]$: $N = 32 \to 64$ changes $G_\text{out}$ by
  $6 \times 10^{-9}$ (absolute) with $S_1 = 0.06$, $S_2 = 0.12$, and
  $N = 48 \to 64$ by $5 \times 10^{-10}$ with the final $S_1 = 0.10$,
  $S_2 = 0.15$. $N = 64$ costs about 4 s; $N = 96$ is used as the check.

### 4.5 The inner integral: spherical coordinates and a deformed radial contour

In spherical coordinates, $\mathbf k = s \hat{\mathbf k}$,

$$
\begin{aligned}
G_\text{in}(W) &= \frac{1}{V_\text{BZ}} \sum_a w_a \int_0^{S_2} s^2
\chi(s)\, F(s \hat{\mathbf k}_a, W)\, ds, \\
F(\mathbf k, W) &= \operatorname{Tr} (W + i0^+ - D(\mathbf k))^{-1},
\qquad \text{(4.6)}
\end{aligned}
$$

with $(\hat{\mathbf k}_a, w_a)$ a Lebedev rule on the unit sphere
($\sum w_a = 4\pi$).

**Where the poles are.** Along a ray, $F$ has poles where some eigenvalue of
$D(s \hat{\mathbf k})$ equals $W + i0^+$. Near Γ the acoustic eigenvalues are
$\lambda_n(s) = \mu_n(\hat{\mathbf k})\, s^2 + O(s^4)$, with $\mu_n > 0$
**real**: the ray direction is real and only the radial parameter becomes
complex. With the $+i0^+$, the root $s^2 = (W + i0^+)/\mu_n$ gives a pole at
$s = \sqrt{W/\mu_n}$ **slightly above** the positive real $s$-axis. In the
**lower** half-plane, with $s = \lvert s\rvert e^{-i\theta}$ and
$0 < \theta < \pi/2$, $s^2$ has a negative imaginary part, so
$\lambda_n(s) = W + i0^+$ has no solution there. Higher orders in $s$ only
perturb this slightly for the moderate deformations used. Therefore:

> The retarded radial integral equals the integral along any contour from
> 0 to $S_1$ that runs **below** the real axis, where $F$ is analytic. No
> principal value, δ-function or $\eta$ is needed. $\operatorname{Re} G$ and
> $\operatorname{Im} G$ come out together, exactly.

**The contour.** Use $\tau = \ln s$ as the radial variable, so that all $W$
from $10^{-4}$ to 25 (six decades in $s$) are treated alike. With a bump
$\beta(\tau) \in [0, 1]$:

$$
s(\tau) = e^\tau (1 - i \alpha \beta(\tau)), \qquad
\frac{ds}{d\tau} = s(\tau) - i \alpha e^\tau \beta'(\tau). \qquad \text{(4.7)}
$$

The deformation is **local to the poles of the current $W$**, the *window*:

$$
\tau_\text{lo} = \ln \frac{0.5 \sqrt W}{c_\text{max}}, \qquad
\tau_\text{hi} = \min\!\left(\ln \frac{2 \sqrt W}{c_\text{min}},\
\ln S_1 - \text{ramp}\right),
$$

$$
\beta(\tau) = \sigma\!\left(\frac{\tau - \tau_\text{lo} + \text{ramp}}
{\text{ramp}}\right) \left(1 - \sigma\!\left(\frac{\tau - \tau_\text{hi}}
{\text{ramp}}\right)\right), \qquad \text{(4.8)}
$$

- $\beta = 1$ on $[\tau_\text{lo}, \tau_\text{hi}]$, which contains all
  acoustic poles in every direction (by the factors 0.5 and 2 around the
  extreme sound velocities).
- $\beta = 0$ outside $[\tau_\text{lo} - \text{ramp}, \tau_\text{hi} +
  \text{ramp}]$: there the contour is the real axis.
- $c_\text{min}$ and $c_\text{max}$ are computed at run time from the
  Christoffel eigenvalues on the Lebedev directions. Si: ramp = 1,
  $\alpha = 0.4$.

Outside the window the integrand is real, since no eigenvalue is near $W$.
Every acoustic eigenvalue is below $W/4$ or above $4W$ there, and the optical
ones are far above.

*Why a window and not a contour that is complex everywhere.* If the whole
radial path $[s_\text{min}, S_1]$ is deformed, $F$ is complex along the
whole path, and the small $\operatorname{Im} G$ at small $W$
($2 \times 10^{-6}$ at $W = 10^{-4}$) emerges from the cancellation of
imaginary contributions about a thousand times larger. Quadrature errors of
$10^{-9}$ absolute then become $10^{-3}$ relative errors in $g$ at
$\omega = 0.01$ rad/ps. With the window, the imaginary contributions have the
size of $\operatorname{Im} G$ itself, and the relative accuracy of
$\operatorname{Im} G$ equals that of the quadrature (table in §6).

**Radial quadrature.**

- **Deformed part.** Composite Gauss–Legendre in $\tau$ on
  $[\ln s_\text{min}, \ln S_1]$: fixed panels of width 0.25 with 24 nodes
  each, and weights $w_\tau\, s(\tau)^2\, ds/d\tau$ ($\chi = 1$ there).
- **$\chi$ segment.** $[S_1, S_2]$, on the real axis, with 48
  Gauss–Legendre nodes and weights $w\, s^2 \chi(s)$.
- **Innermost piece.** For $0 \le s < s_\text{min}$ ($10^{-9}$ Å⁻¹),
  $D \approx D(\Gamma)$, so $F \approx 3/W$. That piece contributes
  $(4\pi/V_\text{BZ})(3/W)(s_\text{min}^3/3)$, added analytically; it is
  $10^{-21}$ at $W = 10^{-4}$, i.e. irrelevant.

**Evaluating $F$.** For each node $\mathbf k$ (complex in the window),
compute

$$
F = \operatorname{Tr} (W - D_h(\mathbf k))^{-1} \qquad \text{(4.9)}
$$

by solving the $3n \times 3n$ linear system (`numpy.linalg.inv` or `solve`
on the batch). This is backward stable: the computed trace is exact for a
matrix perturbed by $\varepsilon \lVert D\rVert \approx 10^{-12}\
(\mathrm{rad/ps})^2$, a relative perturbation of $10^{-8}$ of the smallest
acoustic eigenvalue at $W = 10^{-4}$. Summing $1/(W - \lambda)$ over
eigenvalues $\lambda$ of the non-Hermitian $D_h$ gives identical numbers for
Si, but its error is harder to bound near nearly degenerate
pairs, such as the TA bands close to their degeneracy directions. Outside the
window the nodes are real and $D$ is Hermitian, so `eigvalsh` is exact and
can be shared by all $W$ (§7).

**The acoustic sum rule.** $D(\Gamma)$ has three eigenvalues $\approx 0$ by
translation invariance. In the phonopy data they are $-9 \times 10^{-13}$,
$1 \times 10^{-13}$ and $2 \times 10^{-12}\ (\mathrm{rad/ps})^2$, negligible
even at $W = 10^{-4}$ (relative $2 \times 10^{-8}$). If a data set violates
it more strongly, symmetrize the force constants (phonopy
`symmetrize_force_constants`), and do the same for the TresSerols input.

### 4.6 The angular quadrature

After the radial integral along the deformed contour, the result
$I(\hat{\mathbf k})$ is an analytic function of the direction. The trace is
symmetric in the bands, so the TA degeneracy directions are not singular,
and no pole touches the contour. A Lebedev rule of algebraic order $L$
therefore converges exponentially in $L$. SciPy provides it as
`scipy.integrate.lebedev_rule` (SciPy ≥ 1.15, BSD-3-Clause, compatible with
this project's Apache-2.0 license). No crystal symmetry is used, which keeps
the method general. Si: orders 35, 47 and 59 agree to $3 \times 10^{-10}$
($\operatorname{Re} G$, absolute) and $5 \times 10^{-11}$
($\operatorname{Im} G$, relative).

## 5. Parameters (Si)

| parameter | value | role |
|---|---|---|
| $W$ range | $10^{-4}, \dots, 25\ (\mathrm{rad/ps})^2$ | $\omega = 0.01, \dots, 5$ rad/ps |
| $S_1$, $S_2$ | 0.10, 0.15 Å⁻¹ | $\chi = 1$ inside $S_1$, 0 beyond $S_2$ (inradius 0.158) |
| $\alpha$ | 0.4 | contour depth, relative to $s$ |
| ramp | 1 (in $\tau = \ln s$) | width of the contour's return to the real axis |
| window | $[0.5\sqrt W/c_\text{max},\ \min(2\sqrt W/c_\text{min}, S_1/e)]$ | where the contour is complex |
| radial panels | width 0.25 in $\tau$, 24 GL nodes | from $s_\text{min} = 10^{-9}$ to $S_1$ |
| $\chi$ segment | 48 GL nodes on $[S_1, S_2]$ | real axis |
| Lebedev order | 47 (770 directions) | angular rule |
| outer grid | Γ-centred 64³ (check with 96³) | trapezoid rule |

Everything else is computed at run time: $c_\text{min}$, $c_\text{max}$,
$A$, $V_\text{BZ}$, and the inradius (from the lattice).

## 6. Accuracy (Si)

**Internal convergence.** Every parameter is varied around the defaults
above; changes, maximum over
$W \in \{10^{-4}, 10^{-3}, 10^{-2}, 0.1, 1, 10, 25\}$:

| change | $\operatorname{Re} G$ (absolute) | $\operatorname{Im} G$ (relative) |
|---|---|---|
| Lebedev order 47 → 59 | 7·10⁻¹¹ | 6·10⁻¹¹ |
| $\alpha$ 0.4 → 0.3 | 2·10⁻¹⁵ | 6·10⁻¹⁰ |
| radial panels 0.25 → 0.125 | 5·10⁻¹⁶ | 7·10⁻¹¹ |
| 24 → 32 nodes per panel | 1·10⁻¹⁶ | 9·10⁻¹¹ |
| outer grid 48³ → 64³ | 5·10⁻¹⁰ | – ($G_\text{out}$ is real) |

With $\operatorname{Re} G \approx -5.86 \times 10^{-3}$, the dominant change
(outer grid) is $10^{-7}$ relative, and everything else is $\le 10^{-8}$:
well below the $10^{-6}$ target.

(A smaller ball, $S_1 = 0.08$ with a narrower ramp of 0.5, needs a finer
radial rule: with panels of 0.5 and 16 nodes it is off by up to $10^{-4}$ in
$\operatorname{Im} G$. The convergence check of §8 catches such cases.)

**Physical check: the $\sqrt W$ law.** $g/(A\sqrt W) - 1$, with $A$ from
(2.2):

| $W\ (\mathrm{rad/ps})^2$ | 10⁻⁴ | 10⁻³ | 10⁻² | 0.1 | 1 | 10 | 25 |
|---|---|---|---|---|---|---|---|
| $g/(A\sqrt W) - 1$ | 5·10⁻⁸ | −2·10⁻⁷ | −2.4·10⁻⁶ | −2.5·10⁻⁵ | −2.4·10⁻⁴ | −2.0·10⁻³ | −3.3·10⁻³ |

From $W = 10^{-2}$ up the deviation is linear in $W$
($\approx -2.4 \times 10^{-4}$ per $(\mathrm{rad/ps})^2$), which is the
physical dispersion correction. Below that it reaches the floor of the check
(a few $10^{-7}$ to $10^{-8}$). This agreement between two independent
computations (the contour integral and the long-wavelength formula (2.2)) is
the strongest evidence for $\operatorname{Im} G$.

**Values** (Si, for regression tests):

| $W\ (\mathrm{rad/ps})^2$ | $\operatorname{Re} G$ | $\operatorname{Im} G$ |
|---|---|---|
| 10⁻⁴ | −5.861303436·10⁻³ | −2.13006844·10⁻⁶ |
| 10⁻³ | −5.861301193·10⁻³ | −6.73586633·10⁻⁶ |
| 10⁻² | −5.861278771·10⁻³ | −2.13006320·10⁻⁵ |
| 0.1 | −5.861054667·10⁻³ | −6.73570106·10⁻⁵ |
| 1 | −5.858825219·10⁻³ | −2.12955042·10⁻⁴ |
| 10 | −5.837633060·10⁻³ | −6.72246693·10⁻⁴ |
| 25 | −5.806260239·10⁻³ | −1.06152138·10⁻³ |

## 7. Cost and how to reduce it

Recomputing every radial node for every $W$ costs about 17 s per $W$ value
on 20 cores (770 directions × ≈ 1800 nodes, a 6 × 6 linear solve per node).
The implementation shares the real-axis nodes across $W$: outside a $W$'s
window the nodes lie on the real axis at fixed positions, the same panels
for every $W$, so $D$ and its eigenvalues are computed once and reused for
all $W$. Only the window panels (≈ 4.4 units of $\tau$ out of ≈ 18, a
quarter of the nodes) are $W$-specific, and the cost falls to about 4 s per
$W$ (§12). $W$ values whose windows coincide (the window depends only on
$\sqrt W$) could also share their deformed panels.

A curve of 60 $W$ values takes a few minutes, and the outer grid adds
seconds (it is shared by all $W$).

## 8. Validation protocol for the example

The example runs these checks and reports them, so that the reference
certifies itself every time:

1. **Convergence.** Rerun with one parameter changed at a time (Lebedev
   order +12, $\alpha \to 0.3$, radial panels halved, outer grid
   64³ → 96³). Report the largest change in $\operatorname{Re} G$ (absolute)
   and $\operatorname{Im} G$ (relative), and fail loudly if either exceeds
   $10^{-7}$ relative.
2. **$\sqrt W$ law.** Report $g/(A\sqrt W) - 1$ at the lowest $W$ values,
   where it must be $\le 10^{-6}$.
3. **An independent route to the retarded limit**, at $W \approx 1$ when the
   example is run with `--eta-check` (about a minute more): evaluate (2.1) at
   $z = W + i\eta$ for several $\eta$ on the **real** radial axis (dense
   adaptive panels around the poles), and extrapolate $\eta \to 0$.
   $\operatorname{Re} G(W + i\eta) = \operatorname{Re} G(W) +
   \pi g'(W)\,\eta + O(\eta^2)$ is valid for $\eta \ll W$, because the
   branch point at $W = 0$ is the nearest singularity. This checks the
   contour deformation by a method that does not use it.
4. **Overlap with the tetrahedron reference** is not part of the example:
   the 64³ tetrahedron result is reliable only well above the range treated
   here, so at $W \le 25$ it would add little.

## 9. Generality

Nothing above is specific to Si:

- **Any non-polar crystal** with phonopy force constants: (4.1) is phonopy's
  own construction, and all geometric quantities ($V_\text{BZ}$, inradius,
  $c_\text{min}$, $c_\text{max}$, $A$) are computed from the structure and
  the force constants.
- **Requirements**, all checked at run time:
  - dynamical stability near Γ (the Christoffel matrix is positive definite
    in every direction);
  - the conditions (4.3), i.e. an inner ball that holds the poles for
    $W_\text{max}$ inside the zone's inradius. Crystals with very soft
    acoustic branches, or a larger $W_\text{max}$, need a smaller
    $W_\text{max}$ or a narrower ramp;
  - acoustic-sum-rule residuals small compared with the smallest $W$.
- **Polar crystals** are out of scope. The non-analytic dipole–dipole term
  makes $D$ itself direction-dependent at Γ, so (4.1) is not analytic there
  and the contour argument of §4.5 fails.

## 10. Libraries

| library | used for | license |
|---|---|---|
| NumPy | linear algebra, Gauss–Legendre nodes (`numpy.polynomial.legendre.leggauss`) | BSD-3-Clause |
| SciPy ≥ 1.15 | Lebedev rules (`scipy.integrate.lebedev_rule`) | BSD-3-Clause |
| phonopy | force constants, smallest vectors, masses, the Hermitian $D(\mathbf q)$ on the outer grid | BSD-3-Clause |

All are compatible with Apache-2.0. Adaptive quadrature packages (e.g.
`scipy.integrate.quad_vec`) are not needed: the composite rules above
converge well past the target, and the convergence check (§8) guards them.

## 11. What the example shows

`examples/phonopy_silicon_low_frequency_demo.py`:

- **The reference.** $G_\text{ref}(W)$ on a logarithmic $W$ grid from
  $10^{-4}$ to $25\ (\mathrm{rad/ps})^2$, with the checks of §8.
- **tres_serols.** The same settings as `examples/phonopy_silicon_demo.py`:
  Γ-centred grid, pairs with exact gradients, the acoustic model at Γ. It
  uses only grid data.
- **Plots, against $\omega$ on a logarithmic axis from 0.01 to 5 rad/ps:**
  - $\operatorname{Re} G(W) - \operatorname{Re} G_\text{ref}(W)$ (absolute)
    and relative;
  - $\operatorname{Im} G / \operatorname{Im} G_\text{ref} - 1$;
  - $\operatorname{Re} G$ and $-\operatorname{Im} G$ themselves, against the
    reference.

## 12. Results of the example (Si)

Reference (61 values of $\omega$ from 0.01 to 5 rad/ps, 236 s on 20 cores,
about 4 s per $W$ as estimated in §7):

| self-check | $\operatorname{Re} G$ (relative) | $\operatorname{Im} G$ (relative) |
|---|---|---|
| Lebedev order 47 → 59 | 1.2·10⁻⁸ | 8.7·10⁻¹¹ |
| $\alpha$ 0.4 → 0.3 | 2·10⁻¹⁴ | 8.4·10⁻¹¹ |
| radial panels 0.25 → 0.125 | 8·10⁻¹⁴ | 2.8·10⁻¹⁰ |
| radial nodes 24 → 32 | 6·10⁻¹⁴ | 2.6·10⁻¹¹ |
| outer grid 64³ → 96³ | 3.3·10⁻¹⁰ | 0 |
| $\eta \to 0$ extrapolation at $W = 0.91$ (`--eta-check`) | 5.0·10⁻⁹ | 7.3·10⁻⁷ |

The $\sqrt W$ law: $g/(A\sqrt W) - 1 = -1.6 \times 10^{-8}$ at
$\omega = 0.01$ rad/ps. The $\eta$ route is limited by its own extrapolation
($\operatorname{Im} G$), not by the reference.

TresSerols (`math/scripts/validation/lowfreq.py`, 31 values of $\omega$
from 0.01 to 5 rad/ps, Γ-centred grids, pairs with exact gradients, the
acoustic model over the 64 cubes around Γ, `gamma_acoustic_radius=2`):
the relative deviations from this reference at $\omega = 0.01$ rad/ps are

| grid | $\operatorname{Re} G$ | $\operatorname{Im} G$ |
|---|---|---|
| 12³ | −1.4·10⁻⁴ | 6.7·10⁻⁵ |
| 16³ | −6.1·10⁻⁵ | −7.8·10⁻⁶ |
| 24³ | −1.6·10⁻⁵ | −3.3·10⁻⁶ |

nearly constant up to a few rad/ps. On 24³, the first acoustic sheet
meets the interior of a model-box face at about 3.843 rad/ps, before
reaching a face edge. An older face quadrature split only at edge
crossings and missed the resulting closed contour. At
$\omega=4.064473885$ rad/ps its relative errors were −0.7156 % in
$\operatorname{Im}G$ and +0.09064 % in $\operatorname{Re}G$.
Including interior turning points and smoothing the face endpoints reduces
these to −0.1346 % and +0.000234 %, respectively, on the **same 24³ grid
and the same fitted model**. The corrected acoustic contribution agrees
with an independently refined integration of that polynomial. The
remaining total error includes the surrounding interpolants, their
quadrature, and their matching to the model; this test does not isolate
those contributions. The maximum absolute relative errors over the 31
frequencies are 0.135 % in $\operatorname{Im}G$ and 0.0279 % in
$\operatorname{Re}G$. No frequency-based fallback disables the model:
it is integrated throughout its fixed box, with regular interpolation
outside. See `acoustic_gamma_block.md`, §9, for the face rule and analytic
closed-contour regressions. The silicon models have no radial folds (every
sheet grows along every ray from Γ inside the box), so the fold treatment
of the same section leaves these numbers unchanged. To exercise this transition together with all
reference self-checks, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python examples/phonopy_silicon_low_frequency_demo.py --grid 24 --omega-points 31
```
The math book (`math/`, chapter 21) discusses these results.
