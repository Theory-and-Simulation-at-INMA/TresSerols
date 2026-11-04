# The three acoustic bands at Γ: integrating through their 3 × 3 block

*Validated on Si and graphite (§13); open problems in §14. Code:
`src/tres_serols/acoustic.py`,
`cpp/src/block3_quadrature.{hpp,cpp}` (block patches),
`cpp/src/gamma_quadrature.{hpp,cpp}` (the model's box around Γ),
examples: `examples/phonopy_silicon_demo.py`, `examples/phonopy_graphite_demo.py`,
hooked into the phonon driver (`tres_serols.phonon_dos` and `phonon_greens`,
`cpp/src/phonons.cpp`) through the argument `gamma_acoustic_radius`. Tests:
`tests/test_acoustic.py`.*

This note explains, from the ground up, how the Green's function of a
phonon system can be computed from **blocks** of the dynamical matrix instead
of from individual bands. It also explains why the cubes around Γ need the
3 × 3 block of the three acoustic bands, and exactly what the code does
there. The 2 × 2 case (band pairs that touch along lines) is described in
[change_of_basis.md](change_of_basis.md). It is summarized here as the
$M = 2$ instance of the same construction, so that this document can be read
on its own.

**Scope.** The treatment is applied **only** to the three acoustic bands,
and **only** in the cubes within a few grid spacings of Γ. Every other cube
and every other band is integrated as elsewhere in the package: per band,
or as a 2 × 2 pair where the phonon driver decides so. Nothing is
specific to a crystal structure. The only requirements are that the crystal
is dynamically stable near Γ (the three lowest bands are the acoustic ones
there) and non-polar (no LO–TO non-analyticity at Γ, see §12).

**Ground rules.** The treatment rests on these assumptions, and checks the
ones it can:

1. There are exactly three acoustic bands (sorted bands 0, 1, 2).
2. Each is asymptotically linear or quadratic at Γ. A quadratic branch (such
   as the flexural branch of a layered crystal) has zero group velocity at Γ.
   Which branches are quadratic is **not** declared: the model of §9 is
   free to find out.
3. All three vanish exactly at Γ. This is enforced: their values and
   gradients at the Γ node are set to 0 (`enforce_acoustic_zero`).
4. No acoustic band meets another band within the nodes the treatment reads.
   This is checked, and the calculation is rejected
   (`GammaIsolationError`) if it fails: the grid must then be refined (§10).
5. Input: all bands' values and gradients, the eigenvectors, and the
   acoustic 3 × 3 block of the velocity matrices. No velocity-matrix element
   between an acoustic and a non-acoustic band is used (for 2 × 2 pairs, only
   the pair's own 2 × 2 block).
6. Nothing reaches beyond the stencil of the tricubic $C^1$ fit itself: the
   model of §9 is fitted to the nodes within 2 steps of Γ (the stencil of
   the cubes that touch Γ), and no far-reaching fits are used.
7. The grid is the one provided. No local refinement and no evaluation off
   the grid: if the grid is too coarse for rule 4, the calculation is
   rejected and the user must supply a finer grid.

---

## 1. Notation

- $\mathbf u = (u, v, w) \in [0, 1)^3$ are reduced coordinates in the
  Brillouin zone. The grid has $N_a$ nodes along axis $a$
  ($N_a \times N_b \times N_c$; the three may differ), at
  $\mathbf u = (i/N_a, j/N_b, k/N_c) + \boldsymbol\delta$, where
  $\boldsymbol\delta$ (the `grid_offset`) is the shift of node (0, 0, 0).
  Cube $(i, j, k)$ spans nodes $i, i+1$ etc. and has sides $h_a = 1/N_a$;
  its volume is $1/(N_a N_b N_c)$.
- $D(\mathbf u)$ is the $n \times n$ Hermitian dynamical matrix
  (mass-weighted, $n = 3 \times$ the number of atoms). Its eigenvalues
  $W_1 \le \dots \le W_n$ are the **squared** frequencies, $W = \omega^2$,
  and $e_n(\mathbf u)$ are its orthonormal eigenvectors. Bands are always
  sorted by value, as supplied by any diagonalization routine.
- Integrals $\int d^3u$ run over the zone, which has volume 1 in reduced
  coordinates. In the package's "natural units" each band therefore holds
  exactly one state.
- $W$ is the real variable of the Green's function; $z = W + i0^+$ denotes
  the retarded limit.

## 2. The Green's function in the eigenbasis

The lattice Green's function (retarded, in the variable $W = \omega^2$) is
the resolvent of the dynamical matrix:

$$
G(\mathbf u, z) = (z - D(\mathbf u))^{-1}
= \sum_n \frac{e_n(\mathbf u)\, e_n(\mathbf u)^\dagger}{z - W_n(\mathbf u)}.
\qquad \text{(2.1)}
$$

The second form is the spectral decomposition. It says that the resolvent
is a sum of **per-band** terms, each weighted by the band's projector
$e_n e_n^\dagger$. The package computes the **trace**, integrated over the
zone:

$$
G(W) = \int \operatorname{Tr} G(\mathbf u, W + i0)\, d^3u
= \sum_n \int \frac{d^3u}{W + i0 - W_n(\mathbf u)}.
\qquad \text{(2.2)}
$$

Using $1/(x + i0) = \operatorname{P.V.}(1/x) - i\pi\,\delta(x)$, this splits
into

$$
\operatorname{Re} G(W) = \sum_n \operatorname{P.V.} \int
\frac{d^3u}{W - W_n(\mathbf u)}, \qquad \text{(2.3)}
$$

$$
\operatorname{Im} G(W) = -\pi g(W), \qquad
g(W) = \sum_n \int \delta(W - W_n(\mathbf u))\, d^3u,
\qquad \text{(2.4)}
$$

together with the cumulative count
$N(W) = \sum_n \int \theta(W - W_n(\mathbf u))\, d^3u$, whose derivative is
$g$. Equations (2.3)–(2.4) are what the per-band path computes. It fits a
tricubic Hermite patch to each $W_n$ in each cube and integrates the
patches. The element-resolved version (a site-projected $G_{ab}$) differs
only by the numerators $(e_n e_n^\dagger)_{ab}$; see §11.

### Why the per-band form fails at some places

Every term of (2.1) is built from one eigenvalue and one eigenvector. The
**sum** over all bands, $G(\mathbf u, z) = (z - D)^{-1}$, is an analytic
function of $\mathbf u$ (for $z$ off the real axis), because
$D(\mathbf u)$ is. The **individual terms** are not, because diagonalization
introduces non-smoothness wherever bands meet:

1. **Crossings of sorted bands.** Two bands of different symmetry cross, and
   sorting by value swaps their labels, which puts a kink in each sorted band.
2. **Cones.** Two bands touch along a line or surface; in Si, the two
   transverse acoustic (TA) bands along Γ–X and Γ–L are an example. Near such
   a set the splitting grows linearly with distance, so the lower band has a
   Λ-shaped kink and the upper a V-shaped one. No relabelling removes it.
3. **The Γ point for the acoustic bands.** At Γ all three acoustic bands
   vanish ($W = 0$) because of the acoustic sum rule (a uniform translation
   of the crystal costs no energy). Near Γ each behaves as
   $W_n(\mathbf k) \approx c_n(\hat{\mathbf k})^2 \lvert\mathbf k\rvert^2$,
   where $c_n(\hat{\mathbf k})$ is the sound velocity in direction
   $\hat{\mathbf k}$. That function is continuous but **not
   differentiable** at $\mathbf k = 0$: its value along a ray depends on the
   ray's direction. The eigenvectors are equally direction-dependent. The
   transverse pair's subspace is the plane perpendicular to
   $\hat{\mathbf k}$ (for an isotropic medium; in general the plane of the two
   "quasi-transverse" polarizations), which takes every orientation within
   any neighbourhood of Γ.

A tricubic patch is a smooth polynomial, so it cannot represent any of
these. Its error near the defect is $O(h)$ (or $O(h^2)$ relative to
$W \sim k^2$ at Γ) instead of $O(h^4)$, and the error does not converge in a
useful way. In Si at $N = 12$, without the treatment of this note, the DOS
below about 1.5 THz is no better with the 2 × 2 pairs than per band: the
isosurfaces there lie in the cubes around Γ, where the TA pair's 2 × 2
block is not smooth either (case 3), so those cubes are integrated per
band.

## 3. From bands to blocks: the general identity

Let $B$ be a **group of $M$ bands** (for example the two TA bands, or all
three acoustic bands) that is separated from all the other bands in some
region. The bands inside $B$ may touch each other; only the gap to bands
outside $B$ must stay open. Define

- the **spectral projector**
  $\Pi_B(\mathbf u) = \sum_{n \in B} e_n e_n^\dagger$. It depends only on the
  $M$-dimensional **subspace** spanned by the group, not on how a
  diagonalization routine splits that subspace into individual eigenvectors.
  By analytic perturbation theory (Kato), $\Pi_B$ is an analytic function of
  $\mathbf u$ wherever the group is separated from the rest, **even where the
  group's own bands are degenerate**;
- a **frame** $F(\mathbf u)$: an $n \times M$ matrix whose orthonormal
  columns span the subspace (so $F F^\dagger = \Pi_B$,
  $F^\dagger F = \mathbf 1$), chosen to vary smoothly (§7.1);
- the **effective block** $H_B(\mathbf u) = F^\dagger D F$, an $M \times M$
  Hermitian matrix whose eigenvalues are exactly the group's bands
  $\{W_n : n \in B\}$.

Everything in (2.2) restricted to the group can now be written with $H_B$
alone. Since the eigenvalues of $H_B$ are the $W_n$ ($n \in B$),

$$
\sum_{n \in B} \frac{1}{z - W_n} = \operatorname{Tr} (z - H_B)^{-1}.
\qquad \text{(3.1)}
$$

For any square matrix $A$,
$\operatorname{Tr} A^{-1} = \operatorname{Tr} \operatorname{adj}(A) / \det A$.
Writing

$$
P(\mathbf u, W) = \det(W - H_B(\mathbf u))
= \prod_{n \in B} (W - W_n(\mathbf u))
\qquad \text{(3.2)}
$$

(the **characteristic polynomial** of the block, of degree $M$ in $W$), the
trace of the resolvent is its logarithmic derivative:

$$
\operatorname{Tr} (W - H_B)^{-1} = \partial_W \ln P = \frac{P_W}{P},
\qquad P_W \equiv \frac{\partial P}{\partial W}.
\qquad \text{(3.3)}
$$

Both $P$ and $P_W$ are **polynomials in the matrix elements of $H_B$**, so
they are as smooth as $H_B$ itself. The square roots and case distinctions
of diagonalization never appear. The group's contributions to (2.3)–(2.4)
become

$$
\operatorname{Re} G_B(W) = \operatorname{P.V.} \int
\frac{P_W(\mathbf u, W)}{P(\mathbf u, W)}\, d^3u,
\qquad \text{(3.4)}
$$

$$
g_B(W) = \int \delta(P(\mathbf u, W))\, \lvert P_W(\mathbf u, W)\rvert\, d^3u,
\qquad \text{(3.5)}
$$

$$
N_B(W) = \int \#\{n \in B : W_n(\mathbf u) < W\}\, d^3u.
\qquad \text{(3.6)}
$$

*Why (3.5) holds.* At fixed $\mathbf u$, $P(W) = \prod (W - W_n)$ vanishes
at each $W_n$, with slope $P_W(W_n) = \prod_{m \ne n} (W_n - W_m)$. For a
function $f(\mathbf u)$ with simple zeros,
$\delta(f) = \sum \delta(\mathbf u - \mathbf u_0)/\lvert\nabla f\rvert$ on the
zero set. Applying this to $P(\cdot, W)$ and to $W - W_n(\cdot)$ on the same
surface gives $\delta(P)\, \lvert P_W\rvert = \sum_{n \in B} \delta(W -
W_n)$. Where two of the group's bands are equal at the same point both sides
are singular, but that set has measure zero.

*Why (3.6) can be evaluated without the bands.* How many roots of $P(W + x)$
(as a polynomial in $x$) are positive is the number of the group's bands
**above** $W$. See §5.3 for how that is counted from $P$ and its
$W$-derivatives.

The **matrix-valued** version (for site-projected Green's functions) is

$$
\sum_{n \in B} \frac{e_n e_n^\dagger}{z - W_n}
= F (z - H_B)^{-1} F^\dagger
= \frac{F \operatorname{adj}(z - H_B)\, F^\dagger}{P},
\qquad \text{(3.7)}
$$

whose numerator $F \operatorname{adj}(z - H_B)\, F^\dagger$ is smooth
wherever $F$ and $H_B$ are. The per-band numerators $e_n e_n^\dagger$ are
not.

**The whole idea in one sentence:** diagonalizing the block is what creates
the non-smoothness, so the block is interpolated instead and never
diagonalized; every integral is rewritten through its characteristic
polynomial.

## 4. The 2 × 2 case (band pairs), for reference

For $M = 2$, write
$H_B = \frac{S}{2}\,\mathbf 1 + \frac12\,\mathbf v \cdot \boldsymbol\sigma$
(Pauli matrices), with $S = \operatorname{Tr} H_B$ and
$\mathbf v = (2 \operatorname{Re} h_{12}, -2 \operatorname{Im} h_{12},
h_{11} - h_{22})$. Then

$$
P = W^2 - S W + \frac{S^2 - \lvert\mathbf v\rvert^2}{4}, \qquad
P_W = 2W - S,
$$

and the bands are $(S \mp \lvert\mathbf v\rvert)/2$: they touch where
$\mathbf v = 0$. Along a line in a cube, $S$ and each $v_c$ are cubics
(tricubic patches), so $P$ has degree 6. This is the pair path
(`tres_serols.pairs`, `pair_quadrature.cpp`). It integrates the TA pair of Si
through its cones along Γ–X and Γ–L, which removes most of the error above
2 THz. It cannot be used in the cubes around Γ: there the TA pair's
subspace, and with it the pair's frame and block, is direction-dependent
(case 3 of §2). The guard in `pair_patches` detects this and sends those
cubes back to the per-band path.

## 5. The 3 × 3 case

### 5.1 Components and invariants

A Hermitian 3 × 3 block has nine real components. The code stores them in
this order (`hermitian3_components`, `BLOCK3_COMPONENTS`):

| index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| component | $H_{11}$ | $H_{22}$ | $H_{33}$ | $\operatorname{Re} H_{12}$ | $\operatorname{Im} H_{12}$ | $\operatorname{Re} H_{13}$ | $\operatorname{Im} H_{13}$ | $\operatorname{Re} H_{23}$ | $\operatorname{Im} H_{23}$ |

Its characteristic polynomial is

$$
P(W) = \det(W - H) = W^3 - c_1 W^2 + c_2 W - c_3,
\qquad \text{(5.1)}
$$

with the three **invariants**, each a polynomial in the components:

$$
\begin{aligned}
c_1 &= \operatorname{Tr} H = H_{11} + H_{22} + H_{33}, \\
c_2 &= \text{sum of the principal } 2 \times 2 \text{ minors} \\
&= H_{11} H_{22} + H_{11} H_{33} + H_{22} H_{33}
- \lvert H_{12}\rvert^2 - \lvert H_{13}\rvert^2 - \lvert H_{23}\rvert^2, \\
c_3 &= \det H \\
&= H_{11} H_{22} H_{33} + 2 \operatorname{Re}(H_{12} H_{23} H_{13}^*)
- H_{11} \lvert H_{23}\rvert^2 - H_{22} \lvert H_{13}\rvert^2
- H_{33} \lvert H_{12}\rvert^2,
\end{aligned}
$$

$$
\operatorname{Re}(H_{12} H_{23} H_{13}^*)
= (x_1 x_3 - y_1 y_3)\, x_2 + (x_1 y_3 + y_1 x_3)\, y_2,
$$

where $H_{12} = x_1 + i y_1$, $H_{13} = x_2 + i y_2$, $H_{23} = x_3 + i y_3$.
The $W$-derivatives needed are

$$
P_W = 3W^2 - 2 c_1 W + c_2, \qquad \text{(5.2)}
$$

$$
\tfrac12 P_{WW} = 3W - c_1. \qquad \text{(5.3)}
$$

### 5.2 Degrees along a line

In each cube every component is a tricubic polynomial in the cube-local
coordinates $(x, y, z) \in [0, 1]^3$. Along a line parallel to a coordinate
axis, parametrized by $t \in [0, 1]$, each component is therefore a **cubic
in $t$**:

| quantity | degree in $t$ |
|---|---|
| components, $c_1$, $P_{WW}/2$ | 3 |
| $c_2$, $P_W$ | 6 |
| $c_3$, $P$ | 9 |

(For the pair: $S$ cubic, $\lvert\mathbf v\rvert^2$ and $P$ degree 6.)

### 5.3 The three line integrals

For fixed $W$ and a line through a leaf (§8), with $P(t)$ and $P_W(t)$ as
above:

**$\operatorname{Re} G$.** Let $\{z_r\}$ be the complex roots of $P(t)$
(degree 9, found with the Aberth–Ehrlich method, warm-started from the
neighbouring line's roots; `poly_roots.cpp`). For simple roots,

$$
\frac{P_W(t)}{P(t)} = \sum_r \frac{\rho_r}{t - z_r}, \qquad
\rho_r = \frac{P_W(z_r)}{P'(z_r)},
\qquad \text{(5.4)}
$$

where $P' = \partial P/\partial t$. The principal-value integral over
$[0, 1]$ is then closed-form:

$$
\operatorname{P.V.} \int_0^1 \frac{P_W}{P}\, dt
= \operatorname{Re} \sum_r \rho_r \ln \frac{z_r - 1}{z_r}.
\qquad \text{(5.5)}
$$

If the effective degree of $P$ drops to 6 or less (vanishing leading
coefficients), the polynomial part of $P_W/P$ is divided out first and
integrated exactly. This is the same algorithm as the pair path's degree-6
formula and the per-band path's Cardano formula.

**DOS.** Over the real roots $t_r \in [0, 1]$ of $P$:

$$
\int_0^1 \delta(P)\, \lvert P_W\rvert\, dt
= \sum_r \frac{\lvert P_W(t_r)\rvert}{\lvert P'(t_r)\rvert},
\qquad \text{(5.6)}
$$

which equals $\sum_\text{bands, crossings} 1/\lvert dW_n/dt\rvert$, the
surface-integral form of $\int \delta(W - W_n)\, dt$.

**$N$.** The real roots split $[0, 1]$ into intervals. On each interval the
number of bands below $W$ is constant, and it is evaluated at the midpoint
without computing any band. By Taylor expansion,

$$
P(W + x) = x^3 + \tfrac12 P_{WW}\, x^2 + P_W\, x + P,
\qquad \text{(5.7)}
$$

whose roots are $x = W_n - W$. All of them are real, because $H$ is
Hermitian. For a polynomial with only real roots, **Descartes' rule of signs
is exact**: the number of sign changes in the coefficient sequence
$(1, P_{WW}/2, P_W, P)$, ignoring zeros, equals the number of positive roots,
i.e. the number of bands above $W$. So

$$
\#\{\text{bands below } W\}
= 3 - \operatorname{signchanges}(1,\ 3W - c_1,\ P_W,\ P).
\qquad \text{(5.8)}
$$

(For $M = 2$ this reduces to the pair path's sign table: $P < 0 \to 1$ band
below; $P > 0$ and $2W - S > 0 \to 2$; $P > 0$ and $2W - S < 0 \to 0$.)

All three line integrals are multiplied by the line's length in the cube and
by the transverse quadrature weight (§8).

## 6. Why the acoustic block is smooth at Γ, and what interpolating it buys

**The acoustic subspace.** At Γ, $D(0)$ has a three-dimensional null space:
the uniform translations,
$e \propto (\sqrt{m_a}\, \hat{\mathbf x})_\text{atoms}$ for each Cartesian
direction $\hat{\mathbf x}$. Every other eigenvalue (optical) is strictly
positive in a dynamically stable crystal. The three acoustic bands therefore
form a group $B = \{0, 1, 2\}$ that is separated from the rest in a
neighbourhood of Γ. Its projector $\Pi_A(\mathbf k)$ is analytic there (§3),
even though the three bands meet at $\mathbf k = 0$ and the TA pair meets
along lines through Γ.

**The acoustic block near Γ.** $D(\mathbf k)$ is an analytic, even function
of $\mathbf k$ at a non-polar crystal's Γ (time reversal:
$D(-\mathbf k) = D(\mathbf k)^*$). Perturbation theory in $\mathbf k$ gives
the long-wavelength form

$$
H_A(\mathbf k) = F^\dagger D F
= \Gamma(\mathbf k) + O(\lvert\mathbf k\rvert^4), \qquad
\Gamma_{ij}(\mathbf k) = \sum_{ab} \tilde C_{iajb}\, k_a k_b,
\qquad \text{(6.1)}
$$

where $\Gamma$ is the **Christoffel matrix**. It is a homogeneous quadratic
form in $\mathbf k$, and its tensor $\tilde C$ contains the elastic constants
divided by the density, with internal-strain relaxation included
(second-order coupling through the optical modes). What matters here:

- Every entry of $H_A$ is a **smooth** function, to leading order a
  quadratic polynomial in $\mathbf k$. A tricubic Hermite patch represents
  quadratics exactly, so the interpolation error in the cubes around Γ is
  set by the quartic and higher terms: $O(h^4)$ absolute. Since $W$ itself
  is $O(h^2)$ there, the relative error is $O(h^2)$, and it converges.
- By contrast, each band
  $c_n(\hat{\mathbf k})^2 \lvert\mathbf k\rvert^2$ and the TA pair's block
  depend on $\hat{\mathbf k}$. Their patches do not converge in the cubes
  that touch Γ.

Measured on a two-atom test crystal (CsCl-type spring model,
`tests/fixtures.py`), with the relative RMS error of the three acoustic bands
at random points of the 8 cubes around Γ, and exact gradients (§7):

| $N$ | 3 × 3 block | per band |
|---|---|---|
| 6 | 9.4e-3 | 1.9e-2 |
| 12 | 1.6e-3 | 7.5e-3 |
| 24 | 4.2e-4 | 6.0e-3 |

The block converges as $h^2$ (relative); the per-band patches stall.

**Why only at Γ.** Away from Γ the acoustic group is not separated from the
optical bands everywhere: in Si, LA meets LO at X. There the 3 × 3 block
would itself be discontinuous. Away from Γ the other treatments (per band,
and 2 × 2 blocks along the TA degeneracy lines) are adequate. The problem is
local to Γ, and so is its remedy.

## 7. What is interpolated, from grid data only

Input: the bands $W$ and gradients $\nabla W$ at the grid nodes (as for the
per-band path), plus the **eigenvectors** $U$ at the nodes, and the acoustic
3 × 3 block of the **velocity matrices**
$V_\alpha = U^\dagger (\partial D/\partial u_\alpha)\, U$ for the block's
gradients (rule 5). Nothing is evaluated off the grid.

### 7.1 One frame per cube (Löwdin)

No single frame works over a whole neighbourhood of Γ. Each cube is
integrated independently, and every integral depends on the block only
through frame-invariant quantities ($P$ and $P_W$ are unchanged by
$H \to R^\dagger H R$ for a constant unitary $R$). So each cube gets its own
frame. For cube $(i, j, k)$, with $T = U_A(i, j, k)$ (the acoustic
eigenvectors at its first corner, $n \times 3$), at every node $m$ of the
cube's stencil

$$
M(m) = U_A(m)^\dagger T, \qquad
Q(m) = X Y^\dagger \ \text{ where } M = X \Sigma Y^\dagger \text{ (SVD)},
$$

$$
F(m) = U_A(m)\, Q(m), \qquad
H_A(m) = F^\dagger D F = Q^\dagger \operatorname{diag}(W_0, W_1, W_2)\, Q.
\qquad \text{(7.1)}
$$

$F(m)$ is the orthonormal basis of the acoustic subspace at $m$ **closest to
$T$**. It does not depend on how $U(m)$ splits degenerate bands (for example
at Γ, or along the TA degeneracy lines): replacing $U_A$ by $U_A \Phi$
($\Phi$ unitary) changes $M \to \Phi^\dagger M$ and $Q \to \Phi^\dagger Q$,
so $F = U_A Q$ is unchanged. It is well-defined while
$\sigma_\text{min}(M) > 0$. The eigenvectors must be in a **periodic gauge**
(the subspaces at $\mathbf u$ and $\mathbf u + \mathbf G$ equal), because a
stencil may wrap around the cell. `pairs.remove_position_phases` converts
from the atomic-position phase convention used by phonopy.

### 7.2 Hermite data for each of the nine components

A tricubic Hermite patch needs, at the cube's 8 corners: the value, the
three first derivatives, the three second mixed derivatives and the third
mixed derivative. For each component of $H_A$:

- **Values**: from (7.1) at the corner nodes.
- **First derivatives**, either
  - **from the velocity matrices** (the default). Differentiating
    $H_A = F^\dagger D F$ with $D F = F H_A$ gives

    $$
    \partial_\alpha H_A = F^\dagger (\partial_\alpha D)\, F
    + [H_A, A_\alpha], \qquad A_\alpha = F^\dagger \partial_\alpha F,
    \qquad \text{(7.2)}
    $$

    where $F^\dagger (\partial_\alpha D)\, F = Q^\dagger V_{\alpha,AA}\, Q$,
    with $V_{\alpha,AA}$ the 3 × 3 acoustic block of $V_\alpha$. The frame's
    rotation $A_\alpha$ (anti-Hermitian) is the only piece that would need
    matrix elements between acoustic and optical bands if it were computed
    analytically. Rule 5 excludes those, so it is taken from
    **second-order differences of the frames** $F$ at the stencil's own
    nodes: central differences inside, three-point one-sided differences at
    the stencil's ends, then the anti-Hermitian part of
    $F^\dagger \partial_\alpha F$. Nothing outside the stencil (nodes
    $-1, \dots, 2$ per axis, $4^3$ nodes) is read. When the acoustic subspace
    does not turn (for example in a one-atom crystal, where it is the whole
    space) $A_\alpha$ drops out of (7.2) and the gradient is exact; otherwise
    its error is $O(h^2)$ in the subspace's rotation, which the tests measure
    on the CsCl model (`test_block_gradient_on_a_turning_subspace`);
  - or by **finite differences**: fourth-order central differences of the
    component over the grid, in the cube's frame (nodes $-3, \dots, 4$ per
    axis; `fd_order=2` uses $-2, \dots, 3$).
- **Mixed derivatives**: second-order central differences of the first
  derivatives, symmetrized, exactly as in the per-band path.

The 64 Hermite data per component are mapped to the 64 power-basis
coefficients with the same 64 × 64 inverse Hermite matrix as the per-band
path. The trace $c_1$ is interpolated from exactly the same data as the sum
of the three per-band patches (the diagonal of $Q^\dagger \Lambda Q$ sums to
$W_0 + W_1 + W_2$, and so do the gradients), so the block and the per-band
patches share the same trace error; they differ in the traceless part.

## 8. Integrating a cube

The structure is the same as the pair path.

1. **Leaves and certification.** The cube is split into leaves by octant
   bisection. A leaf is *certified* along axis $a$ when all three sheets are
   **strictly monotone** along $a$ throughout the leaf. Then every line
   parallel to $a$ meets each sheet at most once, and the transverse
   integrand is smooth between the breakpoints of step 3. A sufficient
   condition is that $\partial_a H$ is **definite** on the leaf. By
   Hellmann–Feynman, $\partial_a W_n = e_n^\dagger (\partial_a H)\, e_n$,
   which lies between the smallest and largest eigenvalue of
   $\partial_a H$, so a definite $\partial_a H$ forces every
   $\partial_a W_n$ to have one sign. By Sylvester's criterion
   $\partial_a H$ is positive definite iff its leading principal minors
   $m_1, m_2, m_3$ are all $> 0$, and negative definite iff $-m_1 > 0$,
   $m_2 > 0$, $-m_3 > 0$. Each minor is a polynomial on the leaf ($m_3$ has
   degree up to 9 per axis). Positivity is proved by the sign of its
   Bernstein coefficients on the leaf. For $M = 2$ this is the pair path's
   $R_a = (\partial_a S)^2 - \lvert\partial_a \mathbf v\rvert^2 > 0$ test.
2. **Uncertified leaves.** If no axis is certified, the leaf is bisected,
   down to `acoustic_max_depth` (default 2). Leaves still uncertified there
   keep the best-scoring axis and are integrated with the **same exact line
   integrals**; they only lose the guarantee that the transverse integrand
   has no folds. Near Γ this is common: $\partial_a H \to 0$ at Γ, so leaves
   touching Γ can never be certified. The fraction is reported in
   `result.stats[(0, 1, 2)]["uncertified_fraction"]`.
3. **Reduction to lines.** On a leaf with axis $a$, the other two
   coordinates are integrated with 6-point Gauss–Legendre rules. They are
   split exactly where the integrand's structure changes: the **inner**
   transverse direction at the roots of $P$ on the two faces perpendicular to
   $a$, and the **outer** direction at the roots of $P$ on the four
   face/inner-edge lines. All of these are degree-9 polynomials along a line.
   At each transverse node the integral along $a$ is done in closed form
   (§5.3).
4. **Scaling.** Cube-local volumes are multiplied by $h^3$ (and by the
   user's `volume_prefactor`); $\operatorname{Im} G = -\pi g$.

## 9. The cubes touching Γ: one polynomial model, radial quadrature

The block patches of §7–§8 converge in the cubes around Γ, but slowly in the
8 cubes that **touch** Γ. There the relative error of $W$ is $O(h^2)$ at
best, the leaves touching Γ can never be certified ($\partial_a H \to 0$ at
Γ), and a quadratic branch (rule 2: $W \sim k^4$ along some or all
directions) makes every patch's error comparable to $W$ itself at the lowest
frequencies. These 8 cubes are therefore treated differently.

**The model.** One fixed frame $T_0 = U_A(\Gamma)$ (the acoustic eigenvectors
at the Γ node) serves all 8 cubes. At every node within `GAMMA_BOX` = 2 steps
of Γ ($\lVert\mathbf x\rVert_\infty \le 2$ in grid-index offsets
$\mathbf x$ from Γ: exactly the $C^1$ stencil the tricubic patches of those
cubes would read, nothing beyond it), the block
$H(\mathbf x) = F^\dagger D F$ in the frame $F$ closest to $T_0$ (7.1) and
its gradient (7.2) are computed from the grid data. Each of the nine
components is then modelled as a polynomial in $\mathbf x$,

$$
H_c(\mathbf x) = \sum_{2 \le i+j+k \le 8} a_{c,ijk}\, x^i y^j z^k,
\qquad \text{(9.1)}
$$

with **no constant or linear terms**: all three bands vanish at Γ (rule 3)
and $D$ is even in $\mathbf k$, so $H$ starts at second order. Linear
branches appear as the quadratic part, quadratic branches as a quadratic form
that vanishes along the branch's polarization, completed by the quartic
terms; nothing is declared. The coefficients are fitted by linear least
squares to the values (weighted $1/\lvert\mathbf x\rvert^2$) and the three
gradient components (weighted $1/\lvert\mathbf x\rvert$) at the 124 nodes
around Γ, which asks for a uniform **relative** accuracy.
`GammaModel.residual` reports the relative RMS misfit of the values. On Si
at 12³ it is $2 \times 10^{-4}$, with a median eigenvalue error of
$9 \times 10^{-5}$ and a maximum of $1.5 \times 10^{-3}$ (relative) at random
points of the 8 cubes. Using a wider box (3 steps) was worse: the model then
has to follow the bands where they start to bend towards the optical ones.

**Radial (pyramid) coordinates.** Each cube touching Γ (octant
$\boldsymbol\sigma \in \{\pm 1\}^3$) is split into three pyramids with apex
at Γ, one per far face $x_a = \sigma_a$. Points are
$\mathbf x = \rho\, \boldsymbol\sigma \odot (1, s, t)$ ($a$ first, then the
other two axes), with $\rho, s, t \in [0, 1]$ and Jacobian $\rho^2$ (in index
units; one cube = 1). Along a ray (fixed $s$, $t$) every component of (9.1)
is a polynomial in $\rho$, so

$$
P(\rho, W) = \det(W - H(\rho)), \qquad \text{of degree } 3 \times 8 = 24
\text{ in } \rho,
$$

and the three integrals of §5.3 become one-dimensional again, with the
Jacobian folded into the numerator, $N(\rho) = \rho^2 P_W(\rho)$:

- **Radial panels.** $[0, 1]$ in $\rho$ is cut into log-spaced panels
  $[2^{-24}, 2^{-23}, \dots, 1/2, 1]$ plus $[0, 2^{-24}]$, so isosurfaces of
  any size, down to $\rho \sim 10^{-7}$ ($W \sim 10^{-14}$ of the cube's
  range for linear bands), are resolved with the same relative accuracy.
- **$\operatorname{Re} G$.** On each panel (rescaled to $t \in [0, 1]$) the
  roots of $P$ within distance 1 of the panel are integrated in closed form,
  $r_i \ln((z_i - 1)/z_i)$, with residues $r_i = N(z_i)/P'(z_i)$ evaluated in
  product form, $P'(z_i) = \text{lead} \cdot \prod_{j \ne i} (z_i - z_j)$.
  The remainder, $N/P$ minus those pole terms, is smooth on the panel and is
  integrated with 16-point Gauss–Legendre. No polynomial division is done:
  trimmed leading coefficients can push a root far away and make the
  quotient ill conditioned. At $W = 0$ exactly the apex is a root of $P$ of
  high multiplicity (every entry starts at $\rho^2$): the common power of $t$
  is divided out of $N/P$ first. If $N$ vanishes to lower order than $P$ (a
  branch quadratic in **every** direction), the integral diverges and
  $\operatorname{Re} G(0) = -\infty$, which is the correct limit
  ($g \propto W^{-1/4}$ there).
- **DOS** from the real roots in each panel,
  $\sum \lvert N(\rho_r)\rvert / \lvert P'(\rho_r)\rvert$ (§5.3).
- **$N$** from the Descartes count (5.8) at the midpoints between real roots,
  weighted by $\int \rho^2\, d\rho$ over each interval.
- **Across rays**, $(s,t)\in[0,1]^2$ is split at the base-face edge
  crossings **and interior turning points** of the isosurface. Edge roots
  alone are insufficient: a closed contour can appear inside a face before
  touching any of its edges. For a simple eigenvalue sheet $\lambda_b(s,t)$,
  its outer-coordinate turning points satisfy
  $$\lambda_b(s,t)=W,\qquad \partial_t\lambda_b(s,t)=0,$$
  equivalently $P=P_t=0$ when $P_W\ne0$. The implementation finds the inner
  stationary points using the eigenvalue slopes
  $u_b^\dagger(\partial_tH)u_b$ of the Hermitian face restriction. It traces
  their stationary-value families once, independently of $W$, refining
  sampled extrema and changes in the number of stationary points; each
  queried $W$ then supplies outer breakpoints by bisection. This shares the
  scalar engine's `TurningCurves` helper (`cpp/src/turning_curves.hpp`).
  This is numerical tracing, not a rigorous certificate that every possible
  stationary family of an arbitrary high-degree model has been found.
- **Face endpoints.** At each outer node, the inner intervals are split at
  the roots of $P(s,t,W)$ and, on an outer-split face, at inner stationary
  points too. The latter resolve the sharp but finite principal-value
  peaks just outside a closed contour. Cut intervals use 16-point
  Gauss–Legendre after $x=a+(b-a)\xi^2(3-2\xi)$, including its Jacobian,
  to regularize square-root and logarithmic endpoints. Intervals without
  these splits retain the six-point rule; completely uncut pyramids retain
  their cached 6 × 6 rays. Total scans and projected moments use exactly
  the same face construction, with no change to the public API.
- **Radial folds.** The rays assume nothing about how a sheet varies along
  them, but the face rule does: where a sheet is stationary along a ray
  inside the box, $\partial_\rho\lambda_b = 0$, the ray is tangent to the
  isosurface, two radial roots of $P$ merge, and on the face the curve of
  such rays at energy $W$ (a *fold curve*, $F_b(s,t) = W$ for the radial
  stationary value $F_b$) separates rays with two more roots from rays
  without them. The face integrand diverges there as the inverse square
  root of the distance to the curve, so the fold curves split the face
  quadrature like the cut curves. Near Γ the sheets grow along every ray
  and have no folds; they appear where the box reaches far enough for a
  sheet to bend back (a degree-8 model on a 6³ grid, whose box spans a
  third of the zone; none of the 12³ phonopy models has any). For each
  pyramid whose sheets are not monotonic along some ray, the radial
  stationary points are computed once on a 24 × 24 grid of rays over the
  face, with their values and their derivatives across the face (at a
  stationary point $\partial_s F_b = u_b^\dagger(\partial_s H)u_b$ at fixed
  $\rho$, and likewise along $t$). In each grid cell whose corners carry the
  same stationary points, each branch $F_b$ is interpolated by the $C^1$
  bicubic Hermite patch of those data. At each $W$:
  - **inner breakpoints** at each outer node: the patch on the node's line
    is a cubic in $t$; its roots start a Newton iteration on
    $P = \partial_\rho P = 0$ in $(\rho, t)$, so the fold points are exact
    (they must be: the integrand diverges there). Cells where a branch is
    born, dies or leaves through $\rho = 1$, or only grazes $W$, are
    searched exactly from $P$ instead (changes of the number of radial
    roots between the cut points, located by bisection and Newton);
  - **outer breakpoints** where the number of fold points per line changes
    (a fold curve turning back along $t$, crossing the edges $t = 0, 1$ or
    meeting a cut curve), from the patches, bisected to $10^{-12}$. The
    outer integrand only has a power-3/2 kink there, so the patches'
    accuracy suffices.

  On the CsCl reference case's model (6³, degree 8), whose sheets have
  radial stationary values between $W = 2.016$ and $2.316$, the model's
  $g$ was off by up to 26 % of its maximum in that window (and $N$ by much
  less: its integrand is continuous across a fold); against an
  independent integral of the same polynomial (its eigenvalues and
  Hellmann–Feynman gradients on 129³ nodes over the box, through the
  per-band engine) the error is now below $2 \times 10^{-4}$, the
  reference's own uncertainty being about $5 \times 10^{-5}$, and the
  integrator's $g$ agrees with the derivative of its own $N$. The cost is
  incurred only by energies inside a pyramid's fold window: 1.7 times the
  model integral's time over that window on CsCl, nothing measurable on
  models without folds. Regression: `test_radial_folds_g_is_the_derivative_of_n`
  in `tests/test_acoustic.py`.

**Analytic regression.** The quadratic model
$H=\operatorname{diag}(1,2,4)q$, with
$q=x^2+y^2+z^2-(xy+xz+yz)/2$, provides a check independent of phonopy.
For $5/6<W<15/16$ its first ellipsoid clips six disjoint face caps in
$[-1,1]^3$ without reaching an edge. Writing $\alpha=5/6$,
$\beta=15/16$, and $\det Q=25/32$, the volume and DOS of this sheet are
$$V(W)=\frac{4\pi W^{3/2}}{3\sqrt{\det Q}}
 -\frac{6\pi}{\sqrt\beta}
 \left[\frac{2W^{3/2}}{3\sqrt\alpha}-W+\frac\alpha3\right],$$
$$g(W)=\frac{2\pi\sqrt W}{\sqrt{\det Q}}
 -\frac{6\pi}{\sqrt\beta}\left[\sqrt{W/\alpha}-1\right].$$
Below $\alpha$ the cap terms vanish; sheet $\mu q$ contributes
$V(W/\mu)$ and $g(W/\mu)/\mu$. The C++ regression includes a contour just
above its birth. Python tests also check the full projected DOS matrix
under a complex constant frame rotation, its total trace, the DOS-only
path, and principal-value moments against independent adaptive integration
of the homogeneous quadratic model's analytic radial integral.

`scan_gamma_cubes` (C++, parallel over $W$) returns $N$,
$\operatorname{Re} G$ and $g$ in index-unit volume; the Python wrapper
`integrate_gamma_cubes` scales by the cube volume $1/(N_a N_b N_c)$.
The base-face topology work depends on the model and query energies, not
on a dense spatial sampling grid. Energies without face cuts reuse cached
6 × 6 rays; intersected faces require extra intervals and higher-order
rules. Enlarging the integration from the 8 cubes to the rescaled 64-cube
box of §9b does not itself introduce additional pyramids, although changing
the face topology can change the number of rays at a given energy.

## 9b. The whole box: the model over all 64 cubes

**Why the whole box.** If the model of §9 were used only in the 8 cubes
that touch Γ, their neighbours would need patches built separately from the
grid data (per band, or block patches). At the shared faces the two
descriptions disagree, and the neighbours' derivative stencils reach across
Γ, where the per-band data are not smooth. Where an isosurface crosses from
one to the other, $g$ and $\operatorname{Re} G$ show a defect: a narrow
blip in Si ($\operatorname{Im} G$ −1 % at $\omega \approx 4$ rad/ps) and a
−19 % dip in graphite ($\omega \approx 0.3$–$0.6$ rad/ps).

**The construction.** The model is fitted over the whole box
$\lVert\mathbf x\rVert_\infty \le 2$, which contains 64 cubes: the 8
touching Γ and 56 around them. It is **integrated directly over the whole
box**, in the radial coordinates of §9: the octants $[0, 2]^3$ are the
octants $[0, 1]^3$ scaled by 2 ($\mathbf x = 2\mathbf x'$, so the coefficient
of $x^i y^j z^k$ is multiplied by $2^{i+j+k}$ and the volume by 8), each
split into three pyramids with apex at Γ, exact along each ray
(`integrate_gamma_cubes(..., extent=GAMMA_BOX)`). There is no interface
inside the box at all.

**An inferior alternative.** Tricubic 3 × 3 block patches of the model in
the 56 outer cubes (Hermite data from the polynomial, exact), integrated
with the quadrature of §8, also remove the interface mismatch. But next to
Γ the block's gradient is small, so most leaves cannot be certified
(uncertified volume 12.8 of the 56 cubes at depth 2), and those leaves give
$g$ errors of up to 30 % locally: Si's blip becomes a +10 % spike. Depth 4
reduces that to ~1.5 %, at 40 times the leaves. The radial quadrature has
no such problem.

**Rules.** Nothing new is read: the 64 cubes lie inside the box the model
is fitted to (rule 6), which the rule-4 check covers. Rule 5 is unchanged.

**Meaning of `gamma_acoustic_radius`.** The model covers the 64 cubes
within 2 steps whenever the Γ treatment is on. A radius $r \ge 2$ adds the
block patches from grid data in the layers beyond (and the rule-4 check then
reaches $r + 2$ steps); $r = 0$ or 1 means "the model's box only".

**Remaining limits.** There is an interface at 2 steps, between the box and
the cubes beyond, at larger $W$ where the bands are smoother (a small wiggle
in graphite at $\omega \approx 0.5$–$0.8$ rad/ps, §13). The model's own
error (1.3 % in graphite) applies to all 64 cubes.

## 10. Where it is applied, and how it combines with the rest

- **Γ on a node.** The treatment needs a Γ-centred grid (in each
  direction): `gamma_node(shape, grid_offset)` finds the node at Γ from the
  `grid_offset` $\boldsymbol\delta$ the caller used to sample the data, and
  raises otherwise. As a sanity check, the acoustic bands at that node must
  be ~0 (a wrong $\boldsymbol\delta$ is reported). Then rule 3 is enforced
  there (`enforce_acoustic_zero`).
- **The Γ region** (`acoustic.gamma_region(shape, grid_offset, radius)`). In
  grid-index units Γ sits at node $\mathbf g$, and cube $(i, j, k)$ covers
  $[i, i+1] \times [j, j+1] \times [k, k+1]$. A cube is in the region if its
  largest per-axis periodic distance to $\mathbf g$ (in steps along each
  axis) is $\le$ `radius`: $(2r + 2)^3$ cubes. The 64 cubes within 2 steps
  of Γ (the model's box) always get the model of §9–§9b, whatever the
  radius; cubes further out, for `radius` $\ge 2$, get the block patches of
  §7–§8.
- **Rule 4, checked.** `check_gamma_isolation` looks at every node the
  treatment reads: within `GAMMA_BOX` steps of Γ, or `radius + GAMMA_BOX`
  when block patches from grid data are used (`radius` $\ge 2$) and raises
  `GammaIsolationError` unless (a) band 3 stays above band 2 (a finite gap),
  (b) the acoustic subspace is continuous between adjacent nodes
  ($\sigma_\text{min}(U_A(m)^\dagger U_A(m + e_\alpha)) \ge 0.5$; a crossing
  with an optical band swaps a vector out of the lowest three and drives this
  to 0), and (c) within `GAMMA_BOX` of Γ, where the model uses the single
  frame $T_0$, $\sigma_\text{min}(U_A(m)^\dagger T_0) \ge 0.1$. The threshold
  in (c) is low because the subspace rotates noticeably within two steps in a
  crystal with several atoms at general positions, in the periodic gauge
  (0.22 in Si at 12³), and only has to stay away from 0 for the frame to be
  defined. The fix for a rejection is a finer grid, not a looser check: a
  crossing inside the stencil makes the block non-smooth and the fit
  meaningless. For graphite this needs 160 × 160 × 12 (§13).
- **Guards for the block patches.** A region cube outside the box keeps the
  3 × 3 treatment only if the acoustic subspace turns smoothly over its own
  stencil (adjacent-node overlap $\ge$ `min_overlap`, default 0.5, and no
  numerical degeneracy with an optical band; shared helper
  `pairs.stencil_overlap`). Rejected cubes keep whatever the plan gave them
  and are listed in `plan.acoustic_rejected_cubes`.
- **Plan bookkeeping.** In the accepted cubes the three acoustic bands leave
  every other treatment: they are removed from the per-band mask, and any
  2 × 2 pair containing an acoustic band is removed from those cubes. If
  such a pair also contains a non-acoustic band (say an LA–optical pair),
  that band goes back to the per-band path there. Every (band, cube) is
  thus integrated exactly once; `tests/test_acoustic.py` checks this. The
  result gains a channel (0, 1, 2) holding the acoustic block's
  contribution from the Γ region. Per-channel rows add up to the totals.
- **Nothing else changes.** Outside the region, and for all non-acoustic
  bands everywhere, the computation is identical to a call without
  `gamma_acoustic_radius`.

Usage:

```python
from tres_serols import PhononGrid, phonon_dos

grid = PhononGrid(
    W, grad_W,
    eigenvectors=U,                 # (Na, Nb, Nc, n, n), periodic gauge
    velocity_matrices=V,            # (Na, Nb, Nc, 3, n, n); only the acoustic
                                    #   3x3 block is read for the Gamma treatment
    offset=0.0,                     # node (0, 0, 0); Gamma must be a node
)
result = phonon_dos(
    grid, omega,                    # frequencies; phonon_greens(grid, W, ...) for G
    gamma_acoustic_radius=0,        # the model over the 64 cubes within 2
                                    #   steps of Gamma; >= 2 adds grid block
                                    #   patches beyond
)
print(result.summary())
print(result.stats[(0, 1, 2)])
```

## 11. Generality and assumptions

- **Any crystal, any number of atoms.** Nothing depends on the structure.
  The acoustic group is always sorted bands 0, 1, 2. For a one-atom
  crystal, $n = 3$ and the acoustic block is the whole dynamical matrix
  (no optical bands, no gap check).
- **Linear or quadratic branches**, in any combination and any direction
  dependence, without declaring them (rule 2; tested on a model with a
  flexural branch, `tests/fixtures.py::FlexuralModel`).
- **Non-cubic grids** ($N_a \times N_b \times N_c$): the stencils, the box
  around Γ and the model are all in grid-index units, and derivatives with
  respect to $u_a$ are scaled by $h_a$. A layered crystal typically needs few
  points along $c^*$ and many in-plane.
- **Dynamical stability near Γ.** The three lowest bands near Γ must be the
  acoustic ones, i.e. no optical band may dip to $W \approx 0$ in the region,
  or cross an acoustic band within the nodes read (rule 4, checked).
- **Γ-centred grids** only. Γ is then a node where the three acoustic bands
  are exactly degenerate. The frame (7.1) is still well defined there,
  because it depends only on the subspace.
- **Element-resolved $G_{ab}$.** By (3.7), the block gives smooth numerators
  $F \operatorname{adj}(z - H_A)\, F^\dagger$. Since the integrals are linear
  in the numerator, `phonon_pdos` and `phonon_greens_matrix` compute node
  weights through the block in the Γ region, as $3 \times 3$ matrices in band
  space. A projected operator in the frame, $\tilde A(\mathbf x) = F^\dagger
  A F$, is fitted over the model's box (its $5^3$ nodes) by a polynomial of
  total degree 4, whose monomials are integrated against the model's
  moments. The fit is **anchored at Γ**: its constant term is
  $\tilde A(0) = T^\dagger A T$, the Γ node's own value, and the other
  coefficients are the least-squares fit of $\tilde A_m - \tilde A(0)$
  (`cpp/src/anchored_fit.hpp`). It still reproduces polynomials of degree 4
  exactly.

  The anchoring matters for operators that annihilate the rigid translations
  (Γ's acoustic subspace, under the acoustic sum rule), such as a defect's
  bond perturbation. For them $\tilde A(0) = 0$ and $\tilde A = O(x^2)$, so
  on the isosurface at frequency $\omega$ the numerator is $O(\omega^2)$. An
  unconstrained least-squares fit gives the constant term the even part of
  what degree 4 cannot represent over the box. On the 125 nodes the Γ node
  weighs only 0.153 in the constant, and a pure $|x|^6$ (in grid steps)
  comes out with a constant of 122. That error does not vanish with
  $\omega$, so its relative weight grows as $\omega^{-2}$, with either
  sign. On the carbon-on-boron defect in BAs (12³ grid, the lowest
  acoustic branch), the Born rate from the box was off by −2 × 10³ % at
  $\omega = 0.27$ rad/ps and −2 × 10⁵ % at 0.027 rad/ps. Anchored, it is
  within −0.13 % of an independent reference at every frequency (−0.04 % on
  24³). The errors of the linear coefficient, odd in $\mathbf x$, cancel on
  the isosurface; with a phase $e^{i\theta\cdot\mathbf x}$ they are of the
  same order as the result, as are those of the quadratic ones, and so
  converge with the mesh. The same construction anchors the 2D acoustic
  block's window and the 1D acoustic bands' numerators (see
  `docs/guide/low_dimensional.md`). A polynomial fit is still not a
  positive functional, so positivity is not guaranteed in general.

## 12. Out of scope: polar crystals

In a polar crystal the long-range dipole–dipole interaction adds a
**non-analytic** term to $D$ at Γ,

$$
\frac{(\mathbf k \cdot Z^*)(\mathbf k \cdot Z^*)^T}
{\mathbf k \cdot \varepsilon_\infty \cdot \mathbf k},
$$

which depends on $\hat{\mathbf k}$. The dynamical matrix itself, not just its
diagonalization, is then direction-dependent at Γ, and no block of it is
smooth there. That case needs the non-analytic part subtracted and handled
separately; it is not addressed here.

## 13. Validation

**Unit tests** (`tests/test_acoustic.py`). These pass:

- component round trip; region sizes and location;
- exact block gradients (7.2) against finite differences of the block,
  on the CsCl model;
- block patches reproduce the three acoustic bands exactly at the cube
  corners (both gradient options);
- interpolation convergence at Γ (table in §6);
- end-to-end bookkeeping, the sum rule and a one-atom crystal;
- the error path without eigenvectors and the warning for a wrong offset.

These pass with tolerances set to the measured accuracy, explained here:

- **Diagonal block vs per-band path** (three smooth bands on a diagonal
  block, same patches, two different quadratures). $N$ agrees to
  $7 \times 10^{-6}$. $g$ agrees to ≤ 0.4 %, and both are that close to
  $dN/dW$, so this is the shared transverse-quadrature error at $N = 5$, not
  a bug. $\operatorname{Re} G$ differs by up to $5 \times 10^{-3}$ absolute
  (≈ 0.3 % of its range), stable in the subdivision depth of both paths. An
  independent reference, the numerical $W$-derivative of
  $\sum_n \int \ln\lvert W - W_n\rvert$ from dense sampling, agrees with both
  within its own noise ($\sim 3 \times 10^{-3}$ on the grid,
  $\sim 10^{-2}$ on a single strongly coupled cube, where the block also
  agrees within that noise). So $\operatorname{Re} G$ from the block is
  consistent to ~0.3 %, and a sharper reference would be needed to go
  further.
- **Frame invariance** ($H \to R^\dagger H R$ for a random constant unitary
  $R$). $N$ agrees to $3 \times 10^{-7}$ and $g$ to $\sim 10^{-4}$. The
  residual comes from nearly double roots where the (unsorted) test bands
  cross, whose real/complex classification depends on rounding (a
  measure-zero effect).
- **Strongly coupled random block, one cube, against brute-force
  sampling.** $N$ agrees within the sampling error. $g$ agrees with $dN/dW$
  to ~1.3 % when 30 % of the cube stays uncertified, and to ~2 % when
  **every** leaf does, which shows how much the certification matters for
  $g$.

**Si (phonopy data, the problem this addresses).**
`examples/phonopy_silicon_demo.py`: Γ-centred 12³ grid, gradients from the
acoustic velocity block (§7), `max_depth=3`, `gamma_acoustic_radius=2` (the
model of §9–§9b over the 64 cubes within 2 steps, block patches in the 152
cubes of the next layer), against phonopy's tetrahedron method on a 64³
grid ($\operatorname{Re} G$ by the Hilbert transform), relative $L^2$
deviation:

| | $g = -\operatorname{Im} G/\pi$ | $\operatorname{Re} G$ | $g$ below $W = 450\ (\mathrm{rad/ps})^2$ |
|---|---|---|---|
| TresSerols, 12³ grid | 0.58 % | 0.78 % | 0.31 % |
| (block patches in all 216 cubes, no model) | 0.59 % | 0.84 % | 0.32 % |
| tetrahedron, 12³ grid | 5.43 % | 6.78 % | 2.80 % |

Sum rule to $3 \times 10^{-14}$; about 300 s for 999 $W$ points on 20
threads. Rule 4 holds with margin (adjacent-node overlap ≥ 0.87 within 4
steps; overlap with the Γ frame 0.22 within 2 steps). The global measures
are dominated by higher frequencies; the low-frequency comparison
(`examples/phonopy_silicon_low_frequency_demo.py`,
$\omega = 0.01$–$5$ rad/ps, against the contour-integral reference of
`docs/low_frequency_reference.md`) shows the difference between the
variants:

| Γ treatment | $\operatorname{Re} G$, relative | $\operatorname{Im} G$, relative |
|---|---|---|
| model in the 8 cubes, grid block patches around | −3.0e-4 flat; −6e-4 at $\omega \approx 4$ | 7e-5; blip −1 % at $\omega \approx 4$ |
| model patches in the 56 (§9b) | −2.4e-4 flat; +5e-4 at $\omega \approx 4$ | spike +10 % at $\omega \approx 4$ |
| model over the whole box, radial (the method) | within −1.5e-4 everywhere | within 3e-4 everywhere |

The 24³ comparison exercises the base-face topology rather than only the
long-wavelength limit. At $\omega=4.064473885$ rad/ps, adding the interior
turning points of §9 changes the relative $\operatorname{Im}G$ error from
−0.7156 % to −0.1346 %, and $\operatorname{Re}G$ from +0.09064 % to
+0.000234 %, without changing the spatial grid or fitted polynomial. The
residual is not attributed solely to the interface: the surrounding
interpolation and its quadrature also contribute. The model remains active
inside the full box. Reproducible data: `math/scripts/validation/lowfreq.py`;
reference details and example command: `low_frequency_reference.md`.

**Graphite** (`examples/phonopy_graphite_demo.py`). Rule 4 needs a
160 × 160 × 12 grid (§10), and then allows only the model's box there
(block patches at radius 2 would read 4 steps; about 320 in-plane would be
needed). Against the contour-integral reference,
$\omega = 0.01$–$1.75$ rad/ps:

| Γ treatment | $\operatorname{Re} G$, relative | $\operatorname{Im} G$, relative |
|---|---|---|
| model in the 8 cubes, per band around | −0.3 % to −0.6 % | +0.9 %; dip −19 % at $\omega \approx 0.3$–$0.6$ |
| model over the whole box, radial (the method) | within ±0.13 % | +0.9 % up to 0.5 rad/ps; +1.1 % / −0.3 % above |

The remaining +0.9 % in $\operatorname{Im} G$ is the model's own error: its
fit residual is 1.3 % (Si: $2 \times 10^{-4}$). At 160 in-plane, rule 4 holds
with little margin (adjacent-node overlap 0.64; the shear mode two steps out
is 22 $(\mathrm{rad/ps})^2$ above the acoustic bands), so the block is
strongly curved within the box, and a degree-8 polynomial over two steps only
follows it to about 1 %. The small wiggle at $\omega \approx 0.5$–$0.8$
rad/ps is the interface at 2 steps, where the isosurfaces leave the box.
About 18 minutes on 20 threads for 25 $W$ values (8 of them phonopy grid
data), with a 12 GB peak.

**CsCl model, end to end** ($N(W)$ at low $W$, brute-force 96³ reference):
at $N = 8$ the lowest point improves from +5.1 % (per band) to +0.5 % with
the block; at $N = 12$ from +4.1 % to +2.5 %. The reference itself is coarse
at the lowest $W$, so these are indicative only.

**Stopping the root finder.** Degree-9 polynomials with clustered roots are
common here. A stopping rule on the size of the Aberth steps (below
$10^{-15}$ relative) never fires near clustered roots, where rounding keeps
the steps above it; the iteration then runs to its limit and restarts cold,
at about 2 ms per degree-6 and 7 ms per degree-9 polynomial. `poly_roots`
therefore freezes a root once $\lvert p(z)\rvert$ is at the rounding level of
evaluating $p$ (backward error $\sim \varepsilon$), which is 30–50 times
faster and equally accurate.

## 14. Open problems

- Graphite's model residual (1.3 %), which sets its +0.9 % error in
  $\operatorname{Im} G$ at low frequency: within rule 6 (two steps), a
  rational (Padé-like) model could follow the level repulsion from the nearby
  shear mode.
- The interface at 2 steps, between the model's box and the cubes beyond
  (a small wiggle in graphite, §13).
- Reduce the uncertified volume of the block patches beyond the box
  (radius ≥ 2).
- Settle the $\operatorname{Re} G$ difference between the block and per-band
  quadratures on identical patches (§13).

## 15. Where things live

| piece | file |
|---|---|
| Γ node, rule 3 and 4 enforcement, Γ region, polynomial model and its fit, acoustic frames, 3 × 3 patches, integration wrappers | `src/tres_serols/acoustic.py` |
| block frames and gradients (velocity block + frame rotation), stencil guard, patch assembly (shared with pairs) | `src/tres_serols/pairs.py` (`_frames`, `_block_window_data`, `block_velocity_matrices`, `stencil_overlap`, `_window_patches`) |
| plan integration (`gamma_acoustic_radius`, `grid_offset`, `acoustic_max_depth`) | `src/tres_serols/degeneracy.py` |
| radial quadrature of the model over the box (8 or 64 cubes) | `cpp/src/gamma_quadrature.{hpp,cpp}` |
| 3 × 3 line integrals, certification, scan | `cpp/src/block3_quadrature.{hpp,cpp}` |
| line helpers shared with the pair quadrature | `cpp/src/line_tools.hpp` |
| Aberth–Ehrlich roots (backward-error stopping, degree ≤ 32) | `cpp/src/poly_roots.cpp` |
| tests | `tests/test_acoustic.py`, `tests/test_noncubic.py` |
