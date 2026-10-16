# Change of basis: integrating a touching band pair through its effective 2×2 block

This document describes how `tres_serols.pairs` (Python) and
`cpp/src/pair_quadrature.cpp` (C++) integrate two bands that
touch each other, **without ever interpolating the two bands themselves**:
what the problem is, which basis change removes it, exactly what gets
interpolated, and how $N(W)$, $g(W)$ and $G(W)$ are rewritten in terms of the
new quantities. §9 describes how `tres_serols.degeneracy` decides,
automatically and cube by cube, where this treatment is needed.

**Data used: grid data only** — the bands $W$ and their gradients at the grid
nodes (exactly as for the per-band path) plus the **eigenvectors at the same
nodes**, and optionally the pair's own 2 × 2 block of the **velocity matrices**
$U^\dagger (\partial D/\partial u)\, U$ there for the block's gradients (§5).
Nothing is evaluated off the grid.

Notation follows the rest of the package: $W = \omega^2$, reduced coordinates
$\mathbf u = (u, v, w) \in [0, 1)^3$ on a periodic $N_a \times N_b \times N_c$
grid, cubes of sides $h_a = 1/N_a$ with local coordinates in $[0, 1]^3$. The
dynamical matrix $D(\mathbf u)$ is the mass-weighted $n \times n$ Hermitian
matrix whose eigenvalues are $W_1 \le \dots \le W_n$ ($n = 6$ for Si).

---

## 1. The problem: cones

The ordinary path (`band_dos`, `band_greens`) fits a tricubic Hermite patch
to each band $W_n(\mathbf u)$ in each cube. That needs $W_n$ to be smooth.
Where two bands touch, it isn't: if the bands $i$ and $j = i + 1$ are
degenerate on some set $\Sigma$, then close to $\Sigma$

$$
W_{i,j} = \frac{S \mp \lvert\mathbf v\rvert}{2},
$$

with $\lvert\mathbf v\rvert$ growing linearly with the distance to $\Sigma$, so
the lower band has a Λ-shaped kink across $\Sigma$ and the upper one a V-shaped
kink. This is a *cone*; no relabelling of the bands removes it. In Si the
two transverse-acoustic (TA) bands are degenerate by symmetry along every
Γ–L and Γ–X line (and on parts of the zone boundary), and the resulting
$O(h)$ interpolation error near those lines produces a regular, grid-period
ripple in $g(W)$ and $\operatorname{Re} G(W)$ at low $W$ that does not
converge with $N$ (see `docs/re_g_ripple.md`).

## 2. The idea

The two bands are not smooth, but the 2 × 2 *block* of $D(\mathbf u)$
restricted to their joint invariant subspace is. Diagonalizing that block is
what creates the cone, so we interpolate the block's matrix elements and never
diagonalize it: every integral is rewritten in terms of the block.

## 3. The pair's subspace and a smooth frame

Let $U(\mathbf u)$ be the $n \times 2$ matrix of the pair's eigenvectors
(columns $i$ and $j$ of `eigh(D)`), and $\Lambda = \operatorname{diag}(W_i,
W_j)$. As long as the pair stays apart from all *other* bands (it may touch
itself), the spectral projector

$$
\Pi(\mathbf u) = U U^\dagger
$$

is a smooth (analytic) function of $\mathbf u$, even where $W_i = W_j$: $\Pi$
depends on the pair's subspace, not on how `eigh` splits it into two vectors.

We need an orthonormal basis (a *frame*) $F(\mathbf u)$ of that subspace that
is itself smooth. Given two orthonormal *trial* vectors $T$, project them onto
the subspace and orthonormalize symmetrically (Löwdin):

$$
F = \Pi T \,(T^\dagger \Pi T)^{-1/2}.
$$

With $M = U^\dagger T$ (a 2 × 2 matrix), $T^\dagger \Pi T = M^\dagger M$ and
$\Pi T = U M$, so

$$
F = U M (M^\dagger M)^{-1/2} = U Q,
$$

with $Q$ the unitary polar factor of $M$ ($M = X \Sigma Y^\dagger \Rightarrow
Q = X Y^\dagger$).

Properties:

- $F$ has orthonormal columns spanning the pair's subspace; of all such
  bases it is the one closest to $T$.
- $F$ does not depend on how the eigenvectors were chosen: replacing $U$ by
  $U \Phi$ ($\Phi$ unitary — an arbitrary phase per eigenvector, or any
  rotation inside an exactly degenerate pair) gives $M \to \Phi^\dagger M$,
  $Q \to \Phi^\dagger Q$ and $F = U \Phi \Phi^\dagger Q = U Q$.
- It is well defined as long as $\sigma_\text{min}(M) > 0$ (the smaller
  singular value of $M$, the cosine of the largest angle between
  $\operatorname{span} T$ and the subspace).

### One frame per cube, from the cube's own corner

No single $T$ works over the whole zone (for the TA pair near Γ the subspace
is roughly the plane $\perp \mathbf k$, which turns through all orientations).
But every integral below depends on the block only through
**gauge-invariant** combinations ($S$ and $\lvert\mathbf v\rvert$), and each
cube is integrated independently — so each cube uses its own frame. For cube
$(i, j, k)$:

$$
T = U(i, j, k),
$$

the pair's eigenvectors at the cube's first corner, and $F(m) = U(m)\, Q(m)$ at
every node $m$ of the cube's stencil (§5). At the reference corner $F = T$
exactly; elsewhere $F$ is the basis of the local subspace closest to $T$, so
the frame turns only as much as the subspace itself does. (Projections of
fixed unit vectors, chosen per cube from all $\binom{n}{2}$ candidates,
would also give a frame, but one that turns much faster than the subspace,
which costs accuracy once derivatives come from finite differences over the
grid.)

### Periodic gauge

A cube's stencil wraps around the cell, so the eigenvectors at $\mathbf u$ and
$\mathbf u + \mathbf G$ must span the same subspace. Codes whose dynamical
matrix carries atomic-position phases (phonopy does) return eigenvectors with
$e(\mathbf q + \mathbf G) = \operatorname{diag}(e^{-2\pi i\, \mathbf G \cdot
\mathbf r_a})\, e(\mathbf q)$ — on Si the subspace overlap across the cell
edge is then only 0.71. Multiplying by $\operatorname{diag}(e^{2\pi i\,
\mathbf q \cdot \mathbf r_a})$ (`remove_position_phases`) makes them periodic.
`pair_patches` warns if the overlaps across the cell edge are clearly
worse than inside the cell.

## 4. The effective block and its Pauli decomposition

In the chosen frame,

$$
H_\text{eff}(\mathbf u) = F^\dagger D F = Q^\dagger \Lambda Q
\qquad (2 \times 2 \text{ Hermitian})
$$

and we write it in the Pauli basis,

$$
H_\text{eff} = \frac{S}{2}\,\mathbf 1
+ \frac12 (v_x \sigma_x + v_y \sigma_y + v_z \sigma_z),
$$

$$
\begin{gathered}
S = h_{11} + h_{22} = W_i + W_j \quad \text{(trace; frame independent)}, \\
v_x = 2 \operatorname{Re} h_{12}, \qquad
v_y = -2 \operatorname{Im} h_{12}, \qquad
v_z = h_{11} - h_{22}.
\end{gathered}
$$

Its eigenvalues are exactly the pair's bands,

$$
W_\mp = \frac{S \mp \lvert\mathbf v\rvert}{2}, \qquad
\lvert\mathbf v\rvert = W_j - W_i \ge 0,
$$

and the bands touch exactly where $\mathbf v = 0$. Changing the frame
($F \to F R$, $R \in U(2)$) rotates $\mathbf v$ by an SO(3) rotation and leaves
$S$ and $\lvert\mathbf v\rvert$ unchanged. With $F = U Q$,
$H_\text{eff} = F^\dagger D F = Q^\dagger \Lambda Q$ needs only the
eigenvalues and eigenvectors at the node, not $D$ itself.

**Why this is well-conditioned.** $S$ and the three components of $\mathbf v$
are smooth functions with simple zeros of $\mathbf v$ on the degeneracy set:
the cone is $\lvert\mathbf v\rvert$, the norm of a smooth vector. The norm is
1-Lipschitz,
$\bigl\lvert \lvert\mathbf v\rvert - \lvert\mathbf v'\rvert \bigr\rvert \le
\lvert\mathbf v - \mathbf v'\rvert$, so an interpolation error $\varepsilon$ in
$\mathbf v$ gives an error $\le \varepsilon$ in the gap, near the cone as
anywhere else.

Compare the apparently simpler alternative of interpolating the
gauge-invariant scalar $D = \lvert\mathbf v\rvert^2 = (W_j - W_i)^2$
directly, which is smooth too. There the gap is $\sqrt D$, and near $D = 0$
an absolute interpolation error $\varepsilon$ in $D$ becomes
$\sqrt\varepsilon$ in the gap. On Si at $N = 12$ the interpolated $D$ has
absolute errors of $\sim 10^3\ (\mathrm{rad/ps})^4$, that is, gap errors of
$\sim 36\ (\mathrm{rad/ps})^2$ near the degeneracy (against $\sim 3$ for
plain per-band patches), and goes *negative* at 53–67% of the points with
gap $< 20$. Interpolating $\mathbf v$ avoids this entirely;
$\lvert\mathbf v\rvert^2$ is computed from the interpolated components, so it
is $\ge 0$ by construction.

## 5. Exactly what is interpolated

For each band pair and each cube, **four real tricubic patches**:

| patch | quantity | frame |
|---|---|---|
| $S$ | $W_i + W_j$ | none needed (frame independent) |
| $v_x$ | $2 \operatorname{Re} (Q^\dagger \Lambda Q)_{12}$ | the cube's own (§3) |
| $v_y$ | $-2 \operatorname{Im} (Q^\dagger \Lambda Q)_{12}$ | the cube's own |
| $v_z$ | $(Q^\dagger \Lambda Q)_{11} - (Q^\dagger \Lambda Q)_{22}$ | the cube's own |

All are tricubic Hermite patches (values, first derivatives and mixed
partials at the 8 corners, `basis_inverse` in `cpp/src/hermite.hpp`), from
grid data only:

- **$S$**: values $W_i + W_j$ and **exact** gradients
  $\nabla W_i + \nabla W_j$ at the nodes; mixed partials by periodic central
  differences of the gradients, exactly as in the per-band path
  (`band_patches`).
- **$\mathbf v$**: values from the eigenvalues and eigenvectors at the nodes,
  in the cube's frame. Its gradients come in one of two ways:
  - **From velocity matrices** (optional input `velocity_matrices`, the
    matrices $V_\alpha = U^\dagger (\partial D/\partial u_\alpha)\, U$ at the
    grid nodes). Differentiating $H_\text{eff} = F^\dagger D F$ and using
    $D F = F H_\text{eff}$,

    $$
    \partial_\alpha H_\text{eff} = F^\dagger (\partial_\alpha D)\, F
    + [H_\text{eff}, A_\alpha], \qquad
    A_\alpha = F^\dagger \partial_\alpha F.
    $$

    The first term is $Q^\dagger V_{\alpha,\text{pair}}\, Q$: the 2 × 2 block
    of $V_\alpha$ within the pair, whose diagonal is $\nabla W$ (the group
    velocities) and whose off-diagonal element is the extra information. Only
    that block is read: no element between a band of the pair and any other
    band is used (`block_velocity_matrices` accepts the full array or the
    pair's own block). The frame's rotation $A_\alpha$, which would need
    exactly those elements if computed analytically, is taken instead from
    **second-order differences of the frames** $F$ at the stencil's own nodes
    (central inside, three-point one-sided at the ends of the window
    $i-1, \dots, i+2$), then its anti-Hermitian part. At the cube's reference
    corner ($T$ in the subspace) $A = 0$ exactly; where the subspace does not
    turn, the gradient is exact; otherwise the error is $O(h^2)$ in the
    subspace's rotation. Mixed partials are then second-order central
    differences of these gradients, as in the per-band path, and the patch
    depends on nodes $i-1, \dots, i+2$ ($4^3$).
  - **Finite differences** (no velocity matrices): fourth-order central
    differences of $\mathbf v$ over the grid nodes, in the cube's frame; mixed
    partials by second-order differences of those; the patch depends on
    nodes $i-3, \dots, i+4$ ($8^3$). (`fd_order=2` uses $i-2, \dots, i+3$,
    less accurate.)

  The velocity matrices must be in the same periodic gauge as the
  eigenvectors; for the atomic-position phase convention,

  $$
  V'_{mn} = V_{mn} + 2\pi i\, (W_n - W_m)\, (U^\dagger R_\alpha U)_{mn},
  \qquad R_\alpha = \operatorname{diag}(r_{\text{atom},\alpha})
  $$

  (`velocity_matrices_to_periodic_gauge`). `block_velocity_matrices`
  checks that the trace of the pair's block equals the sum of the pair's
  gradients, at the nodes where the pair is isolated from the other bands
  (where it is not, the sorted bands' gradients are not those of the
  block). phonopy provides $\partial D/\partial \mathbf q$
  through `phonopy.harmonic.derivative_dynmat.DerivativeOfDynamicalMatrix`
  (see `examples/phonopy_silicon_demo.py`).

Not interpolated: the two bands, the gap $\lvert\mathbf v\rvert$, and
$D = \lvert\mathbf v\rvert^2$ (computed from the interpolated $\mathbf v$).

So along any line inside a cube, $S$ is a cubic polynomial and each $v_c$ is a
cubic, hence $\lvert\mathbf v\rvert^2$ is a polynomial of degree 6 (per
coordinate).

**Guard: is the pair isolated in this cube?** The block is smooth only if no
third band swaps into the pair within the stencil. Where the pair is
isolated its subspace turns smoothly — on Si by roughly 9°–17° per grid
spacing ($N = 24, \dots, 12$) — while a swap makes it jump. `pair_patches`
returns, per cube, the smallest *adjacent-node* subspace overlap
$\sigma_\text{min}(U(m)^\dagger U(m + e_\alpha))$ over the edges of the cube's
inner 4 × 4 × 4 stencil; the phonon driver (`phonon_dos`, `phonon_greens`)
keeps the pair treatment only where it is $\ge$ `min_overlap` (default 0.5).
This uses the same eigenvectors and nothing else.

## 6. Rewriting the integrals in terms of the block

For the pair's contribution (natural units: the pair integrates to 2
states), with $\int$ meaning $\int d^3u$ over the BZ:

**Green's function.** Using the trace of the resolvent of the 2 × 2 block
instead of a sum over its eigenvalues:

$$
G_\text{pair}(W) = \sum_{n=i,j} \int \frac{1}{W + i0 - W_n}
= \int \operatorname{Tr} (W + i0 - H_\text{eff})^{-1}.
$$

For a 2 × 2 matrix, $\operatorname{Tr} A^{-1} = \operatorname{Tr} A / \det A$,
so

$$
\operatorname{Tr} (W - H_\text{eff})^{-1} = \frac{2W - S}{P},
$$

$$
P(\mathbf u, W) = \det(W - H_\text{eff}) = (W - W_-)(W - W_+)
= W^2 - S W + \frac{S^2 - \lvert\mathbf v\rvert^2}{4}.
$$

$P$ is smooth in $\mathbf u$ (a polynomial in $S$ and the components of
$\mathbf v$), and so is the numerator. Hence

$$
\operatorname{Re} G_\text{pair}(W) = \operatorname{P.V.} \int \frac{2W - S}{P}.
$$

(Equivalently $(2W - S)/P = \partial_W \ln P$.)

**DOS.** $\operatorname{Im} G_\text{pair} = -\pi g_\text{pair}$ with

$$
g_\text{pair}(W) = \sum_n \int \delta(W - W_n)
= \int \delta(P) \left\lvert \frac{\partial P}{\partial W} \right\rvert,
$$

because $P$ vanishes linearly at $W = W_n$ with
$\partial P/\partial W = 2W - S = \pm\lvert\mathbf v\rvert$ there.

**Cumulative DOS.** The number of the pair's bands below $W$ at a point
follows from the signs of $P$ and $2W - S$ alone:

| $P$ | $2W - S$ | bands below $W$ |
|---|---|---|
| $< 0$ | any | 1 ($W$ between the sheets) |
| $> 0$ | $> 0$ | 2 |
| $> 0$ | $< 0$ | 0 |

$$
N_\text{pair}(W) = \int \#\{n : W_n < W\}.
$$

None of these needs $\sqrt{\lvert\mathbf v\rvert^2}$ or a choice of which root
is which band.

## 7. Dimension reduction and closed-form line integrals

As in the per-band path, each cube is split into *leaves*, and on each leaf
the 3-D integral is reduced along one axis $a$: an outer 2-D Gauss–Legendre
quadrature over the two transverse coordinates, and an exact 1-D integral
along $a$ at each transverse node.

Along a line (leaf-local $t \in [0, 1]$, $x_a = \text{lo} + \text{span}\cdot
t$), with $s(t)$ the cubic $S$ and $d(t) = \sum_c v_c(t)^2$ the degree-6
$\lvert\mathbf v\rvert^2$,

$$
P(t) = W^2 - W s(t) + \frac{s(t)^2 - d(t)}{4} \quad \text{(degree 6)},
\qquad
N(t) = 2W - s(t) \quad \text{(degree 3)},
$$

and, with $\{z_r\}$ the (complex) roots of $P$ (Aberth–Ehrlich, warm-started
from the previous node's roots; `poly_roots.cpp`):

- **$\operatorname{Re} G$**: partial fractions,
  $N/P = \sum_r \rho_r / (t - z_r)$ with $\rho_r = N(z_r)/P'(z_r)$ (after
  dividing out a polynomial part in the degenerate case $\deg P \le 3$):

  $$
  \operatorname{P.V.} \int_0^1 \frac{N}{P}\, dt
  = \operatorname{Re} \sum_r \rho_r \ln \frac{z_r - 1}{z_r}.
  $$

  This is the degree-6 analogue of the single-band path's Cardano/partial
  fraction formula.
- **DOS**: $\sum$ over the real roots $t_r \in [0, 1]$ of
  $\lvert N(t_r)\rvert / \lvert P'(t_r)\rvert$ (the surface-integral form of
  $\int \delta(P) \lvert\partial_W P\rvert\, dt$).
- **$N$**: the real roots split $[0, 1]$ into sub-intervals; each contributes
  its length times the count from the table in §6, evaluated at its midpoint.

All three are multiplied by span and by the transverse quadrature weight.

**Transverse splitting.** As in the per-band path, the transverse
directions are split exactly where the integrand's structure changes: the
inner direction at the roots of $P$ on the leaf's two faces ($P = 0$ crossing
a face), the outer direction at the roots of $P$ on the leaf's four
face/inner-edge lines — both again degree-6 polynomials.

## 8. Choosing the axis: certification

The line integrals are exact for any axis; what the axis choice controls is
the *transverse* integrand. If each of the two sheets $W_\mp$ is strictly
monotone along $a$ throughout the leaf, every line meets each sheet at most
once and there are no folds, so the transverse integrand is smooth between
the breakpoints of §7. That condition is

$$
\lvert\partial_a S\rvert > \bigl\lvert \partial_a \lvert\mathbf v\rvert \bigr\rvert
\qquad \text{(both sheets monotone along } a\text{)}.
$$

Two polynomial tests, certified by the Bernstein-coefficient sign on the
leaf (as in the per-band path), either of which accepts axis $a$:

- **$Q_a = (\partial_a S)^2 \lvert\mathbf v\rvert^2 -
  \tfrac14 (\partial_a \lvert\mathbf v\rvert^2)^2 > 0$**: the exact
  condition multiplied by $\lvert\mathbf v\rvert^2$ (since
  $\partial_a \lvert\mathbf v\rvert^2 = 2 \lvert\mathbf v\rvert\,
  \partial_a \lvert\mathbf v\rvert$). Certifiable wherever
  $\lvert\mathbf v\rvert$ stays away from 0, but identically 0 where the bands
  touch.
- **$R_a = (\partial_a S)^2 - \lvert\partial_a \mathbf v\rvert^2 > 0$**:
  sufficient, because $\bigl\lvert \partial_a \lvert\mathbf v\rvert
  \bigr\rvert \le \lvert\partial_a \mathbf v\rvert$. Certifiable right
  through the degeneracy set, but pessimistic where the frame rotates
  $\mathbf v$ (which changes $\mathbf v$ but not $\lvert\mathbf v\rvert$).

Leaves where no axis passes are bisected into octants down to `max_depth`;
leaves still uncertified there keep the best-margin axis and the same exact
line integrals, and only lose the no-fold guarantee. In Si that
uncertified volume is dominated by places where the sheets have genuine
kinks (e.g. the Λ-shaped ridge of the lower TA band across a degeneracy
surface), which no axis crosses monotonically, so deeper subdivision buys
little: depth 2 gives the same accuracy as depth 1 at 2.5× the cost, hence
the default `pair_max_depth = 1`. (A kink ridge only causes a *jump*
in the transverse DOS integrand, not a singularity: the slopes stay finite
on both sides.)

## 9. Automatic detection: which pairs, and where

`tres_serols.phonon_dos` and `phonon_greens` (C++: `tres_serols/phonons.hpp`)
apply the pair treatment only where it is needed, cube by cube, for any band
structure, from the same grid data:

1. **Contacts** (`diagnose_degeneracies`, uses $W$ and $\nabla W$ only). For
   each adjacent pair $(n, n+1)$ of bands sorted by value,
   $g/\lvert\nabla g\rvert$ ($g$ the gap) estimates the distance from a node
   to where the pair touches — exact for a cone, where $g$ grows linearly and
   $\lvert\nabla g\rvert$ is the slope; large at an avoided crossing, where
   $\nabla g \approx 0$ at the minimum. Nodes closer than `alpha` grid
   spacings (default 1) are flagged; periodic connected clusters of flagged
   nodes spanning more than `max_point_span` nodes (default 5) along some axis
   are *extended* contacts (lines, surfaces); compact clusters are *point*
   contacts, which stay per-band.
2. **Plan** (`plan_channels`). A cube *needs* pair $(n, n+1)$ if one of its
   corners is flagged as part of an extended contact. Sorted indices are
   not physical labels: the same degenerate pair can be $(n, n+1)$ in one
   region and $(n-1, n)$ in another, wherever a third band crosses it. So a
   cube that needs two pairs sharing a band keeps those bands per-band,
   and the plan records why: *triple* if the three bands genuinely meet
   nearby (judged from the three-band spread $W_{n+1} - W_{n-1}$ with the
   same distance estimate — in practice isolated points), otherwise
   *conflict* (two contacts at different places). An $M \times M$ block,
   $M > 2$, is not supported.
3. **Guard** (§5): planned cubes where the pair's subspace jumps between
   adjacent nodes go back to per-band.
4. **Integration**: per-band cubes through the per-band path restricted to
   those cubes (`band_dos` or `band_greens` with a (band, cube) mask), pair
   cubes through the pair path restricted to those cubes. Summing per cube
   is exact bookkeeping, so the totals are complete; per-channel rows are
   partial.

On Si ($N = 12$) this finds the TA pair (lines through Γ and on the zone
boundary), the TO pair (sorted (4, 5) or (3, 4) depending on the region),
and LA–LO on the zone boundary; TA–LA touch only at Γ (point). Triple cubes
number ~300 at $N = 8, \dots, 20$ (not growing with $N$: they are points — Γ
and the LO/TO crossings on Γ–X); conflict cubes fall from 17% at $N = 12$ to
2.4% at $N = 20$.

## 10. Results on Si

Interpolation accuracy of the TA pair, RMS error in
$(\mathrm{rad/ps})^2$ against phonopy at 30 000 random q-points (grid
offset $\delta = 0.037$, gradients of $\mathbf v$ by finite differences):

| $N$ | per-band | block |
|---|---|---|
| 8 | 12.5 | 8.8 |
| 12 | 4.65 | 1.68 |
| 16 | 2.43 | 0.48 |

Whole calculation on a Γ-centred grid with $N = 12$, with the velocity
matrices, on the Green's-function path (`examples/phonopy_silicon_demo.py`;
the book's table of plans, `math/scripts/phonons/phonon_parts.py`):
relative $L^2$ errors for $W > 30\ (\mathrm{rad/ps})^2$ against the
Hilbert transform of phonopy's tetrahedron DOS on a $64^3$ mesh.

| | $g(W)$ | $\operatorname{Re} G$ | time |
|---|---|---|---|
| per band | 1.10% | 1.72% | 112 s |
| pairs, numerical plan | 0.61% | 0.68% | 62 s |

Sum rules hold to $10^{-13}$. The run with pairs is also the faster one:
the kinks the pairs remove are where the per-band engine needs the most
leaves. What remains at low $W$ comes from the cubes near Γ, where three
bands meet; the acoustic block of
[acoustic_gamma_block.md](acoustic_gamma_block.md) treats them.

## 11. Limits

- **Pairs only, away from Γ.** Where three or more bands are involved in
  the same cube (a genuine triple contact, or two contacts sharing a band)
  the bands stay per-band there. The one 3 × 3 block that is treated is the
  acoustic one around Γ ([acoustic_gamma_block.md](acoustic_gamma_block.md),
  $P$ of degree 9 per axis).
- **Only the pair's total** $N$, $g$ and $G$ are available: the two bands are
  never separated (that separation is exactly the non-smooth step).
- **Without velocity matrices, gradients of $\mathbf v$ come from finite
  differences** over the grid: the pair's subspace can turn quickly
  compared with the grid spacing (the Si TA plane does), which limits
  accuracy at coarse $N$. With them (§5) the gradients are exact.
- **Eigenvectors must be in a periodic gauge** (§3).
- **Cost**: a degree-6 root solve per quadrature node instead of Cardano,
  plus the per-cube frames (2 × 2 algebra over $8^3$ nodes per cube).
- **Element-resolved Green's functions.** The same block gives the pair's
  full contribution to the matrix Green's function,

  $$
  G_\text{pair}(\mathbf u, W) = F (W - H_\text{eff})^{-1} F^\dagger
  = \frac{F \operatorname{adj}(W - H_\text{eff})\, F^\dagger}{P},
  $$

  whose numerator is smooth ($F$ and $H_\text{eff}$ are), unlike per-band
  projectors $e_n e_n^\dagger$, which are non-smooth where the bands touch.
  Since the integrals are linear in the numerator, the node weights of
  `phonon_pdos` and `phonon_greens_matrix` are computed through the block in
  the pair's cubes, as $2 \times 2$ matrices in band space.

## 12. Where things live

| piece | file |
|---|---|
| per-cube frames, block, Pauli split, gradients, v patches, overlap guard | `cpp/src/blocks.{hpp,cpp}`, `cpp/src/block_patches.{hpp,cpp}` |
| gauge conversion (atomic-position phases -> periodic gauge) | `cpp/include/tres_serols/gauge.hpp`, `cpp/src/gauge.cpp` |
| Python pair API (`PairGridData`, `pair_patches`, ...) | `src/tres_serols/pairs.py` |
| contact detection, per-cube plan, automatic driver | `src/tres_serols/degeneracy.py` |
| leaf decomposition (Q/R certification), line integrals, transverse splitting, OpenMP scan (optionally masked) | `cpp/src/pair_quadrature.{hpp,cpp}` |
| per-band scan restricted to selected (band, cube) pairs | `cpp/src/bands.cpp` |
| trivariate polynomials for certification (products, restriction, Bernstein) | `cpp/src/poly3.hpp` |
| Aberth–Ehrlich roots with warm start | `cpp/src/poly_roots.{hpp,cpp}` |
| tests (synthetic touching-pair model) | `tests/test_pairs.py`, `tests/test_degeneracy.py` |
| Si example | `examples/phonopy_silicon_demo.py` |

Public entry points: `phonon_dos` and `phonon_greens` (detection + per-cube
treatment; C++ `tres_serols/phonons.hpp`, C `tsrls_phonon_dos` and
`tsrls_phonon_greens`), and for diagnostics `compute_pair_integral` (one pair,
every cube), `pair_patches`, `PairGridData`, `remove_position_phases`.
