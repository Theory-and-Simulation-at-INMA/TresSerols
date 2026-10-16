# Re G on silicon: two sources of ripple

*Data: the Phonopy Si set in `examples/si_phonopy_data/`, bands sorted by
value, $W = \omega^2$ in $(\mathrm{rad/ps})^2$. All numbers are for the
per-band engine alone (no pairs, no acoustic block) unless stated
otherwise.*

## Summary

Computed band by band, the direct $\operatorname{Re} G(W)$ of silicon shows
two unrelated kinds of ripple:

1. **Spikes**, one or two $W$ points wide, at $W \approx 4300$–$5800$ and a
   few other places. They come from the *uncertified leaves* that line the
   crossing surfaces of the value-sorted bands, whose $\operatorname{Re} G$
   is a point sum of $1/(W - w)$ (§1). A larger `max_depth` shrinks them.
2. **A smooth, regular oscillation at low $W$** ($W \approx 30$–$450$),
   where $\operatorname{Re} G$ should be a smooth trend. It comes from the
   two transverse acoustic (TA) bands, which are exactly degenerate along
   every Γ–L and Γ–X line, so that the lower one has a conical kink along
   whole lines that no per-band tricubic model can follow (§2). The pair
   treatment of [change_of_basis.md](change_of_basis.md), which interpolates
   the pair's 2×2 block instead of the bands, removes most of it.

## 1. Spikes: uncertified leaves

**Mechanism.** Leaves on which no monotonic axis can be certified go to
`fallback_contribution` in `cpp/src/quadrature.cpp`. It samples the leaf's
tricubic on $24^3$ points and computes $\operatorname{Re} G$ as the sum of
$1/(W - w)$ over the samples, a principal value by point sampling: whenever
$W$ lands near one sample, that term is of the order of the inverse sample
spacing with nothing to cancel it, and the result has a spike that moves
with $W$. $N(W)$ and $g(W)$ there are histogram counts, bounded, which is
why $\operatorname{Im} G$ is barely affected.

With value-sorted bands the crossing *surfaces* never certify, so
uncertified leaves line them down to `max_depth`. Their volume halves with
each level of depth and falls only as $1/N$ with grid refinement.

**Measurements** (grid shifted by $\delta = 0.037$):

| | max_depth = 3 | max_depth = 5 |
|---|---|---|
| uncertified share of the zone, $N = 8 / 12 / 16$ | 1.6% / 0.82% / 0.49% | 0.030% / 0.017% / 0.011% |
| $\operatorname{Re} G$ roughness¹, $N = 12$, $W$ 4000–6000 | 8.5e-5 | 1.8e-5 |
| DOS roughness¹, same | 6.1e-6 | 6.4e-6 |
| runtime, 300 $W$ points, $N = 12$ | 92 s | 197 s |

¹ RMS of the second difference along $W$.

- 75–85% of the uncertified volume is in sorted bands 3–4 (the highest
  acoustic and the lowest optical band), whose crossing lies exactly in the
  window of the spikes.
- The direct $\operatorname{Re} G$ and the Hilbert transform of the same
  run's $g(W)$ ($N = 12$, depth 3) differ by 0.90% (relative $L^2$) overall
  and 5.0% on $W$ 4000–6000; the difference consists of isolated spikes at
  the energies of the uncertified leaves.

**Remedies.** The default `max_depth` is 6, at which the uncertified volume
is negligible; the joint treatments of pairs and of the acoustic block
remove most of the crossing surfaces from the per-band engine altogether.
An exact principal-value transform of the leaf's sampled distribution
(a histogram $\rho_j$ on bins $[a_j, b_j]$ gives
$\sum_j \rho_j \ln\lvert (W - a_j)/(W - b_j)\rvert$) would remove the
spikes at no extra cost and is not implemented.

## 2. Low-W ripple: the TA degeneracy lines

**Evidence** (all on $W$ 30–400, below the van Hove jump at $\approx 450$;
"ripple" is the RMS residual after a quartic fit):

- The reference $\operatorname{Re} G$, the Hilbert transform of phonopy's
  tetrahedron DOS on a $64^3$ mesh, has a ripple of $1.8 \times 10^{-6}$:
  it is smooth. The per-band engine on $N = 12$ has
  $3.3 \times 10^{-5}$, 18 times larger.
- The direct $\operatorname{Re} G$ and the Hilbert transform of the same
  run's $g(W)$ show the *same* ripple, so the error is already in $g(W)$
  (wiggles of about 1%), that is, in the band model, not in the
  $\operatorname{Re} G$ path. It is more visible in $\operatorname{Re} G$
  only because $\operatorname{Re} G$ is flat there.
- Per band: acoustic 1, $3.35 \times 10^{-5}$; acoustic 2,
  $9.9 \times 10^{-6}$; acoustic 3, $1.6 \times 10^{-7}$; optical bands,
  negligible. The cause is the TA pair.
- Grid dependence (acoustic band 1 only):

  | $N$ | 8 | 12 | 16 | 20 | 24 | 12 (Γ-centred) |
  |---|---|---|---|---|---|---|
  | ripple RMS | 1.6e-5 | 3.4e-5 | 2.2e-5 | 3.1e-6 | 1.05e-5 | 3.6e-5 |
  | period in $W$ | ~186 | ~124 | ~74 | ~34 | ~53 | ~124 |

  The period shrinks roughly as $1/N$. The amplitude does **not**
  converge: it depends erratically on how the degeneracy lines lie with
  respect to the grid. Γ-centred and shifted grids behave alike.
- The linear tetrahedron method (phonopy, $\operatorname{Re} G$ by the
  Hilbert transform) on the same window: $6.8 \times 10^{-5}$ ($8^3$),
  $4.5 \times 10^{-5}$ ($12^3$), $2.5 \times 10^{-5}$ ($16^3$),
  $1.5 \times 10^{-5}$ ($24^3$), $7.4 \times 10^{-6}$ ($32^3$): comparable
  to the per-band engine, whose high order is lost here.
- phonopy gives $W_1 - W_0 \approx 10^{-12}$ along Γ–L ($W$ from 0 to
  $\approx 440$) and Γ–X (0 to $\approx 760$), against 0.1–140 along a
  generic direction. The Γ–L end is exactly the van Hove jump at
  $\approx 450$.

**Mechanism.** Transverse to a degeneracy line the TA splitting grows
linearly (along Γ–L; quadratically along Γ–X), so the lower band
$W_0 = (S - \lvert\mathbf v\rvert)/2$ has a conical kink along the whole
line, which no relabelling can remove. Each isosurface $W = \text{const}$
crosses these lines; as $W$ increases the crossing moves through successive
cubes, and the per-cube interpolation error, $O(h)$ near a kink instead of
$O(h^4)$, repeats with the cube spacing: a periodic ripple in $W$.

**Remedy.** The pair's sum $S = W_0 + W_1$ and the Pauli vector
$\mathbf v$ of its effective 2×2 block are smooth where the bands touch,
and the pair's $\operatorname{Re} G$ and DOS can be written through
$P = \det(W - H_\text{eff})$ without separating the bands
([change_of_basis.md](change_of_basis.md)). The smooth scalar
$(W_1 - W_0)^2 = \lvert\mathbf v\rvert^2$ would serve too in exact
arithmetic, but interpolating it is ill-conditioned: the square root
amplifies its interpolation error near the touching set. With the block,
the TA pair's low-$W$ ripple is $4.7 \times 10^{-6}$ at $N = 12$ (from
$3.2 \times 10^{-5}$ per band) and $3.1 \times 10^{-6}$ at $N = 16$ (from
$2.1 \times 10^{-5}$), against $1.8 \times 10^{-6}$ for the reference.

The same smoothness argument governs projected quantities: per-band
projectors $e_n e_n^\dagger$ are non-analytic at Γ for the acoustic bands,
along the degeneracy lines and at sorted crossings, while the projector of
a group of bands is smooth. The projected densities of states and Green's
matrices of `phonon_pdos` and `phonon_greens_matrix` therefore use the
group's block where the bands are integrated jointly.

## Reproducing

- **Uncertified volume:** `tres_serols._core.build_leaf_decomposition(coeffs, max_depth)`
  returns `(lo, hi, axis, inner)` per leaf of one cube's tricubic, in
  cube-local $[0, 1]^3$ coordinates; `axis is None` marks an uncertified
  leaf. The coefficients come from `tres_serols.band_patches`.
- **Direct against Hilbert transform:**
  `tres_serols.validation.hilbert_transform_re(W, result.dos.total)` on a
  $W$ grid covering the spectrum (at least 1000 points).
- **Reference $\operatorname{Re} G$:** phonopy's tetrahedron DOS on a
  Γ-centred $64^3$ mesh, converted to $g(W) = g(f)/(4\pi\sqrt W)$, then the
  Hilbert transform on a 4000-point $W$ grid. phonopy allocates weights of
  size $n_q \times n_\text{freq} \times n_\text{bands}$, so `run_total_dos`
  is computed in windows of 1 THz.
- **Ripple per band and grid:** `band_greens` on a `BandGrid` with one
  band, $W$ in [30, 400], minus a quartic fit; the RMS of the residual, and
  its FFT for the period.
- **Degeneracy:** `ph.run_qpoints` along Γ–L,
  $\mathbf q = s(\frac12, \frac12, \frac12)$, and Γ–X,
  $\mathbf q = s(\frac12, 0, \frac12)$, in phonopy's primitive reduced
  coordinates; compare the two lowest $W$.
