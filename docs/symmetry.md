# Symmetry-assisted degeneracy detection

*Opt-in: `phonon_dos(..., symmetry=...)` and `phonon_greens(..., symmetry=...)`
with a `CrystalSymmetry`. Implemented in `cpp/src/symmetry.cpp` (spglib's C
API), `tres_serols.symmetry` and `tres_serols.degeneracy.plan_channels_from_symmetry`.*

## Goal

The crystal's space-group symmetry, found automatically with spglib, is used
to **detect where bands are degenerate by symmetry** and to decide which
bands form the degenerate pairs, exactly, as an alternative to the numerical
criteria of `tres_serols.degeneracy`. Everything is generic and automatic:
nothing beyond the crystal structure and the data the package already
receives on the grid is needed.

Out of scope:

- **Reducing the number of calculations** (computing only irreducible
  q-points and unfolding): this is the phonon backend's job (phonopy and
  others already do it).
- **Reducing the integration** by symmetry: point operations map grid
  nodes onto nodes but, in a general reduced basis, not cubes onto cubes;
  the integration runs over all cubes.
- **$M \times M$ blocks with $M > 2$** (threefold degeneracies away from
  Γ): symmetry locates them exactly, and they are integrated band by band.

## Why symmetry helps

The numerical diagnosis (`diagnose_degeneracies`, `plan_channels`) works on
bands sorted by value: a node is near a contact between bands $n$ and $n+1$
if $g/\lvert\nabla g\rvert < \alpha h$, with $g$ the gap. It has three
weaknesses:

1. **Sorted indices are not labels.** The same degenerate pair is
   $(n, n+1)$ in one region and $(n-1, n)$ in another wherever a third band
   crosses it (in Si the TO doublet is (4, 5) near Γ and (3, 4) past the LO
   crossing on Γ–X). The plan then sees two different contacts sharing a
   band and integrates those cubes per band (*conflict* cubes).
2. **Tolerances.** `alpha`, `max_point_span` and the cluster analysis
   decide what is a contact and whether it is a point or a line.
3. **Triple points are estimated** from the spread of three bands.

On a **Γ-centred grid** (nodes at $\mathbf q = (i, j, k)/N$) the point group
maps the grid onto itself, and symmetry lines and planes along rational
directions of the reduced basis run *through grid nodes*. There, symmetry
gives exact answers:

- which bands are degenerate *because of symmetry* (irreducible
  representations of dimension $\ge 2$);
- a symmetry *label* (irreducible representation) for each band, which
  identifies the same band across a crossing;
- where bands of different labels cross along a line (between two nodes,
  where their order swaps).

Accidental degeneracies (not enforced by symmetry; possible along lines in
crystals with inversion and time reversal) are invisible to symmetry, and
the numerical diagnosis covers them.

## Inputs

The **crystal structure** (lattice, fractional positions, species: spglib's
`cell`), and what the pair treatment already uses: $W$, $\nabla W$ and the
eigenvectors at the nodes of a Γ-centred grid, in the periodic gauge. The
eigenvectors are needed to classify bands; without them only the numerical
diagnosis is available.

The package must know how the $n$ components of an eigenvector map onto
atoms and Cartesian directions. It assumes the standard phonon layout
($n = 3 n_\text{atoms}$, atom-major, Cartesian $x, y, z$ per atom, in the
order of the cell's atoms), which phonopy and most codes use. This is the
one phonon-specific convention.

## 1. Little groups and representation matrices

For every grid node $\mathbf q$ (reduced coordinates):

1. **Space-group operations** $\{R \mid \mathbf t\}$ from spglib ($R$ an
   integer matrix acting on fractional direct coordinates,
   $\mathbf x' = R\mathbf x + \mathbf t$).
2. **Action on $\mathbf q$**: $\mathbf q' = R^{-T}\mathbf q$. The **little
   co-group** is
   $G_{\mathbf q} = \{R : R^{-T}\mathbf q \equiv \mathbf q \bmod
   \text{reciprocal lattice vectors}\}$; on a Γ-centred grid this is an
   exact integer test on node indices.
3. **Atom permutation** of each operation: atom $a$ is mapped to atom
   $\sigma(a)$ with $R\mathbf x_a + \mathbf t = \mathbf x_{\sigma(a)} +
   \mathbf L_a$ ($\mathbf L_a$ a lattice vector), from the fractional
   positions.
4. **Representation matrix** $\Gamma_{\mathbf q}(R)$ on the $n$-dimensional
   displacement space, in the periodic gauge:

   - In the periodic gauge ($\tilde e(\mathbf q + \mathbf G) =
     \tilde e(\mathbf q)$), the displacement of atom $a$ in the cell at
     lattice vector $\mathbf L$ is
     $u(\mathbf L, a) \propto \tilde e_a(\mathbf q)\, e^{2\pi i\,\mathbf q
     \cdot \mathbf L}$ (divided by $\sqrt{m_a}$), with $\mathbf q$ and
     $\mathbf L$ in reduced coordinates: only the cell carries a Bloch
     phase.
   - $\{R \mid \mathbf t\}$ sends the atom at $\mathbf L + \mathbf r_a$ to
     $R\mathbf L + \mathbf L_a + \mathbf r_{\sigma(a)}$ and rotates its
     displacement by $R_\text{cart} = A^T R A^{-T}$ ($A$ the lattice matrix
     with lattice vectors as rows, so $\mathbf x_\text{cart} =
     \mathbf x_\text{frac} A$).
   - The transformed pattern is again a Bloch wave, with wavevector
     $\mathbf q' = R^{-T}\mathbf q$, and its periodic-gauge components are

     $$
     \tilde e'_{\sigma(a)} = R_\text{cart}\, \tilde e_a\,
     e^{-2\pi i\,\mathbf q' \cdot \mathbf L_a}.
     $$

     So $\Gamma_{\mathbf q}(R)$ is a block-permutation matrix: block
     $(\sigma(a), a)$ is $e^{-2\pi i\,\mathbf q' \cdot \mathbf L_a}
     R_\text{cart}$, all other blocks zero. Atoms related by symmetry are of
     the same species, so the mass weighting drops out.
   - For $R \in G_{\mathbf q}$, $\mathbf q' = \mathbf q + \mathbf G$ and
     $\tilde e(\mathbf q') = \tilde e(\mathbf q)$, so $\Gamma_{\mathbf q}(R)$
     maps the eigenspaces of $\tilde D(\mathbf q)$ onto themselves:
     $\Gamma \tilde D \Gamma^\dagger = \tilde D$.

   The package checks this at every node and for every $R \in G_{\mathbf q}$,
   with $\tilde D = U \operatorname{diag}(W)\, U^\dagger$ built from the grid
   eigenvectors: on Si the commutator is $\sim 6 \times 10^{-15}$. It also
   checks that the grid is Γ-centred and consistent with the structure: the
   bands must be invariant under every operation (`check_grid_symmetry`;
   $\sim 3 \times 10^{-15}$ on a Γ-centred grid, $\sim 0.1$ on a shifted
   one).

## 2. Classifying the bands at each node

At each node the bands are grouped into **numerically degenerate sets**
(eigenvalues equal within a tolerance relative to the spectrum). For each
set $E$ (eigenvectors $U_E$, dimension $d$):

1. **Restriction:** $M(R) = U_E^\dagger \Gamma_{\mathbf q}(R)\, U_E$,
   $d \times d$ and unitary, since $E$ is invariant.
2. **Irreducibility by the Hermitian commutant.** The set is irreducible
   under the unitary operators $M(R)$ and the antiunitary ones $M(B)K$ iff
   the only Hermitian $X$ with $M(R)\,X = X M(R)$ and $M(B)\,X^* = X M(B)$
   are multiples of the identity. The antiunitary operations are
   $B = T\cdot\{R \mid \mathbf t\}$ with $R^{-T}\mathbf q \equiv -\mathbf q$
   ($T$, time reversal, acts as complex conjugation in the periodic gauge);
   they account for the degeneracies that exist only because of time
   reversal combined with a non-symmorphic operation, such as the bands
   that stick together on the zone-boundary faces of diamond. Working with
   the commutant rather than with characters handles the projective
   representations of non-symmorphic groups and time reversal uniformly, and
   the eigenspaces of a generic $X$ give the invariant decomposition of a
   reducible set. If irreducible and $d \ge 2$, the degeneracy is
   **symmetry-enforced**; a numerically degenerate but reducible set is
   **accidental**.
3. **Labels.** Each set is labelled by its representation, which is what is
   compared between nodes that share a little group.

## 3. Contact sets and the per-cube plan

1. **Symmetry segments.** Two neighbouring nodes A, B joined by a grid
   direction that lies on a symmetry element (their little groups share a
   subgroup that fixes the whole segment) form a segment on which the little
   group is constant. If the same labelled pair forms an enforced
   two-dimensional set at A and B, the pair is degenerate **on the whole
   segment**: an exact extended contact. Segments include cube edges, face
   diagonals and body diagonals (the directions (1,0,0), (1,1,0), (1,1,1)
   and their images), and each determines exactly the cubes it passes
   through.
2. **Pairs by label, not by position.** Along a segment the pair is
   identified by its label, whatever its sorted positions at A and B, and
   the per-cube plan assigns the pair by the bands' labels at the cube's
   nodes.
3. **Triple points.** If along a segment a labelled single band and a
   labelled pair swap order between A and B, a threefold crossing lies on
   the segment, and the cubes containing it are *triple* cubes (per band).
   Enforced threefold sets at a node (the acoustic and optical triplets at
   Γ) make the cubes around that node triple cubes.
4. **Combination with the numerical diagnosis.** Contacts explained by
   symmetry use the symmetry plan. The remaining numerical contacts (flags
   of `diagnose_degeneracies` near no symmetry segment) are accidental, keep
   the numerical treatment, and are reported separately.
5. **Report.** `plan.summary()` lists the symmetry found (space group,
   number of operations), the enforced contacts by type, the accidental
   contacts and the resulting per-cube plan, in generic wording.

## Tests

`tests/test_symmetry.py` uses spring-crystal models (simple cubic and CsCl)
built in the tests, independent of phonopy. A grid that does not put all
special points on nodes (for fcc, $N$ not a multiple of 4) works: segments
that are not present are not used, and the numerical diagnosis covers the
rest.

## Results on Si

Γ-centred grid, $N = 12$:

- degenerate sets at the nodes: 247 twofold and 2 threefold (the acoustic
  and optical triplets at Γ), all enforced by symmetry (in the simple-cubic
  test model, 12 accidental ones are found as such);
- 242 grid segments carrying an enforced doublet, and 6 segments where a
  doublet is crossed by another band: the LO band crossing the TO doublet on
  the six Γ–X directions;
- 20 triple cubes (8 around Γ and the 6 crossings), against 301 from the
  numerical three-band criterion; 102 conflict cubes, against 332.

Accuracy (exact block gradients; relative $L^2$ errors for
$W > 30\ (\mathrm{rad/ps})^2$ against the $64^3$ tetrahedron reference, as
in the book's table of plans, `math/scripts/phonons/phonon_parts.py`):

| plan | $g(W)$ | $\operatorname{Re} G$ |
|---|---|---|
| per band | 1.10% | 1.72% |
| pairs, numerical plan | 0.61% | 0.68% |
| pairs, symmetry plan | 0.88% | 1.16% |

Symmetry answers exactly *which* bands form a degenerate pair and *where*
three bands meet, but applying the pair treatment only in the cubes that
contain a degeneracy segment is less accurate than the numerical plan,
whose tolerance treats every cube in which the pair comes close (the
transverse acoustic pair in about 1400 cubes, against 434). The block
representation is more accurate than per-band patches wherever the two
bands are close, not only on the contact itself, so where to apply it is a
question of accuracy, not of detection.

**Open problem.** A plan that takes from symmetry what it gives exactly
(pair labels, triple points, no false conflicts) and from the gap the
extent of the treatment: for instance, every cube where the labelled pair
is isolated (the guards pass) and close in energy, with the pair's sorted
indices in each cube taken from the nearest symmetry segment.
