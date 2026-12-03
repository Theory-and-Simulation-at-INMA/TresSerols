# Lead sulphide (PbS)

- Computed by the authors; distributed under the repository's license
  (Apache-2.0, `LICENSE`). Rocksalt, 2 atoms, a = 6.003 Å (the PBE
  equilibrium of these settings; experiment 5.936 Å).
- `phonopy_params.yaml.xz`: the primitive cell, the 5 × 5 × 5 supercell
  (250 atoms) and its force sets (two symmetry-inequivalent displacements
  of 0.01 Å), and the parameters of the non-analytic correction. Load with
  `phonopy.load("phonopy_params.yaml.xz")`; the correction is on by
  default (`is_nac=False` switches it off).
- Forces: GPAW, PBE, plane waves (350 eV), Γ-only sampling, forces
  converged to 1e-4 eV/Å.
- Non-analytic correction: Wang's method (Y. Wang et al., J. Phys.:
  Condens. Matter 22, 202201 (2010)), with the Born effective charges
  Z*(Pb) = −Z*(S) = 4.686 I and the dielectric tensor ε∞ = 19.425 I from
  a DFPT calculation.

Checked (phonopy 4.5): acoustic sum rule to 9e-15 eV/Å²; no imaginary
frequencies on a 16³ mesh or along rays approaching Γ, with or without
the correction; at Γ, TO 0.51 THz and, with the correction, LO 5.79 THz,
the same in every direction (cubic). A strongly polar case: the LO band
jumps by more than ten times the TO frequency at Γ.
