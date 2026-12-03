# Tin dioxide (SnO₂, rutile)

- From PhononDB (A. Togo, NIMS), "Ab-initio phonon calculation for SnO2 /
  P4_2/mnm (136) / materials id 856",
  <https://mdr.nims.go.jp/datasets/556638cc-93db-4cba-9132-cda77f5f37a4>,
  collection DOI <https://doi.org/10.48505/nims.4197>. License: Creative
  Commons Attribution 4.0 International (CC BY 4.0); the file is
  unchanged.
- `phonopy_params.yaml.xz`: the primitive cell (6 atoms, a = 4.773 Å,
  c = 3.216 Å), a 2 × 2 × 3 supercell (72 atoms) and its force sets
  (VASP), and the Born effective charges and the dielectric tensor of
  the non-analytic correction. Load with
  `phonopy.load("phonopy_params.yaml.xz")`; the correction is on by
  default (`is_nac=False` switches it off).

Checked (phonopy 4.5): acoustic sum rule to 1e-13 eV/Å²; no imaginary
frequencies on a 40³ mesh or along rays approaching Γ, with or without
the correction (Gonze and Lee's: X. Gonze and C. Lee, Phys. Rev. B 55,
10355 (1997)). A polar crystal whose bands' limits at Γ depend on the
direction (tetragonal): with the correction, counting the bands from 0,
band 16 tends to 21.04 THz along [100] and to 19.46 THz along [001],
band 13 to 16.40 and 17.36 THz, band 12 to 13.62 and 16.40 THz, and
band 10 to 13.48 and 13.62 THz; the highest, band 17, to 21.98 THz in
both.
