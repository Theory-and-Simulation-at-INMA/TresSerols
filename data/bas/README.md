# Cubic boron arsenide (BAs)

- Source: M. Fava, N. H. Protik, C. Li, N. K. Ravichandran, J. Carrete,
  A. van Roekeghem, G. K. H. Madsen, N. Mingo and D. Broido, "How dopants
  limit the ultrahigh thermal conductivity of boron arsenide: a first
  principles study", npj Computational Materials 7, 54 (2021),
  https://doi.org/10.1038/s41524-021-00519-3. Data archive:
  https://doi.org/10.5281/zenodo.4453192, file `Data_BAs.zip`, directory
  `Data_BAs/Defect_data/input/neutral/C_B/`. License: Creative Commons
  Attribution 4.0 International (CC BY 4.0,
  https://creativecommons.org/licenses/by/4.0/).
- `POSCAR`: copied unchanged. The primitive cell, 2 atoms (As first, B
  second).
- `FORCE_CONSTANTS.npz`: the archive's `FORCE_CONSTANTS` (phonopy format,
  5×5×5 supercell, 250 atoms) converted losslessly to a compressed NumPy
  file, the full 250×250×3×3 array under the key `force_constants`. The
  values are unchanged.
- `DEFECT`: copied unchanged. A neutral carbon atom substituting for
  boron: `1 0 0 0 12.0107` puts carbon (12.0107 amu) on atom 1, the B
  atom, of the origin cell.
- `FORCE_CONSTANTS_DEF.npz`: the archive's `FORCE_CONSTANTS_DEF`, the
  force constants of the same supercell with the defect, converted in the
  same way.
- `inputs.json`: these provenance data in machine-readable form, with the
  SHA-256 of the original files and of the converted ones.

The pristine crystal (`POSCAR`, `FORCE_CONSTANTS.npz`) is used by
`validation/benchmark_phonon_paths.py`, which symmetrizes the force
constants with phonopy before use.
