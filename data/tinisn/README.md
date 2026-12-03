# TiNiSn (half-Heusler, F-43m)

- Source: PhononDB (A. Togo, NIMS), "Ab-initio phonon calculation for
  TiNiSn / F-43m (216) / materials id 924130" (Materials Project
  mp-924130),
  https://mdr.nims.go.jp/datasets/1c283450-2280-41cc-bc00-8ee8dc747e69,
  collection DOI https://doi.org/10.48505/nims.4197. License: Creative
  Commons Attribution 4.0 International (CC BY 4.0,
  https://creativecommons.org/licenses/by/4.0/).
- `phonopy_params.yaml.xz`: copied unchanged. VASP forces in a 2×2×2
  supercell of the conventional cell (96 atoms), with Born effective
  charges.

Used by `validation/phonopy_tinisn_demo.py` and
`validation/benchmark_phonon_paths.py`, both without the non-analytic
correction.
