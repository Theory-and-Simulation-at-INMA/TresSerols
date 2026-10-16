# WS2 (6,6) armchair nanotube (pristine)

- Source: the PULGON project's transmission repository,
  https://github.com/pulgon-project/transmission,
  `datas/WS2/6-6-u1-3-defect-1/` (the "pure" files; identical in the other
  6-6-u1-3 directories), Apache License 2.0. The defect
  structures there are not periodic and are not used.
- Cell: 36 atoms (24 S, 12 W), 108 branches; periodic along z,
  c = 3.2023 Å; 23.52 Å of lateral box.
- `FORCE_CONSTANTS_pure.continuum`: phonopy format, 1×1×4 supercell
  (144 atoms), corrected for the invariances of a quasi-1D system
  (translational and Born-Huang rotational sum rules, Huang invariances;
  pulgon_tools' `force_constant_correction.py`).
- `phonopy_pure.yaml`: the matching phonopy setup.

Checked (phonopy, q along z): four zero modes at Gamma, the flexural
doublet degenerate with omega ~ q^2, torsional and longitudinal branches
linear, no imaginary frequencies. A low optical doublet (0.59 THz at
Gamma) crosses the acoustic branches near q ~ 0.04-0.08 (reduced).
