# Datasets

Force constants of the systems that the tests, the examples and the
comparisons in `validation/` compute, one directory per system, each with
a note on its origin. They are inputs; the stored results of the
regression tests are in `tests/reference/`.

| Directory | System | Used by | Licence |
|---|---|---|---|
| `silicon/` | Si, phonopy's example (`POSCAR-unitcell`, `FORCE_SETS` of a 2 × 2 × 2 supercell) | tests, examples, reference data, `validation/` | BSD 3-Clause (phonopy; see `NOTICE`) |
| `graphene/` | graphene, 9 × 9 × 1 supercell | 1D/2D tests, `validation/` | Apache-2.0 (the authors'; `LICENSE`) |
| `MoS2_monolayer/` | MoS₂ monolayer, raw and corrected constants | 2D tests, `validation/` | Apache-2.0 (the authors'; `LICENSE`) |
| `WS2_nanotube_6_6/` | WS₂ (6,6) nanotube | 1D tests, `validation/` | Apache-2.0 (PULGON; see `NOTICE`) |

Two more datasets are used only by comparisons in `validation/` and are
not distributed with TresSerols; download them into these directories,
which the repository does not track:

- `tinisn/`: TiNiSn, `phonopy_params.yaml.xz` from PhononDB (A. Togo,
  NIMS), <https://mdr.nims.go.jp/datasets/1c283450-2280-41cc-bc00-8ee8dc747e69>
  (CC BY 4.0); for `validation/phonopy_tinisn_demo.py`.
- `graphite/`: graphite, `POSCAR` and `FORCE_CONSTANTS` from
  <https://github.com/xinqian-mit/API_Phonons>
  (`Example_Scripts/APTSymm-SecSound/`), which has no licence; for
  `validation/phonopy_graphite_demo.py`.

The source distribution of the package carries `silicon/` only.
