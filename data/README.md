# Datasets

Force constants of the systems that the tests, the examples and the
comparisons in `validation/` compute, one directory per system, each with
a note on its origin. They are inputs; the stored results of the
regression tests are in `tests/reference/`.

| Directory | System | Used by | License |
|---|---|---|---|
| `silicon/` | Si, phonopy's example (`POSCAR-unitcell`, `FORCE_SETS` of a 2 × 2 × 2 supercell) | tests, examples, reference data, `validation/` | BSD 3-Clause (phonopy; see `NOTICE`) |
| `graphene/` | graphene, 9 × 9 × 1 supercell | 1D/2D tests, `validation/` | Apache-2.0 (the authors'; `LICENSE`) |
| `MoS2_monolayer/` | MoS₂ monolayer, raw and corrected constants | 2D tests, `validation/` | Apache-2.0 (the authors'; `LICENSE`) |
| `WS2_nanotube_6_6/` | WS₂ (6,6) nanotube | 1D tests, `validation/` | Apache-2.0 (PULGON; see `NOTICE`) |
| `tinisn/` | TiNiSn, PhononDB (`phonopy_params.yaml.xz`) | `validation/` | CC BY 4.0 (A. Togo, NIMS; see `NOTICE`) |
| `bas/` | cubic BAs, pristine and with a carbon on a boron site, Fava et al. 2021, 5 × 5 × 5 supercell | `validation/` | CC BY 4.0 (Fava et al.; see `NOTICE`) |
| `pbs/` | PbS, 5 × 5 × 5 supercell, with the non-analytic correction | polar-crystal checks | Apache-2.0 (the authors'; `LICENSE`) |
| `sno2/` | rutile SnO₂ (PhononDB), with the non-analytic correction | polar-crystal checks | CC BY 4.0 (A. Togo, NIMS; see its README) |

One more dataset is used only by a comparison in `validation/` and is
not distributed with TresSerols, since its source has no license; download
it into this directory, which the repository does not track:

- `graphite/`: graphite, `POSCAR` and `FORCE_CONSTANTS` from
  <https://github.com/xinqian-mit/API_Phonons>
  (`Example_Scripts/APTSymm-SecSound/`); for
  `validation/phonopy_graphite_demo.py`.

The source distribution of the package carries `silicon/` only.
