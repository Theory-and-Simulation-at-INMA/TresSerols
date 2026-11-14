# Comparisons against other methods and codes

These scripts reproduce the comparisons behind the article: TresSerols
against phonopy's tetrahedron method, a reference accurate to 1e-6 at low
frequency, BoltzTraP2, almaBTE and ShengBTE, and its cost against
phonopy's. They are not examples of how to use the library (those are in
the documentation's gallery), and most need external codes or data.

Run them from the repository root, e.g.

```
uv run python validation/phonopy_silicon_demo.py
```

| Script | Compares | Needs |
|---|---|---|
| `phonopy_silicon_demo.py` | Si DOS and Green's function against phonopy's tetrahedron method (12³ and 64³) | phonopy, matplotlib |
| `phonopy_silicon_low_frequency_demo.py` | Si's Green's function at 0.01-5 rad/ps against a contour-integral reference | phonopy, SciPy, matplotlib |
| `phonopy_tinisn_demo.py` | TiNiSn, as for silicon | phonopy, matplotlib, `data/tinisn/` (see the script) |
| `phonopy_graphite_demo.py` | graphite (160 × 160 × 12), as for silicon | phonopy, matplotlib, `data/graphite/` (see the script) |
| `benchmark_silicon.py` | time and memory on Si against phonopy | phonopy |
| `lowdim_graphene_demo.py`, `lowdim_mos2_demo.py`, `lowdim_ws2_nanotube_demo.py` | layers and a nanotube against dense sampling (helper: `lowdim_phonopy.py`) | phonopy, matplotlib, `data/` |
| `almabte_line_crosscheck.py` | the one-dimensional path against almaBTE (driver: `almabte/`) | almaBTE |
| `boltztrap2_si_dos.py` | Si's electronic DOS against BoltzTraP2 | BoltzTraP2 |
| `shengbte_inas_isotopes.py` | InAs isotopic scattering rates against ShengBTE (`run_shengbte_inas.sh`) | ShengBTE |
| `conflict_rule/` | `BlockOptions(resolve_conflicts)`: per-cube gains of the pairs (`harness.py`, `check_plan.py`), g and Re G with and without it against the tetrahedron method on 64³ (`compare.py`) and against 24³ (`compare24.py`) | phonopy; BAs and TiNiSn data under `data/` |
| `benchmark_phonon_paths.py` | runtimes of every phonon path on 12³ grids, saved or compared against a saved run with the results' largest changes | phonopy; BAs and TiNiSn data for those crystals |
