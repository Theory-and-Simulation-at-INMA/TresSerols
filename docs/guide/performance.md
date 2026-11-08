# Performance

## What the cost depends on

Every requested energy is computed independently, so the cost grows
linearly with the number of energies, and with the number of bands and of
grid cubes. Beyond that:

- **The path.** The DOS path ({py:func}`~tres_serols.phonon_dos`,
  {py:func}`~tres_serols.band_dos`) skips $\operatorname{Re} G$ entirely,
  and skips every region whose bands do not reach the energy, where $g = 0$
  and $N$ is a step. It is several times cheaper than the Green's-function
  path; ask for $\operatorname{Re} G$ only when it is needed.
- **The joint treatments.** Per-band cubes are cheap: their lines are
  cubics, solved in closed form, and a leaf spans a narrow range of
  energies. The cubes of touching pairs (degree-6 polynomials) and of the
  acoustic block at $\Gamma$ (degree 9, and a radial integration around
  $\Gamma$) dominate a phonon calculation. `gamma_acoustic_radius` costs
  time in exchange for the low-frequency behaviour; leave it out when the
  lowest frequencies do not matter.
- **Projected quantities** ({py:func}`~tres_serols.phonon_pdos`,
  {py:func}`~tres_serols.phonon_greens_matrix`,
  {py:func}`~tres_serols.phonon_delta_weights`) carry weights per node and
  per lattice vector; `projected_memory_mb` bounds what is held at once, by
  processing the energies in chunks.
- **Threads.** The cubes are spread over OpenMP threads
  ({doc}`parallelization`).

## Memory

The patches are built cube by cube inside the scans and never stored for
the whole grid, so the memory is that of the input arrays and the results
(and, for projected quantities, the chunk of weights `projected_memory_mb`
allows): a 12³ silicon calculation needs a few tens of MiB above the
Python process.

## Measuring

`validation/benchmark_silicon.py` times each stage of both phonon paths on
silicon against phonopy's tetrahedron method, and records the peak memory
of each, on your machine:

```
uv run python validation/benchmark_silicon.py
```
