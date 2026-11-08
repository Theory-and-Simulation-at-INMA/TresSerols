# Silicon: timing and memory

TresSerols on a Gamma-centred 12³ grid against phonopy's tetrahedron DOS
on a Gamma-centred 32³ mesh, for silicon (phonopy force constants,
`examples/si_phonopy_data`), along both of TresSerols' paths: the DOS
path (`phonon_dos`: N and g), which is what phonopy computes, and the
Green's-function path (`phonon_greens`: Re G and Im G). Measured with
`validation/benchmark_silicon.py`, which runs each workload in its own
process and records wall-clock times and the peak resident memory
(`ru_maxrss`).

## The machine

| | |
|---|---|
| CPU | 13th Gen Intel Core i7-13700H (family 6, model 186, stepping 2): 14 cores (6 performance cores with 2 threads each, 8 efficiency cores), 20 hardware threads, 400–5000 MHz |
| Caches | L1d 544 KiB, L1i 704 KiB (14 instances); L2 11.5 MiB (8 instances); L3 24 MiB |
| Memory | 31 GiB (32,550,536 kB) |
| Power | laptop on AC power; cpufreq governor `powersave`, platform profile `balanced`, turbo enabled |
| OS | Ubuntu 26.04.1 LTS, Linux 7.0.0-31-generic, x86_64 |
| Compiler / build | GCC 15.2.0, CMake 4.2.3; `Release`, `-O3` (no `-march`); OpenBLAS 0.3.34 static, single-threaded |
| Python | CPython 3.12.11 (uv 0.11.4); NumPy 2.5.3, SciPy 1.18.1, phonopy 4.5.0 |
| Threads | OpenMP default (20 threads) for TresSerols and phonopy |

## Settings

- TresSerols, both paths: the settings of
  `validation/phonopy_silicon_demo.py`: `max_depth=3` for the per-band cubes,
  pairs at depth 1, the acoustic 3×3 block within 2 cubes of Γ
  (`gamma_acoustic_radius=2`), exact block gradients from the velocity
  matrices.
  - DOS path: `phonon_dos` at 1000 frequencies,
    $0$–$1.05\,\omega_\text{max}$, the same number of points as phonopy's
    DOS.
  - Green's-function path: `phonon_greens` at 999 values of $W$: 800 over
    $0$–$1.05\,W_\text{max}$, plus 199 below $W = 450\ (\mathrm{rad/ps})^2$
    (the low-frequency window).
- phonopy: `run_mesh([32, 32, 32], is_gamma_center=True)` (with symmetry:
  897 irreducible q-points), then `run_total_dos` with the tetrahedron
  method at 1000 frequencies ($0$–$1.05\,f_\text{max}$).
- Every code computes each requested point independently; the cost of each
  grows linearly with the number of points.

## Timing

| Step | Time (s) |
|---|---:|
| **phonopy, 32³** | |
| mesh (frequencies at 897 irreducible q-points) | 0.04 |
| tetrahedron DOS, 1000 frequencies | 5.2 |
| total | **5.3** |
| **TresSerols, 12³: phonon calculation (phonopy, both paths)** | |
| frequencies and group velocities at 1728 nodes | 1.4 |
| eigenvectors and velocity matrices at 1728 nodes | 0.2 |

| Stage | DOS path, 1000 $\omega$ (s) | Green's-function path, 999 $W$ (s) |
|---|---:|---:|
| end to end (`phonon_dos` / `phonon_greens`) | **34.7** | **80.6** |
| &nbsp;&nbsp;detection and per-cube plan | 0.002 | 0.002 |
| &nbsp;&nbsp;band-by-band part (per-band cubes) | 0.8 | 12.9 |
| &nbsp;&nbsp;pairs: patches of the 2×2 blocks | 0.04 | 0.03 |
| &nbsp;&nbsp;pairs: integration (2832 cubes, 4 pairs) | 15.6 | 38.7 |
| &nbsp;&nbsp;Γ: polynomial model, radial integration (64 cubes) | 10.3 | 13.0 |
| &nbsp;&nbsp;Γ: 3×3 block patches, integration (152 cubes) | 9.4 | 16.4 |
| sum of the stages | 36.0 | 81.0 |
| total with the phonon calculation | **36.3** | **82.2** |

The stage times come from a separate run of each path. It does the same
work through the library's building blocks and reproduces the driver's
totals to 2e-15 (N and g on the DOS path, Re G and g on the
Green's-function path).

Where the time goes:
- The DOS path is 2.3 times faster than the Green's-function path: 35 ms
  per point against 81 ms. It skips Re G entirely. It also skips the work wherever an
  energy lies outside a region's rigorous range (a leaf's Bernstein bounds,
  Gershgorin bounds for the 3×3 block), where g = 0 and N is a step.
- That second saving is largest for the per-band cubes. A per-band leaf
  spans a narrow range of energies, so most energies cost nothing: the
  per-band part drops from 12.9 s to 0.8 s. The joint treatments gain less
  (pairs 2.5×, Γ 1.5×). A block's leaves span the range of all of its
  bands, and near Γ the ranges start at 0.
- On the DOS path the joint treatments take 98% of the time: pairs 43%, Γ
  55%. They find the roots of degree-6 (pair) and degree-9 (3×3 block)
  polynomials on lines through each leaf; the per-band path solves cubics
  in closed form.
- Many of the pair leaves are uncertified at depth 1: 17% of the volume for
  (0, 1), 38% for (2, 3).
- Against phonopy's tetrahedron DOS on a 32³ mesh, TresSerols' DOS on a
  12³ grid takes 6.5 times as long (35 s against 5.3 s) and uses 1/90 of
  the memory above the baseline (34 MiB against 3 GiB; see below).
- The phonon calculation itself is negligible for silicon (6 bands).

## Memory

Peak resident memory of each process; the baseline is the process after
importing NumPy and phonopy and loading the force constants (about
132 MiB).

| | Peak (MiB) | Above baseline (MiB) |
|---|---:|---:|
| phonopy 32³: mesh | 138 | 6 |
| phonopy 32³: tetrahedron DOS | 3147 | 3015 |
| TresSerols 12³: phonon data | 144 | 12 |
| TresSerols 12³: `phonon_dos` | 166 | 34 |
| TresSerols 12³: `phonon_greens` | 170 | 38 |

- The tetrahedron DOS's 3 GiB is consistent with two integration-weight arrays over every q-point of the
  full mesh, band and frequency (32768 × 6 × 1000 × 8 B = 1.5 GiB each).
  That is why `validation/phonopy_silicon_demo.py` computes it
  in 1-THz chunks; the memory grows with mesh size × frequencies.
- TresSerols' input is small: W and its gradients 0.3 MiB, the
  eigenvectors 0.9 MiB and the velocity matrices 2.8 MiB. Inside the
  driver, the largest items are the patches of the pairs' blocks:
  2 KiB per cube per planned pair, all cubes of the grid, about 14 MiB here.
  The per-band patches are built on the fly and never stored. The two paths
  use nearly the same memory.
- TresSerols' memory does not grow with the number of points beyond the
  output arrays (n_channels × n_points).

## Reproducing

```
uv run python validation/benchmark_silicon.py
```

This writes `benchmark_silicon.json` with the raw numbers. Times vary with
the power profile and the load on the machine.
