"""Runtimes and results of the phonon paths (with the acoustic treatment
at Gamma, radius 2), saved, or compared against a saved run: how much a
change in the library costs or saves, and how far it moves the results.
Paths: the Green's function (g and Re G at 400 W) and the DOS (N and g at
the 400 matching omega), the projected DOS at 100 omega (pdos), the 2x2x2
supercell Green's matrix at 50 W (matrix) and the velocity-weighted DOS
at 100 omega (velocity).

usage: benchmark.py save|compare FILE name:N[:path] ...
(name: silicon, bas, tinisn; path: green, dos, both (the default), pdos,
matrix or velocity;
compare prints each quantity's largest change relative to its largest
magnitude, and the runtime against the baseline's)"""

import os
import sys
import time

import numpy as np

from tres_serols import (
    phonon_dos,
    phonon_greens,
    phonon_greens_matrix,
    phonon_pdos,
    phonon_velocity_dos,
    phonopy_grid,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load_silicon():
    import phonopy

    data = os.path.join(ROOT, "data", "silicon")
    return phonopy.load(
        unitcell_filename=os.path.join(data, "POSCAR-unitcell"),
        supercell_matrix=[2, 2, 2],
        primitive_matrix="auto",
        force_sets_filename=os.path.join(data, "FORCE_SETS"),
        is_nac=False,
        log_level=0,
    )


def load_bas():
    """Pristine cubic BAs (data/bas: Fava et al. 2021, 5x5x5 supercell),
    force constants symmetrized by phonopy."""
    import phonopy
    from phonopy.interface.calculator import read_crystal_structure

    data = os.path.join(ROOT, "data", "bas")
    cell, _ = read_crystal_structure(os.path.join(data, "POSCAR"))
    # the POSCAR cell is the primitive one: keep its basis
    ph = phonopy.Phonopy(
        cell,
        supercell_matrix=np.diag([5, 5, 5]),
        primitive_matrix="P",
        log_level=0,
    )
    ph.force_constants = np.load(os.path.join(data, "FORCE_CONSTANTS.npz"))[
        "force_constants"
    ]
    ph.symmetrize_force_constants()
    return ph


def load_tinisn():
    """TiNiSn (PhononDB, data/tinisn, not distributed), as in
    validation/phonopy_tinisn_demo.py (no non-analytic correction)."""
    import phonopy

    return phonopy.load(
        os.path.join(ROOT, "data", "tinisn", "phonopy_params.yaml.xz"),
        is_nac=False,
        log_level=0,
    )


LOADERS = {"silicon": load_silicon, "bas": load_bas, "tinisn": load_tinisn}


def run(name, N, path, n_W=400):
    grid = phonopy_grid(LOADERS[name](), N)
    W = np.linspace(0.0, 1.05 * grid.values.max(), n_W + 1)[1:]
    t0 = time.perf_counter()
    if path in ("pdos", "velocity"):
        omega = np.sqrt(W[3::4])
        f = phonon_pdos if path == "pdos" else phonon_velocity_dos
        r = f(grid, omega, max_depth=3, gamma_acoustic_radius=2)
        out = (
            dict(pdos=r.pdos)
            if path == "pdos"
            else dict(tensor=r.tensor, dos=r.dos.total)
        )
    elif path == "matrix":
        r = phonon_greens_matrix(
            grid, W[7::8], (2, 2, 2), max_depth=3, gamma_acoustic_radius=2
        )
        out = dict(pv=r.pv, delta=r.delta)
    elif path == "green":
        r = phonon_greens(grid, W, max_depth=3, gamma_acoustic_radius=2)
        out = dict(dos=-r.im_g.total / np.pi, re_g=r.re_g.total)
    else:
        r = phonon_dos(grid, np.sqrt(W), max_depth=3, gamma_acoustic_radius=2)
        out = dict(N=r.N.total, dos=r.dos.total)
    return out, time.perf_counter() - t0


def main(mode, file, *cases):
    old = dict(np.load(file)) if mode == "compare" else {}
    new = {}
    for case in cases:
        name, N, *rest = case.split(":")
        paths = ("green", "dos") if not rest or rest[0] == "both" else rest
        for path in paths:
            key = f"{name}_{N}_{path}"
            out, dt = run(name, int(N), path)
            new.update({f"{key}_{q}": v for q, v in out.items()})
            new[f"{key}_time"] = np.array(dt)
            line = f"{key:>20}: {dt:7.1f} s"
            if mode == "compare":
                line += f" (baseline {float(old[f'{key}_time']):.1f} s)"
                for q, v in out.items():
                    ref = old[f"{key}_{q}"]
                    change = np.abs(v - ref).max() / np.abs(ref).max()
                    line += f"; {q} {change:.1e}"
            print(line, flush=True)
    if mode == "save":
        np.savez(file, **new)


if __name__ == "__main__":
    main(*sys.argv[1:])
