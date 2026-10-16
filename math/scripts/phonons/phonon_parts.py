"""Data for Part V (chapters 14-16): the phonon-specific treatments on Si.

Writes to math/data/:
  ph_cone.dat      t; along a line crossing the TA degeneracy line Gamma-L
                   (12^3 grid), the exact lower TA band, its per-band
                   tricubic patch, and the pair block's (S - |v|)/2
  ph_plans.dat     one row per plan (perband, pairs, symmetry, full): relative
                   L2 errors of g and Re G against the 64^3 reference, and the
                   run time; ph_plans_low.dat: W; g / sqrt(W) per plan at low W
  ph_debye.dat     omega; g(omega) / omega^2 near omega = 0 from the DOS path,
                   with and without the Gamma treatment, on several grids
Takes several minutes.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import REPO, load_silicon, read_table, write_table  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "examples"))
from phonopy_silicon_demo import (  # noqa: E402
    grid_eigenvectors_and_velocity_matrices,
    sample_bands_on_grid,
)

from tres_serols import phonon_greens  # noqa: E402
from tres_serols import (  # noqa: E402
    BandGrid,
    PhononGrid,
    band_patches,
    phonon_dos,
)
from tres_serols.pairs import PairGridData, pair_patches  # noqa: E402
from tres_serols.symmetry import CrystalSymmetry  # noqa: E402

N = 12


def eval_patch(c, x):
    p = [x[..., a, None] ** np.arange(4) for a in range(3)]
    return np.einsum("...ijk,...i,...j,...k->...", c, p[0], p[1], p[2])


def locate(u, n):
    y = np.mod(u, 1.0) * n
    cube = np.minimum(np.floor(y).astype(int), n - 1)
    return cube, y - cube


def cone(ph, W, gW, U, V):
    # a line crossing Gamma-L (a threefold axis, where the TA splitting is
    # linear: a cone) halfway between two nodes
    q_mid = (2.5 / N) * np.array([1.0, 1.0, 1.0])
    d = np.array([1.0, -1.0, 0.0]) / N
    t = np.linspace(-1.0, 1.0, 401)
    q = q_mid[None] + t[:, None] * d[None]
    ph.run_qpoints(q)
    exact = (2 * np.pi * ph.qpoints.frequencies[:, 0]) ** 2
    cube, x = locate(q, N)
    P = band_patches(BandGrid(W, gW))
    per_band = eval_patch(P[0][cube[:, 0], cube[:, 1], cube[:, 2]], x)
    pgd = PairGridData.from_band_data(
        BandGrid(W, gW), U, (0, 1), velocity_matrices=V
    )
    S, Vc, _ = pair_patches(pgd)
    s = eval_patch(S[cube[:, 0], cube[:, 1], cube[:, 2]], x)
    v = np.stack(
        [
            eval_patch(Vc[cube[:, 0], cube[:, 1], cube[:, 2], c], x)
            for c in range(3)
        ],
        -1,
    )
    block = 0.5 * (s - np.linalg.norm(v, axis=1))
    write_table(
        "ph_cone",
        {"t": t, "exact": exact, "perband": per_band, "block": block},
        "Si 12^3: lower TA band across the Gamma-L degeneracy line, along\n"
        "q = (2.5/12)(1,1,1) + t (1,-1,0)/12: exact, per-band patch, pair block",
    )
    for name, y in (("per-band", per_band), ("block", block)):
        print(
            f"cone {name}: max err {np.abs(y - exact).max():.3f}",
            file=sys.stderr,
        )


def rel_l2(a, b, mask):
    return np.sqrt(np.sum((a - b)[mask] ** 2) / np.sum(b[mask] ** 2))


def plans(ph, W, gW, U, V):
    ref = read_table("si_spectra_W")
    low = read_table("si_spectra_low")
    Wq = np.concatenate([ref["W"], low["W"]])
    n_full = len(ref["W"])
    sym = CrystalSymmetry.from_cell(
        ph.primitive.cell, ph.primitive.scaled_positions, ph.primitive.numbers
    )
    variants = {
        "perband": (PhononGrid(W, gW), {}),
        "pairs": (PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V), {}),
        "symmetry": (
            PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V),
            {"symmetry": sym},
        ),
        "full": (
            PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V),
            {"gamma_acoustic_radius": 2},
        ),
    }
    mask = ref["W"] > 30.0
    rows = {"plan": [], "err_g": [], "err_reg": [], "seconds": []}
    lowcols = {"W": low["W"], "ref": low["g_ref"] / np.sqrt(low["W"])}
    for k, (name, (grid, kw)) in enumerate(variants.items()):
        t0 = time.perf_counter()
        r = phonon_greens(grid, Wq, max_depth=3, **kw)
        dt = time.perf_counter() - t0
        g = -r.im_g.total / np.pi
        reg = r.re_g.total
        eg = rel_l2(g[:n_full], ref["g_ref"], mask)
        er = rel_l2(reg[:n_full], ref["reg_ref"], mask)
        rows["plan"].append(k)
        rows["err_g"].append(eg)
        rows["err_reg"].append(er)
        rows["seconds"].append(dt)
        lowcols[name] = g[n_full:] / np.sqrt(low["W"])
        print(
            f"plan {name}: g {eg:.4f}, Re G {er:.4f}, {dt:.0f} s",
            file=sys.stderr,
        )
        if name in ("pairs", "symmetry"):
            print(r.plan.summary(), file=sys.stderr)
    write_table(
        "ph_plans",
        rows,
        "Si 12^3 Green's path, max_depth 3; plan 0 per-band, 1 pairs (numerical\n"
        "plan), 2 pairs from symmetry, 3 pairs + Gamma block (radius 2);\n"
        "relative L2 errors against the 64^3 tetrahedron reference for W > 30",
    )
    write_table("ph_plans_low", lowcols, "Si, g / sqrt(W) at low W per plan")


def debye(ph):
    omega = np.linspace(0.05, 12.0, 240)
    cols = {"omega": omega}
    for n in (12, 16, 24):
        W, gW = sample_bands_on_grid(ph, n)
        U, V = grid_eigenvectors_and_velocity_matrices(ph, n)
        grid = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
        for name, kw in (
            ("gamma", {"gamma_acoustic_radius": 0}),
            ("nogamma", {}),
        ):
            if name == "nogamma" and n == 16:
                continue
            t0 = time.perf_counter()
            r = phonon_dos(grid, omega, max_depth=3, **kw)
            cols[f"{name}{n}"] = r.dos.total / omega**2
            print(
                f"debye {name} {n}: {time.perf_counter() - t0:.0f} s, "
                f"g/w^2 at w=1: {np.interp(1.0, omega, cols[f'{name}{n}']):.5f}",
                file=sys.stderr,
            )
    write_table(
        "ph_debye",
        cols,
        "Si: g(omega) / omega^2 (DOS path, per rad/ps per cell / (rad/ps)^2)\n"
        "with the Gamma treatment (gamma<n>) and without it (nogamma<n>)",
    )


def main():
    ph = load_silicon()
    W, gW = sample_bands_on_grid(ph, N)
    U, V = grid_eigenvectors_and_velocity_matrices(ph, N)
    cone(ph, W, gW, U, V)
    plans(ph, W, gW, U, V)
    debye(ph)


if __name__ == "__main__":
    main()
