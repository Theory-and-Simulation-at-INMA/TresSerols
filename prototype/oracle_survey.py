"""The library against the oracle (cpp/tests/transverse_oracle.cpp) on
patches of real crystals and on random tricubics, certified leaves only.

    python oracle_survey.py workdir [patches per material] [tolerance]

Per patch and energy, the sums over the certified leaves are compared: N
relative to the cube's volume, g and Re G relative to their largest
magnitude over that patch's energies. Prints per material the median,
99th percentile and maximum of the errors, the worst cases, and how many
energies the oracle itself did not resolve; saves everything in workdir.
"""

import os
import sys
import time

import numpy as np
from oracle_io import ROOT, run

sys.path[:0] = [os.path.join(ROOT, "tests"), os.path.join(ROOT, "examples")]

from tres_serols import BandGrid, band_patches  # noqa: E402

DEPTH = 6
RNG = np.random.default_rng(20261106)


def patch_range(c, n=9):
    t = np.linspace(0, 1, n)
    p = np.stack([t**k for k in range(4)])  # (4, n)
    E = np.einsum("ijk,ia,jb,kc->abc", c, p, p, p)
    return E.min(), E.max()


def energies(c):
    lo, hi = patch_range(c)
    d = hi - lo
    return np.concatenate(
        [
            np.linspace(lo - 0.05 * d, hi + 0.05 * d, 12),
            [lo - 1e-2 * d, lo - 1e-3 * d, hi + 1e-3 * d, hi + 1e-2 * d],
        ]
    )


def grid_patches(W, gW, n):
    """n random (band, cube) patches of a band grid."""
    nb, Na, Nb, Nc = W.shape
    which = np.stack([RNG.integers(0, s, n) for s in (nb, Na, Nb, Nc)], 1)
    return list(band_patches(BandGrid(W, gW), which))


def materials(n):
    from fixtures import (
        cscl_crystal,
        make_six_band_model,
        sample_on_grid,
        tetragonal_crystal,
    )
    from phonopy_silicon_demo import (
        load_silicon_calculator,
        sample_bands_on_grid,
    )

    out = {}
    d = np.load(
        os.path.join(ROOT, "tests", "reference", "algoim_si_cubes.npz")
    )
    out["Si (algoim cubes)"] = list(d["coeffs"])
    out["Si"] = grid_patches(
        *sample_bands_on_grid(load_silicon_calculator(), 12), n
    )
    try:
        from phonopy_tinisn_demo import load_tinisn_calculator

        out["TiNiSn"] = grid_patches(
            *sample_bands_on_grid(load_tinisn_calculator(), 12), n
        )
    except FileNotFoundError:
        print("TiNiSn data missing, skipped")
    W, gW, _, _ = cscl_crystal().grid_data(6)
    out["CsCl"] = grid_patches(W, gW, n)
    W, gW, _, _ = tetragonal_crystal().grid_data((8, 8, 6))
    out["tetragonal"] = grid_patches(W, gW, n)
    W, gW = sample_on_grid(make_six_band_model(), 8, delta=0.037)
    out["six-band model"] = grid_patches(W, gW, max(n * 2 // 3, 1))
    out["random tricubics"] = [random_tricubic() for _ in range(n // 2)]
    out["quadratic forms"] = [quadratic_form() for _ in range(n)]
    return out


def random_tricubic():
    i, j, k = np.indices((4, 4, 4))
    return RNG.normal(size=(4, 4, 4)) / (1.0 + i + j + k) ** 2


def quadratic_form():
    """sum_ab Q_ab (x_a - p_a)(x_b - p_b) plus a small cubic part, with the
    critical point p in or just outside the cube and Q of random signature
    (minimum, saddles, maximum)."""
    p = RNG.uniform(-0.3, 1.3, 3)
    R, _ = np.linalg.qr(RNG.normal(size=(3, 3)))
    lam = RNG.uniform(0.3, 1.0, 3) * RNG.choice([-1, 1], 3)
    Q = R @ np.diag(lam) @ R.T
    c = np.zeros((4, 4, 4))
    # expand (x - p)^T Q (x - p) in monomials
    e = np.eye(3, dtype=int)
    for a in range(3):
        for b in range(3):
            c[tuple(e[a] + e[b])] += Q[a, b]
            c[tuple(e[a])] -= Q[a, b] * p[b]
            c[tuple(e[b])] -= Q[a, b] * p[a]
            c[0, 0, 0] += Q[a, b] * p[a] * p[b]
    i, j, k = np.indices((4, 4, 4))
    cubic = i + j + k == 3
    c[cubic] += 0.05 * RNG.normal(size=cubic.sum())
    return c


def compare(out, pid):
    """Per energy of a patch: the certified leaves' sums, both sides."""
    sel = out["id"] == pid
    Ws = np.unique(out["W"][sel])
    rows = []
    for W in Ws:
        s = sel & (out["W"] == W)
        rows.append(
            [W]
            + [
                out[k][s].sum()
                for k in ("N_lib", "g_lib", "reg_lib", "N", "g", "reg")
            ]
            + [out["err"][s].max(), out["lines"][s].sum()]
        )
    return np.array(rows)


if __name__ == "__main__":
    work = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6
    sets = materials(n)
    patches, labels = [], {}
    for name, cs in sets.items():
        for c in cs:
            pid = len(patches)
            patches.append(
                (
                    pid,
                    DEPTH,
                    np.asarray(c).reshape(4, 4, 4),
                    energies(np.asarray(c).reshape(4, 4, 4)),
                )
            )
            labels[pid] = name
    print(f"{len(patches)} patches", flush=True)
    t0 = time.perf_counter()
    out = run(patches, work, tol=tol)
    print(
        f"oracle: {time.perf_counter() - t0:.0f} s, "
        f"{len(out['id'])} leaf-energies, "
        f"{np.unique(out['id'] * 1000 + out['leaf']).size} leaves",
        flush=True,
    )
    results = []
    for pid, name in labels.items():
        if not np.any(out["id"] == pid):
            continue  # no certified leaf
        r = compare(out, pid)
        g_scale = max(np.abs(r[:, 5]).max(), 1e-300)
        r_scale = max(np.abs(r[:, 6]).max(), 1e-300)
        for row in r:
            results.append(
                (
                    name,
                    pid,
                    row[0],
                    abs(row[1] - row[4]),
                    abs(row[2] - row[5]) / g_scale,
                    abs(row[3] - row[6]) / r_scale,
                    row[7],
                    row[8],
                )
            )
    np.save(
        os.path.join(work, "survey.npy"), np.array([r[1:] for r in results])
    )
    with open(os.path.join(work, "survey_labels.txt"), "w") as f:
        for r in results:
            f.write(r[0] + "\n")
    names = list(sets)
    print(
        f"{'set':20s} {'energies':>8s} {'N med':>8s} {'N 99%':>8s} "
        f"{'N max':>8s} {'g med':>8s} {'g 99%':>8s} {'g max':>8s} "
        f"{'ReG med':>8s} {'ReG 99%':>8s} {'ReG max':>8s} "
        f"{'unres.':>6s}"
    )
    for name in names:
        rs = [r for r in results if r[0] == name]
        if not rs:
            continue
        a = np.array([r[3:6] for r in rs])
        unresolved = sum(r[6] > 1e-4 for r in rs)
        q = lambda v: (np.median(v), np.quantile(v, 0.99), v.max())  # noqa
        cols = [f"{x:8.1e}" for k in range(3) for x in q(a[:, k])]
        print(
            f"{name:20s} {len(rs):8d} " + " ".join(cols) + f" {unresolved:6d}"
        )
    print("worst Re G:")
    for r in sorted(results, key=lambda r: -r[5])[:12]:
        print(
            f"  {r[0]:20s} patch {r[1]:4d} W {r[2]:+.6g}: "
            f"N {r[3]:.1e} g {r[4]:.1e} ReG {r[5]:.1e} "
            f"(oracle err {r[6]:.1e}, lines {r[7]:.0f})"
        )
    print("worst g:")
    for r in sorted(results, key=lambda r: -r[4])[:8]:
        print(
            f"  {r[0]:20s} patch {r[1]:4d} W {r[2]:+.6g}: "
            f"N {r[3]:.1e} g {r[4]:.1e} ReG {r[5]:.1e} "
            f"(oracle err {r[6]:.1e})"
        )
