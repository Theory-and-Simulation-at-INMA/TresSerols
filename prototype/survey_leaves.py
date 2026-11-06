"""The survey's errors per certified leaf, against the leaf's depth and its
margin along the certified axis (sampled: min |dE/dx_a| over max on the
leaf), relative to the patch's scales (N: the cube's volume; g, Re G:
their largest magnitude over the patch's energies).

    python survey_leaves.py workdir
"""

import os
import sys

import numpy as np
from locate import read_patch
from oracle_io import read_output

from tres_serols import _core


def margin(c, lo, hi, axis, n=9):
    grids = [np.linspace(lo[d], hi[d], n) for d in range(3)]
    mats = []
    for d in range(3):
        t = grids[d]
        if d == axis:
            mats.append(
                np.stack(
                    [k * t ** max(k - 1, 0) if k else 0 * t for k in range(4)]
                )
            )
        else:
            mats.append(np.stack([t**k for k in range(4)]))
    dE = np.abs(np.einsum("ijk,ia,jb,kc->abc", c, *mats))
    return dE.min() / dE.max()


if __name__ == "__main__":
    work = sys.argv[1]
    out = read_output(os.path.join(work, "oracle_out.txt"))
    inp = os.path.join(work, "oracle_in.txt")
    rows = []
    for pid in np.unique(out["id"]).astype(int):
        sel = out["id"] == pid
        Ws = np.unique(out["W"][sel])
        g_scale = max(abs(out["g"][sel & (out["W"] == w)].sum()) for w in Ws)
        r_scale = max(abs(out["reg"][sel & (out["W"] == w)].sum()) for w in Ws)
        g_scale, r_scale = max(g_scale, 1e-300), max(r_scale, 1e-300)
        c = read_patch(inp, pid)
        leaves = _core.build_leaf_decomposition(c, 6)
        for li in np.unique(out["leaf"][sel]).astype(int):
            s = sel & (out["leaf"] == li)
            lo, hi, axis, _ = leaves[li]
            size = hi[0] - lo[0]
            depth = int(round(-np.log2(size)))
            vol = np.prod(np.array(hi) - np.array(lo))
            eN = np.abs(out["N_lib"][s] - out["N"][s]).max() * vol
            eg = np.abs(out["g_lib"][s] - out["g"][s]).max() * vol / g_scale
            er = (
                np.abs(out["reg_lib"][s] - out["reg"][s]).max() * vol / r_scale
            )
            rows.append((pid, li, depth, margin(c, lo, hi, axis), eN, eg, er))
    a = np.array(rows)
    np.save(os.path.join(work, "leaves.npy"), a)
    print(f"{len(a)} certified leaves")
    print(
        "by depth:   leaves   g max     g 99%     ReG max   ReG 99%   " "N max"
    )
    for d in range(7):
        b = a[a[:, 2] == d]
        if len(b):
            print(
                f"  depth {d}: {len(b):7d}  {b[:, 5].max():.1e}   "
                f"{np.quantile(b[:, 5], .99):.1e}   {b[:, 6].max():.1e}   "
                f"{np.quantile(b[:, 6], .99):.1e}   {b[:, 4].max():.1e}"
            )
    print(
        "by margin:  leaves   g max     g 99%     ReG max   ReG 99%   " "N max"
    )
    edges = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.01]
    for m0, m1 in zip(edges[:-1], edges[1:]):
        b = a[(a[:, 3] >= m0) & (a[:, 3] < m1)]
        if len(b):
            print(
                f"  [{m0:.2f}, {m1:.2f}): {len(b):6d}  {b[:, 5].max():.1e}"
                f"   {np.quantile(b[:, 5], .99):.1e}   {b[:, 6].max():.1e}"
                f"   {np.quantile(b[:, 6], .99):.1e}   {b[:, 4].max():.1e}"
            )
    print("worst leaves (Re G or g):")
    worst = np.argsort(-np.maximum(a[:, 5], a[:, 6]))[:15]
    for k in worst:
        pid, li, d, m, eN, eg, er = a[k]
        print(
            f"  patch {int(pid):4d} leaf {int(li):4d} depth {int(d)} "
            f"margin {m:.3f}: N {eN:.1e} g {eg:.1e} ReG {er:.1e}"
        )
