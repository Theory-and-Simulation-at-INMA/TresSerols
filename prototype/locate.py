"""Where in a patch the library's error lies: the patch cut into octants
(the polynomial re-expanded on each), the library and the oracle per
octant at one energy.

    python locate.py oracle_input patch_id W [levels]
"""

import sys
from math import comb

import numpy as np
from oracle_io import run

from tres_serols import _core


def restrict(c, lo, h):
    """c on the box lo + h [0, 1]^3, in the box's coordinates."""
    out = np.asarray(c, float).copy()
    for ax in range(3):
        M = np.zeros((4, 4))  # x = lo + h t: x^i = sum_k M[i, k] t^k
        for i in range(4):
            for k in range(i + 1):
                M[i, k] = comb(i, k) * lo[ax] ** (i - k) * h[ax] ** k
        out = np.moveaxis(np.tensordot(M.T, np.moveaxis(out, ax, 0), 1), 0, ax)
    return out


def read_patch(path, pid):
    lines = open(path).read().split("\n")
    c = np.array([float(v) for v in lines[1 + 3 * pid + 1].split()])
    return c.reshape(4, 4, 4)


if __name__ == "__main__":
    path, pid, W = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    c = read_patch(path, pid)
    t = np.linspace(0, 1, 9)
    P = np.stack([t**k for k in range(4)])
    E = np.einsum("ijk,ia,jb,kc->abc", c, P, P, P)
    print(
        f"patch {pid}: range [{E.min():.6g}, {E.max():.6g}], W {W} at "
        f"{(W - E.min()) / (E.max() - E.min()):.4f} of it"
    )
    for lv in (0, 1):
        n = 2**lv
        patches, boxes = [], []
        for a in range(n):
            for b in range(n):
                for d in range(n):
                    lo = np.array([a, b, d]) / n
                    sub = restrict(c, lo, np.full(3, 1.0 / n))
                    patches.append((len(patches), 6, sub, [W]))
                    boxes.append(lo)
        out = run(
            patches,
            "/tmp/claude-1000/-home-sousaw-git-TresSerols/"
            "809cfbc7-3255-4996-8406-7637b3d26b8c/scratchpad/fb/loc",
            tol=1e-7,
        )
        vol = (1.0 / n) ** 3
        print(f" level {lv}:")
        for k, lo in enumerate(boxes):
            s = out["id"] == k
            dn = (out["N_lib"][s] - out["N"][s]).sum() * vol
            dg = (out["g_lib"][s] - out["g"][s]).sum() * vol
            dr = (out["reg_lib"][s] - out["reg"][s]).sum() * vol
            print(
                f"   box {lo}: leaves {s.sum()} dN {dn:+.2e} "
                f"dg {dg:+.2e} dReG {dr:+.2e}  (g {out['g'][s].sum() * vol:.4g})"
            )
