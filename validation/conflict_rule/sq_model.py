"""Close bands as (S -+ sqrt Q) / 2: S = W_b + W_{b+1} and Q = (W_{b+1} -
W_b)^2 are smooth where the sorted bands are not (their branch point is
where Q vanishes, possibly at complex wavevectors). Tricubic patches of S
and Q from per-band data only (values and gradients: grad S = grad W_b +
grad W_{b+1}, grad Q = 2 (W_{b+1} - W_b)(grad W_{b+1} - grad W_b); mixed
partials by the per-band patch builder's finite differences), against the
per-band patches and the eigenvector pair model, all scored against the
exact bands at 4^3 points per cube.

Also rho, the distance (in cube units) from the cube's centre to the
nearest complex zero of Q's local quadratic, and how well "rho < r"
selects the cubes where the pair model helps, next to today's node rule.

usage: sq_model.py silicon|bas|tinisn ..."""

import sys

import numpy as np
from harness import POW, PTS, cases, evaluate, today_needs

from tres_serols import BandGrid, _core
from tres_serols._degeneracy import diagnose_degeneracies

# the tricubic and its derivatives at the cube's centre (cube units)
_c = 0.5
D0 = np.array([1.0, _c, _c**2, _c**3])
D1 = np.array([0.0, 1.0, 2 * _c, 3 * _c**2])
D2 = np.array([0.0, 0.0, 2.0, 6 * _c])


def centre_quadratic(c):
    """Value, gradient (3) and Hessian (3, 3) of patches c (m, 4, 4, 4) at
    the centre."""
    d = [D0, D1, D2]

    def deriv(i, j, k):
        return np.einsum("mabc,a,b,c->m", c, d[i], d[j], d[k])

    v = deriv(0, 0, 0)
    g = np.stack([deriv(1, 0, 0), deriv(0, 1, 0), deriv(0, 0, 1)], -1)
    H = np.empty((len(c), 3, 3))
    for a in range(3):
        for b in range(3):
            o = [0, 0, 0]
            o[a] += 1
            o[b] += 1
            H[:, a, b] = deriv(*o)
    return v, g, H


def branch_distance(v, g, H):
    """Nearest complex zero of v + g.x + x.H.x/2, along the principal axes
    of H and the gradient (an estimate), in cube units."""
    lam, axes = np.linalg.eigh(H)
    best = np.full(len(v), np.inf)
    dirs = [axes[:, :, k] for k in range(3)]
    gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-300)
    dirs.append(gn)
    for e in dirs:
        a = 0.5 * np.einsum("mi,mij,mj->m", e, H, e)
        b = np.einsum("mi,mi->m", g, e)
        with np.errstate(divide="ignore", invalid="ignore"):
            disc = (b * b - 4 * a * v).astype(complex)
            r1 = (-b + np.sqrt(disc)) / (2 * a)
            r2 = (-b - np.sqrt(disc)) / (2 * a)
            lin = np.abs(v / b)
        t = np.where(
            np.abs(a) > 1e-12 * (np.abs(b) + np.abs(v)),
            np.minimum(np.abs(r1), np.abs(r2)),
            lin,
        )
        best = np.minimum(best, np.nan_to_num(t, nan=np.inf))
    del lam
    return best


def patches_of(field, grad, idx):
    """The per-band patch builder applied to one scalar field."""
    which = np.array([[0, *i] for i in idx], dtype=np.int64)
    return _core.band_patches(field[None], grad[None], which)


def main(name):
    W, gW, U, V, exact, radius = cases(name)
    n = W.shape[0]
    shape = W.shape[1:]
    nc = int(np.prod(shape))
    idx = np.stack(np.unravel_index(np.arange(nc), shape), -1)
    u = np.stack(np.meshgrid(PTS, PTS, PTS, indexing="ij"), -1).reshape(-1, 3)
    q = ((idx[:, None, :] + u[None]) / np.array(shape)).reshape(-1, 3)
    Wex = np.moveaxis(exact(q).reshape(nc, 4, 4, 4, n), -1, 0)
    P = _core.band_patches(
        W,
        gW,
        np.array([[b, *i] for b in range(n) for i in idx], dtype=np.int64),
    ).reshape(n, nc, 4, 4, 4)
    e_band = np.abs(evaluate(P) - Wex).max(axis=(-3, -2, -1))
    d = np.minimum(idx, np.array(shape) - 1 - idx)
    acoustic = d.max(axis=1) < radius + 1
    report = diagnose_degeneracies(BandGrid(W, gW))
    need = today_needs(report, shape)
    print(
        f"\n=== {name}: per pair, summed errors (relative to the "
        f"per-band ones) where each model applies"
    )
    for b in range(n - 1):
        # the eigenvector pair model and its isolation guard
        S_c, v_c, overlap, _ = _core.pair_patches(W, gW, U, V, b, None, True)
        Sv = evaluate(S_c.reshape(nc, 4, 4, 4))
        vv = np.sqrt((evaluate(v_c.reshape(nc, 3, 4, 4, 4)) ** 2).sum(1))
        e_pair = np.abs(0.5 * (Sv - vv) - Wex[b]).max(
            axis=(-3, -2, -1)
        ) + np.abs(0.5 * (Sv + vv) - Wex[b + 1]).max(axis=(-3, -2, -1))
        ok = overlap.reshape(-1) >= 0.5
        if b <= 2:
            ok &= ~acoustic
        # S and Q from per-band data
        S = W[b] + W[b + 1]
        D = W[b + 1] - W[b]
        Q = D * D
        gS = gW[b] + gW[b + 1]
        gQ = 2.0 * D[..., None] * (gW[b + 1] - gW[b])
        PS = patches_of(S, gS, idx)
        PQ = patches_of(Q, gQ, idx)
        Sq, Qq = evaluate(PS), evaluate(PQ)
        root = np.sqrt(np.maximum(Qq, 0.0))
        e_sq = np.abs(0.5 * (Sq - root) - Wex[b]).max(
            axis=(-3, -2, -1)
        ) + np.abs(0.5 * (Sq + root) - Wex[b + 1]).max(axis=(-3, -2, -1))
        negative = (Qq.min(axis=(-3, -2, -1)) < 0).sum()
        e_pb = e_band[b] + e_band[b + 1]
        if (e_pb[ok] - np.minimum(e_pb, e_pair)[ok]).sum() <= 1e-3 * e_pb[
            ok
        ].sum():
            continue
        tot_ok = e_pb[ok].sum()
        print(
            f"  pair ({b},{b+1}): isolated cubes {int(ok.sum())}; "
            f"Q < 0 somewhere in {negative} cubes"
        )
        print(
            f"    isolated: per band 1, eigenvector pair "
            f"{e_pair[ok].sum() / tot_ok:.3f}, S/Q "
            f"{e_sq[ok].sum() / tot_ok:.3f}; best of per band and S/Q "
            f"{np.minimum(e_pb, e_sq)[ok].sum() / tot_ok:.3f}"
        )
        nok = ~ok & ~(acoustic if b <= 2 else np.zeros(nc, bool))
        if nok.any():
            print(
                f"    not isolated ({int(nok.sum())}): per band 1, S/Q "
                f"{e_sq[nok].sum() / e_pb[nok].sum():.3f}"
            )
        # selection by rho against today's node rule, on the eigenvector
        # pair model's gain in isolated cubes
        v, g, H = centre_quadratic(PQ)
        rho = branch_distance(v, g, H)
        gain = np.where(ok, e_pb - e_pair, 0.0)
        best = np.maximum(gain, 0).sum()
        line = (
            f"    selection (share of the pair model's gain): node "
            f"rule {100 * (gain * need[b]).sum() / best:5.1f} % in "
            f"{int(need[b].sum())}"
        )
        for r in (0.5, 1.0, 2.0):
            sel = rho < r
            line += (
                f"; rho < {r}: {100 * (gain * sel).sum() / best:5.1f} %"
                f" in {int(sel.sum())}"
            )
        print(line)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
