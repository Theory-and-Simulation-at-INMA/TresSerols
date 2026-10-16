"""Data for Part IV, the per-band engine (chapters 8-13). Where the
library's internals are not exposed, small Python transcriptions of its C++
algorithms are used (Bernstein enclosures, Cardano, Aberth-Ehrlich, axis
certification, partial fractions, the transverse rule); convergence and
validation numbers come from the library itself.

Writes to math/data/:
  eng_bernstein.dat     t; a cubic, and (separately) its Bernstein control
                        points on [0, 1] and on the two halves
  eng_bernstein_cp.dat  the control points (x, y, piece)
  eng_enclosure.dat     depth; overestimation of the range of a tricubic by
                        its Bernstein coefficients on sub-boxes of size 2^-d
  eng_cardano.dat       p; relative errors of the real root of
                        x^3 + p x - 1 by Cardano with either sign choice
  eng_aberth.dat        sweep; largest Newton correction of the Aberth-Ehrlich
                        iteration on a degree-6 polynomial, cold and warm start
  eng_quadtree.dat      the boxes of the 2D certification of a bicubic
                        (x0 y0 x1 y1 axis), and eng_quadtree_f.dat its values
  eng_leaves.dat        max_depth; leaves and uncertified volume for a tricubic
                        with an interior minimum
  eng_merge.dat         d; error of Re of the partial-fraction formula for a
                        line with two roots at distance d, separate and merged
  eng_farline.dat       ratio; Gauss-Legendre nodes the far-line rule picks
  eng_ripple.dat        W; g of a bicubic on one square by lines along x, with
                        the transverse rule fixed and with breakpoints, and
                        the exact value
  eng_sc.dat            n; errors of the library's N and g on the
                        simple-cubic band at W = 2 (Gamma-centred and shifted
                        grids)
  eng_hilbert.dat       W; Si Re G direct and by the Hilbert transform of the
                        library's own g (12^3)
"""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import DATA, read_table, write_table  # noqa: E402
from model_bands import g3_scalar  # noqa: E402
from scipy import integrate  # noqa: E402

from tres_serols import BandGrid, band_dos  # noqa: E402
from tres_serols.validation import hilbert_transform_re  # noqa: E402

M_B = np.array(
    [[1, 0, 0, 0], [1, 1 / 3, 0, 0], [1, 2 / 3, 1 / 3, 0], [1, 1, 1, 1]], float
)


def bernstein1(a):
    return M_B @ a


def casteljau(b, tau):
    """Bernstein coefficients of the same cubic on [0, tau] and [tau, 1]."""
    rows = [np.array(b, float)]
    for _ in range(3):
        r = rows[-1]
        rows.append((1 - tau) * r[:-1] + tau * r[1:])
    left = np.array([rows[k][0] for k in range(4)])
    right = np.array([rows[3 - k][k] for k in range(4)])
    return left, right


def bernstein_figure():
    a = np.array([0.2, 2.4, -6.0, 3.9])  # 0.2 + 2.4 t - 6 t^2 + 3.9 t^3
    t = np.linspace(0, 1, 201)
    p = a[0] + a[1] * t + a[2] * t**2 + a[3] * t**3
    write_table("eng_bernstein", {"t": t, "p": p}, "the cubic of figure 8.x")
    b = bernstein1(a)
    left, right = casteljau(b, 0.5)
    xs = np.concatenate(
        [np.arange(4) / 3, np.arange(4) / 6, 0.5 + np.arange(4) / 6]
    )
    ys = np.concatenate([b, left, right])
    piece = np.repeat([0, 1, 2], 4)
    write_table(
        "eng_bernstein_cp",
        {"x": xs, "y": ys, "piece": piece},
        "Bernstein control points: piece 0 on [0, 1], 1 on [0, 1/2], 2 on [1/2, 1]",
    )
    print("bernstein", b, "true range", p.min(), p.max(), file=sys.stderr)


def tricubic_bernstein(c):
    t = c.copy()
    for ax in range(3):
        t = np.moveaxis(
            np.tensordot(M_B, np.moveaxis(t, ax, 0), axes=1), 0, ax
        )
    return t


def restrict(c, lo, hi):
    """Power-basis tricubic re-expressed on the box [lo, hi] (local [0,1]^3)."""
    out = c.copy()
    for ax in range(3):
        o = np.moveaxis(out, ax, 0)
        new = np.zeros_like(o)
        s = hi[ax] - lo[ax]
        for m in range(4):
            for i in range(m, 4):
                from math import comb

                new[m] += o[i] * comb(i, m) * lo[ax] ** (i - m) * s**m
        out = np.moveaxis(new, 0, ax)
    return out


def enclosure():
    # the cubic of bernstein_figure on the intervals [j h, (j + 1) h],
    # h = 2^-depth: the largest excess of the Bernstein spread over the exact
    # range (endpoints and interior critical points)
    a = np.array([0.2, 2.4, -6.0, 3.9])
    crit = np.roots([3 * a[3], 2 * a[2], a[1]]).real

    def p(t):
        return a[0] + a[1] * t + a[2] * t**2 + a[3] * t**3

    rows = []
    for d in range(0, 11):
        h = 2.0**-d
        worst = 0.0
        for j in range(2**d):
            lo, hi = j * h, (j + 1) * h
            # the cubic in the local coordinate s, t = lo + h s
            loc = np.array(
                [
                    p(lo),
                    h * (a[1] + 2 * a[2] * lo + 3 * a[3] * lo**2),
                    h * h * (a[2] + 3 * a[3] * lo),
                    h**3 * a[3],
                ]
            )
            b = bernstein1(loc)
            pts = [lo, hi] + [t for t in crit if lo < t < hi]
            vals = [p(t) for t in pts]
            worst = max(worst, (b.max() - b.min()) - (max(vals) - min(vals)))
        rows.append((d, h, worst))
    write_table(
        "eng_enclosure",
        {
            "depth": [r[0] for r in rows],
            "h": [r[1] for r in rows],
            "over": [max(r[2], 1e-17) for r in rows],
        },
        "the cubic 0.2 + 2.4 t - 6 t^2 + 3.9 t^3 on intervals of length\n"
        "h = 2^-depth: largest excess of the Bernstein spread over the range",
    )


def cardano(a3, a2, a1, a0, good=True):
    b, c, d = a2 / a3, a1 / a3, a0 / a3
    p = c - b * b / 3
    q = 2 * b**3 / 27 - b * c / 3 + d
    disc = np.sqrt(complex(q * q / 4 + p**3 / 27))
    if good == (np.real(np.conj(q) * disc) > 0):
        disc = -disc
    u3 = -q / 2 + disc
    u = u3 ** (1 / 3) if abs(u3) > 1e-300 else 1e-100
    v = -p / (3 * u)
    w = complex(-0.5, np.sqrt(3) / 2)
    return [
        u + v - b / 3,
        w * u + np.conj(w) * v - b / 3,
        np.conj(w) * u + w * v - b / 3,
    ]


def cardano_demo():
    ps = np.logspace(-12, 0, 49)
    good, bad = [], []
    for p in ps:
        # x^3 + p x - 1: one real root near 1, the exact one by Newton
        x = 1.0
        for _ in range(60):
            x -= (x**3 + p * x - 1) / (3 * x * x + p)

        def err(rs):
            r = min(rs, key=lambda z: abs(z.imag) + abs(z.real - x))
            return max(abs(r - x) / x, 1e-17)

        good.append(err(cardano(1, 0, p, -1, True)))
        bad.append(err(cardano(1, 0, p, -1, False)))
    write_table(
        "eng_cardano",
        {"p": ps, "good": good, "bad": bad},
        "relative error of the real root of x^3 + p x - 1 by Cardano: the sign\n"
        "that adds magnitudes (good) and the other one (bad)",
    )


def aberth(b, z, max_sweeps=200):
    """Gauss-Seidel Aberth-Ehrlich on the monic polynomial b (ascending);
    returns the history of the largest step per sweep."""
    n = len(b) - 1
    z = np.array(z, complex)
    hist = []
    for _ in range(max_sweeps):
        big = 0.0
        for k in range(n):
            p = dp = 0j
            for c in b[::-1]:
                dp = dp * z[k] + p
                p = p * z[k] + c
            if p == 0:
                continue
            r = p / dp
            s = sum(1 / (z[k] - z[j]) for j in range(n) if j != k)
            step = r / (1 - r * s)
            z[k] -= step
            big = max(big, abs(step))
        hist.append(max(big, 1e-17))
        if big < 1e-15:
            break
    return z, hist


def aberth_demo():
    roots = np.array([0.3, 0.35, 1.2, -0.7, 0.5 + 0.8j, 0.5 - 0.8j])
    b = np.real(np.poly(roots))[::-1]
    b = b / b[-1]
    n = 6
    radius = 2 * max(abs(b[i]) ** (1 / (n - i)) for i in range(n))
    centre = -b[n - 1] / n
    cold = centre + radius * np.exp(1j * (2 * np.pi * np.arange(n) / n + 0.4))
    _, h_cold = aberth(b, cold)
    # warm: roots of a nearby polynomial (each root moved by 1e-3)
    warm = roots + 1e-3 * np.array([1, -1, 1, 1, 1j, -1j])
    _, h_warm = aberth(b, warm)
    m = max(len(h_cold), len(h_warm))
    pad = lambda h: h + [np.nan] * (m - len(h))  # noqa: E731
    write_table(
        "eng_aberth",
        {
            "sweep": np.arange(1, m + 1),
            "cold": pad(h_cold),
            "warm": pad(h_warm),
        },
        "largest Aberth step per sweep, degree 6, cold (circle) and warm starts",
    )
    print(
        f"aberth sweeps: cold {len(h_cold)}, warm {len(h_warm)}",
        file=sys.stderr,
    )


def bicubic_bern(c):
    return M_B @ c @ M_B.T


def restrict2(c, lo, hi):
    from math import comb

    out = c.copy()
    for ax in range(2):
        o = np.moveaxis(out, ax, 0)
        new = np.zeros_like(o)
        s = hi[ax] - lo[ax]
        for m in range(4):
            for i in range(m, 4):
                new[m] += o[i] * comb(i, m) * lo[ax] ** (i - m) * s**m
        out = np.moveaxis(new, 0, ax)
    return out


def certify2(c, lo, hi):
    b = bicubic_bern(restrict2(c, lo, hi))
    best, margin = -1, 0.0
    for ax in range(2):
        d = np.diff(b, axis=ax) * 3
        if d.min() > 0 or d.max() < 0:
            m = min(abs(d.min()), abs(d.max()))
            if m > margin:
                best, margin = ax, m
    return best


def quadtree():
    # f = (x - 0.43)^2 + 0.6 (y - 0.58)^2 + 0.4 (x - 0.43)(y - 0.58)^2, a
    # bicubic with a minimum inside the square
    c = np.zeros((4, 4))
    x0, y0 = 0.43, 0.58
    # expand in powers of x, y
    from numpy.polynomial import polynomial as P

    fx = P.polypow([-x0, 1], 2)
    fy = P.polypow([-y0, 1], 2)
    gx = np.array([-x0, 1])
    for i, a in enumerate(fx):
        c[i, 0] += a
    for j, a in enumerate(fy):
        c[0, j] += 0.6 * a
    for i, a in enumerate(gx):
        for j, bb in enumerate(fy):
            c[i, j] += 0.4 * a * bb
    boxes = []

    def rec(lo, hi, depth):
        ax = certify2(c, lo, hi)
        if ax >= 0 or depth == 5:
            boxes.append((lo[0], lo[1], hi[0], hi[1], ax))
            return
        mid = 0.5 * (np.array(lo) + np.array(hi))
        for ox in (0, 1):
            for oy in (0, 1):
                l = [
                    lo[0] if ox == 0 else mid[0],
                    lo[1] if oy == 0 else mid[1],
                ]
                h = [
                    mid[0] if ox == 0 else hi[0],
                    mid[1] if oy == 0 else hi[1],
                ]
                rec(l, h, depth + 1)

    rec([0.0, 0.0], [1.0, 1.0], 0)
    B = np.array(boxes)
    write_table(
        "eng_quadtree",
        {
            "x0": B[:, 0],
            "y0": B[:, 1],
            "x1": B[:, 2],
            "y1": B[:, 3],
            "axis": B[:, 4],
        },
        "certified boxes of a bicubic with an interior minimum (axis -1: none)",
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = np.linspace(0, 1, 301)
    X, Y = np.meshgrid(g, g, indexing="xy")
    F = sum(c[i, j] * X**i * Y**j for i in range(4) for j in range(4))
    cs = plt.contour(
        X, Y, F, levels=[0.004, 0.015, 0.04, 0.08, 0.14, 0.22, 0.32]
    )
    path = os.path.join(DATA, "eng_quadtree_f.dat")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# contours of the bicubic of eng_quadtree.dat\n")
        f.write("x y f\n")
        blocks = [
            "".join(f"{x:.6f} {y:.6f} {level:g}\n" for x, y in seg)
            for level, segs in zip(cs.levels, cs.allsegs)
            for seg in segs
        ]
        f.write("\n".join(blocks))
    print(
        f"quadtree: {len(B)} boxes, {int((B[:, 4] < 0).sum())} uncertified",
        file=sys.stderr,
    )


def leaves_vs_depth():
    # a tricubic with a minimum at (0.43, 0.58, 0.37) and mixed terms
    from numpy.polynomial import polynomial as P

    m = (0.43, 0.58, 0.37)
    c = np.zeros((4, 4, 4))
    sq = [P.polypow([-mi, 1], 2) for mi in m]
    for ax, s in enumerate(sq):
        for i, a in enumerate(s):
            idx = [0, 0, 0]
            idx[ax] = i
            c[tuple(idx)] += (1.0, 0.7, 1.3)[ax] * a
    lin = [np.array([-mi, 1]) for mi in m]
    for i, a in enumerate(lin[0]):
        for j, b2 in enumerate(lin[1]):
            c[i, j, 0] += 0.3 * a * b2
    rows = []
    for maxd in range(0, 8):
        leaves = 0
        fallback = 0.0

        def rec(lo, hi, depth):
            nonlocal leaves, fallback
            b = tricubic_bernstein(restrict(c, lo, hi))
            ok = False
            for ax in range(3):
                d = np.diff(b, axis=ax) * 3
                if d.min() > 0 or d.max() < 0:
                    ok = True
            if ok or depth == maxd:
                leaves += 1
                if not ok:
                    fallback += np.prod(np.array(hi) - np.array(lo))
                return
            mid = 0.5 * (np.array(lo) + np.array(hi))
            for o in range(8):
                bits = [(o >> 2) & 1, (o >> 1) & 1, o & 1]
                l = [lo[a] if bits[a] == 0 else mid[a] for a in range(3)]
                h = [mid[a] if bits[a] == 0 else hi[a] for a in range(3)]
                rec(l, h, depth + 1)

        rec([0.0] * 3, [1.0] * 3, 0)
        rows.append((maxd, leaves, fallback))
    write_table(
        "eng_leaves",
        {
            "depth": [r[0] for r in rows],
            "leaves": [r[1] for r in rows],
            "fallback": [r[2] for r in rows],
        },
        "tricubic with an interior minimum: leaves and uncertified volume per\n"
        "max_depth",
    )
    print("leaves", rows, file=sys.stderr)


def clog(z, lo, hi):
    return np.log((z - hi) / (z - lo))


def pv_separate(z, A3, lo, hi):
    out = 0j
    for r in range(3):
        den = np.prod([z[r] - z[s] for s in range(3) if s != r])
        out += clog(z[r], lo, hi) / den
    return np.real(-out / A3)


def pv_merged(z, A3, lo, hi):
    za, zb, zc = z
    z0 = 0.5 * (za + zb)
    D = z0 - zc
    d = 1 / (z0 - hi) - 1 / (z0 - lo)
    out = (
        d / D
        - clog(z0, lo, hi) / D**2
        + clog(zc, lo, hi) / ((zc - za) * (zc - zb))
    )
    return np.real(-out / A3)


def merge_demo():
    # A(x) - W = (x - z0 - d/2)(x - z0 + d/2)(x - zc): two real roots at
    # distance d around z0 = 1.6, outside [0, 1], and zc = 0.4 inside
    z0, zc = 1.6, 0.4
    ds = np.logspace(-12, -1, 45)
    sep, mer = [], []
    for d in ds:
        z = [complex(z0 + d / 2, 0), complex(z0 - d / 2, 0), complex(zc, 0)]

        # W - A(x) = -(x - z_1)(x - z_2)(x - z_3) = g(x) ... / (x - zc) with
        # g smooth on [0, 1] (the pair is outside): the principal value by
        # singularity subtraction, accurate to rounding
        def g(x):
            return -1 / ((x - z0) ** 2 - (d / 2) ** 2)

        reg = integrate.quad(
            lambda x: (g(x) - g(zc)) / (x - zc),
            0,
            1,
            points=[zc],
            epsabs=0,
            epsrel=1e-13,
            limit=200,
        )[0]
        exact = reg + g(zc) * np.log((1 - zc) / zc)
        sep.append(
            max(abs(pv_separate(z, 1.0, 0.0, 1.0) - exact) / abs(exact), 1e-17)
        )
        mer.append(
            max(abs(pv_merged(z, 1.0, 0.0, 1.0) - exact) / abs(exact), 1e-17)
        )
    write_table(
        "eng_merge",
        {"d": ds, "separate": sep, "merged": mer},
        "relative error of PV int_0^1 dx / (W - A(x)) by partial fractions\n"
        "for two real roots at distance d (centre 1.6) and a root\n"
        "at 0.4: separate poles, and the pair merged into a double root",
    )


def farline_demo():
    sizes = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    ratios = np.logspace(np.log10(1.05), 3, 60)
    picked = []
    for ratio in ratios:
        R = 1.0
        G = ratio * R
        c = 0.0
        lo, hi = c - R, c + R
        W = c + G
        tol = 1e-15 / max(abs(W - lo), abs(W - hi))
        n_needed = 1e300
        for frac in (0.25, 0.5, 0.8):
            r3 = frac * ratio
            if not r3 > 1.01:
                continue
            log_r = np.log(r3) / 3
            r2 = np.exp(2 * log_r)
            Mx = 1 / (G - R * r3)
            cc = (32 / 15) * Mx / (r2 - 1)
            n_needed = min(n_needed, np.log(max(cc / tol, 1)) / (2 * log_r))
        n = next((s for s in sizes if s >= n_needed), np.nan)
        picked.append(n)
    write_table(
        "eng_farline",
        {"ratio": ratios, "nodes": picked},
        "Gauss-Legendre nodes picked by the far-line rule against the distance\n"
        "of W from the centre of the line's range, in half-widths (nan: none)",
    )


def ripple_demo():
    # f(x, y) = 1 + 2x + 0.5x^2 + y^2 + 0.3 x y^2 on [0,1]^2, monotone in x
    def f(x, y):
        return 1 + 2 * x + 0.5 * x * x + y * y + 0.3 * x * y * y

    def fx(x, y):
        return 2 + x + 0.3 * y * y

    def inner(W, y):
        # 1/|f_x| at the crossing along x, or 0
        a2, a1, a0 = 0.5, 2 + 0.3 * y * y, 1 + y * y - W
        disc = a1 * a1 - 4 * a2 * a0
        if disc < 0:
            return 0.0
        x = (-a1 + np.sqrt(disc)) / (2 * a2)
        return 1 / fx(x, y) if 0 <= x <= 1 else 0.0

    gx, gw = np.polynomial.legendre.leggauss(6)
    gx, gw = 0.5 * (gx + 1), 0.5 * gw
    Ws = np.linspace(1.02, 4.78, 377)
    fixed, split, exact = [], [], []
    for W in Ws:
        fixed.append(sum(w * inner(W, y) for y, w in zip(gx, gw)))
        # breakpoints: f(0, y) = W and f(1, y) = W
        bps = [0.0, 1.0]
        for val in ((W - 1), (W - 3.5) / 1.3):
            if 0 < val < 1:
                bps.append(np.sqrt(val))
        bps = sorted(bps)
        s = 0.0
        for a, b in zip(bps[:-1], bps[1:]):
            t = gx
            x = a + (b - a) * t * t * (3 - 2 * t)
            wts = gw * (b - a) * 6 * t * (1 - t)
            s += sum(w * inner(W, y) for y, w in zip(x, wts))
        split.append(s)
        exact.append(
            integrate.quad(
                lambda y: inner(W, y), 0, 1, points=bps[1:-1], limit=200
            )[0]
        )
    write_table(
        "eng_ripple",
        {"W": Ws, "fixed": fixed, "split": split, "exact": exact},
        "g of f = 1 + 2x + x^2/2 + y^2 + 0.3 x y^2 on [0,1]^2 by lines along x:\n"
        "6-point Gauss in y on [0, 1] (fixed), split at the breakpoints with\n"
        "the smoothstep rule (split), and adaptive quadrature (exact)",
    )
    print(
        "ripple max errors: fixed",
        np.max(np.abs(np.array(fixed) - exact)),
        "split",
        np.max(np.abs(np.array(split) - exact)),
        file=sys.stderr,
    )


def sc_convergence():
    W0 = np.array([2.0])
    g_ex = g3_scalar(2.0)
    N_ex = integrate.quad(g3_scalar, 0, 2, limit=200)[0]
    ns = [4, 6, 8, 12, 16, 24, 32]
    cols = {"n": ns}
    for name, off in (("g0", 0.0), ("s", 0.25)):
        eN, eg = [], []
        for n in ns:
            u = (np.arange(n) + off) / n
            s = 4 * np.sin(np.pi * u) ** 2
            ds = 4 * np.pi * np.sin(2 * np.pi * u)
            W = s[:, None, None] + s[None, :, None] + s[None, None, :]
            z = np.zeros_like(W)
            grad = np.stack(
                [
                    ds[:, None, None] + z,
                    ds[None, :, None] + z,
                    ds[None, None, :] + z,
                ],
                -1,
            )
            r = band_dos(BandGrid(W[None], grad[None]), W0)
            eN.append(abs(r.N.total[0] - N_ex))
            eg.append(abs(r.dos.total[0] - g_ex))
        cols[f"N_{name}"] = eN
        cols[f"g_{name}"] = eg
    write_table(
        "eng_sc",
        cols,
        "simple-cubic band, the library's DOS path: |N - N_exact| and\n"
        "|g - g_exact| at W = 2; g0: Gamma-centred grids, s: shifted by 1/4",
    )


def hilbert_check():
    d = read_table("si_spectra_W")
    reg_h = hilbert_transform_re(d["W"], d["g_ts"])
    write_table(
        "eng_hilbert",
        {"W": d["W"], "direct": d["reg_ts"], "hilbert": reg_h},
        "Si 12^3: Re G from the library (direct) and the Hilbert transform of\n"
        "the library's own g",
    )
    inner = (d["W"] > 0.05 * d["W"].max()) & (d["W"] < 0.95 * d["W"].max())
    rel = np.abs(reg_h - d["reg_ts"])[inner].max() / np.abs(d["reg_ts"]).max()
    print(f"hilbert vs direct, max rel (interior): {rel:.2e}", file=sys.stderr)


def main():
    bernstein_figure()
    enclosure()
    cardano_demo()
    aberth_demo()
    quadtree()
    leaves_vs_depth()
    merge_demo()
    farline_demo()
    ripple_demo()
    sc_convergence()
    hilbert_check()


if __name__ == "__main__":
    main()
