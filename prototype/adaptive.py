"""Prototype: the certified leaf's transverse rule with error control.

The line integrals along the certified axis are exact (the cubic's roots:
N the length below W, g = 1 / |E'| at the crossing, Re G by partial
fractions). The transverse square is split where the integrand breaks
(inner: the face cubics' real crossings, t^4 for Re G's logarithm; outer:
the edge crossings and the turning points, t^2), and at the real parts of
complex crossings near a segment (no substitution). Each panel takes the
7-point Gauss-Kronrod rule with its embedded 3-point Gauss rule as the
error estimate, and the panels with the largest estimates are bisected
(in the substituted variable) until the total is within tolerance, on
both levels, for N, g and Re G together.
"""

import heapq

import numpy as np
from g_hilbert import Leaf, powers, real_roots

# Gauss-Kronrod 7 on [-1, 1], and the Gauss 3 inside it
XK = np.array(
    [
        -0.9604912687080203,
        -0.7745966692414834,
        -0.4342437493468026,
        0.0,
        0.4342437493468026,
        0.7745966692414834,
        0.9604912687080203,
    ]
)
WK = np.array(
    [
        0.1046562260264673,
        0.2684880898683334,
        0.4013974147759622,
        0.4509165386584741,
        0.4013974147759622,
        0.2684880898683334,
        0.1046562260264673,
    ]
)
WG = np.array([0.0, 5.0 / 9.0, 0.0, 8.0 / 9.0, 0.0, 5.0 / 9.0, 0.0])

REACH = 0.25  # complex crossings within this share of the length


def line_integrals(A, W, ya, yb):
    """N, g and Re G on the line with cubic coefficients A (ascending)."""
    p = np.array(A, float)
    p[0] -= W
    span = yb - ya
    val = lambda y: p[0] + y * (p[1] + y * (p[2] + y * p[3]))  # noqa: E731
    der = lambda y: p[1] + y * (2 * p[2] + 3 * y * p[3])  # noqa: E731
    fa, fb = val(ya), val(yb)
    # N and g from the one crossing (E is monotonic on the leaf)
    if fa < 0 and fb < 0:
        n, g, r = span, 0.0, None
    elif fa > 0 and fb > 0:
        n, g, r = 0.0, 0.0, None
    else:
        lo, hi = ya, yb
        r = 0.5 * (lo + hi)
        for _ in range(100):  # safeguarded Newton
            f = val(r)
            if (f < 0) == (fa < 0):
                lo = r
            else:
                hi = r
            d = der(r)
            nr = r - f / d if d != 0 else 0.5 * (lo + hi)
            if not lo < nr < hi:
                nr = 0.5 * (lo + hi)
            if abs(nr - r) < 1e-16 * (1 + abs(r)):
                r = nr
                break
            r = nr
        n = (r - ya) if fa < 0 else (yb - r)
        g = 1.0 / abs(der(r))
    # Re G = PV int dy / (W - E) = -sum_k [ln(y - z_k)] / p'(z_k)
    coef = np.trim_zeros(p[::-1], "f")
    scale = np.abs(p).max()
    while len(coef) > 1 and abs(coef[0]) < 1e-14 * scale:
        coef = coef[1:]
    if len(coef) == 1:
        reg = -span / coef[0]
    else:
        zs = np.roots(coef)
        dc = np.polyder(coef)
        if (
            len(zs) > 1
            and min(abs(u - v) for k, u in enumerate(zs) for v in zs[k + 1 :])
            < 1e-6 * span
        ):
            # nearly coincident roots: the partial fractions cancel
            return np.array([n, g, pv_quad(p, ya, yb, r)])
        reg = 0.0
        for z in zs:
            if r is not None and abs(z - r) < 1e-9 * span:
                z = complex(r)  # the crossing, as real
                # (floored at rounding: a crossing on the face to rounding)
                tiny = 1e-15 * span
                logs = np.log(max(abs(yb - r), tiny) / max(abs(ya - r), tiny))
            elif abs(z.imag) < 1e-14 * span:
                logs = np.log(abs((yb - z.real) / (ya - z.real)))
            else:
                logs = (np.log(yb - z) - np.log(ya - z)).real
                w = 1.0 / np.polyval(dc, z)
                reg -= (w * (np.log(yb - z) - np.log(ya - z))).real
                continue
            reg -= logs / np.polyval(dc, z).real
    return np.array([n, g, reg])


def pv_quad(p, ya, yb, r):
    """PV int dy / (W - E) by adaptive quadrature (p = E - W)."""
    from scipy import integrate

    val = lambda y: p[0] + y * (p[1] + y * (p[2] + y * p[3]))  # noqa: E731
    if r is None:
        return integrate.quad(
            lambda y: -1.0 / val(y),
            ya,
            yb,
            limit=200,
            epsabs=1e-15,
            epsrel=1e-12,
        )[0]
    # (E - W) = (y - r) q(y): PV int -1 / ((y - r) q) with weight cauchy
    q = lambda y: (
        val(y) / (y - r)
        if y != r
        else (p[1] + y * (2 * p[2] + 3 * y * p[3]))  # noqa: E731
    )
    return integrate.quad(
        lambda y: -1.0 / q(y),
        ya,
        yb,
        weight="cauchy",
        wvar=r,
        limit=200,
        epsabs=1e-15,
        epsrel=1e-12,
    )[0]


class Panel:
    """GK7 on t in [t0, t1] after x = end + sign * L * t^k (k = 1: plain)."""

    def __init__(self, end, L, sign, k, t0, t1, f):
        self.end, self.L, self.sign, self.k = end, L, sign, k
        self.t0, self.t1 = t0, t1
        t = t0 + (t1 - t0) * 0.5 * (XK + 1)
        x = end + sign * L * t**k
        jac = (t1 - t0) * 0.5 * L * k * t ** (k - 1)
        vals = np.array([f(xi) for xi in x])
        self.value = (WK * jac) @ vals
        # QUADPACK's estimate: |K - G| scaled by the integrand's spread
        diff = np.abs(self.value - (WG * jac) @ vals)
        width = np.sum(WK * jac)
        resasc = (WK * jac) @ np.abs(vals - self.value / width)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.err = np.where(
                resasc > 0,
                resasc * np.minimum(1.0, (200 * diff / resasc) ** 1.5),
                diff,
            )
        self.f = f

    def split(self):
        # as fine as it goes: the halves' nearest node to the breakpoint
        # must stay clear of it beyond rounding (t^k vanishes next to it)
        t_near = self.t0 + 0.5 * (self.t1 - self.t0) * 0.5 * (XK[0] + 1)
        if self.L * t_near**self.k < 1e-12 * (abs(self.end) + self.L):
            return None
        m = 0.5 * (self.t0 + self.t1)
        return (
            Panel(self.end, self.L, self.sign, self.k, self.t0, m, self.f),
            Panel(self.end, self.L, self.sign, self.k, m, self.t1, self.f),
        )


def segment_panels(a, b, ka, kb, f):
    """The panels of [a, b] with substitutions of power ka at a, kb at b."""
    if ka and kb:
        m = 0.5 * (a + b)
        return [
            Panel(a, m - a, 1, ka, 0.0, 1.0, f),
            Panel(b, b - m, -1, kb, 0.0, 1.0, f),
        ]
    if ka:
        return [Panel(a, b - a, 1, ka, 0.0, 1.0, f)]
    if kb:
        return [Panel(b, b - a, -1, kb, 0.0, 1.0, f)]
    return [Panel(a, b - a, 1, 1, 0.0, 1.0, f)]


def adapt(panels, scale, tol, max_panels=400):
    """Bisect the panels with the largest normalized errors until their
    sum is within tol."""
    norm = lambda p: float(np.max(p.err / scale))  # noqa: E731
    heap = [(-norm(p), i, p) for i, p in enumerate(panels)]
    heapq.heapify(heap)
    total = sum(-h[0] for h in heap)
    count = len(heap)
    done = []
    while heap and total > tol and len(heap) + len(done) < max_panels:
        e, _, p = heapq.heappop(heap)
        total += e
        halves = p.split()
        if halves is None:
            done.append(p)
            continue
        for q in halves:
            count += 1
            heapq.heappush(heap, (-norm(q), count, q))
            total += norm(q)
    return sum(h[2].value for h in heap) + sum(p.value for p in done), total


def breakpoints(cubics, lo, hi, W, k_real):
    """Ends (kind 0), real crossings (kind k_real) and the real parts of
    complex crossings near [lo, hi] (kind 0) of the cubics (ascending)."""
    reach = REACH * (hi - lo)
    bp = {lo: 0, hi: 0}
    for q in cubics:
        coef = np.trim_zeros(np.array(q[::-1], float) - [0, 0, 0, W], "f")
        if len(coef) < 2:
            continue
        for z in np.roots(coef):
            x = z.real
            if not lo < x < hi:
                continue
            if abs(z.imag) < 1e-9 * (hi - lo):
                bp[x] = max(bp.get(x, 0), k_real)
            elif abs(z.imag) < reach:
                bp.setdefault(x, 0)
    out = sorted(bp.items())
    merged = [out[0]]
    for x, k in out[1:]:
        if x - merged[-1][0] < 1e-12 * (hi - lo):
            merged[-1] = (merged[-1][0], max(merged[-1][1], k))
        else:
            merged.append((x, k))
    return merged


class AdaptiveLeaf(Leaf):
    def __init__(self, *args, tol=1e-9, **kw):
        super().__init__(*args, **kw)
        self.tol = tol
        span = self.hi - self.lo
        self.volume = float(np.prod(span))
        # the band's range on the leaf, sampled, for the scales
        g = [np.linspace(self.lo[d], self.hi[d], 5) for d in range(3)]
        X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        E = [
            np.einsum(
                "ijk,i,j,k->", self.c, powers(x[0]), powers(x[1]), powers(x[2])
            )
            for x in X
        ]
        self.erange = max(np.ptp(E), 1e-300)
        self.scale = np.array(
            [self.volume, self.volume / self.erange, self.volume / self.erange]
        )
        self.lines = 0

    def stationary_extrema(self, n=64):
        """Outer positions of the extrema of the faces' stationary values
        along the inner axis (independent of W): where a turning point
        can appear, or two crossings merge at a saddle."""
        if hasattr(self, "_extrema"):
            return self._extrema
        out = []
        os_ = np.linspace(self.o_lo, self.o_hi, n + 1)
        for f in (0, 1):
            vals = [self.stationary(f, o) for o in os_]
            for j in range(1, n):
                l, m, r = vals[j - 1], vals[j], vals[j + 1]
                if not len(l) == len(m) == len(r):
                    continue
                for k in range(len(m)):
                    if (m[k][1] - l[k][1]) * (r[k][1] - m[k][1]) <= 0:
                        a, b = os_[j - 1], os_[j + 1]
                        sgn = 1.0 if m[k][1] < l[k][1] else -1.0
                        for _ in range(80):  # golden section
                            c1 = b - 0.618 * (b - a)
                            c2 = a + 0.618 * (b - a)
                            s1, s2 = self.stationary(f, c1), self.stationary(
                                f, c2
                            )
                            if len(s1) != len(m) or len(s2) != len(m):
                                break
                            if sgn * s1[k][1] < sgn * s2[k][1]:
                                b = c2
                            else:
                                a = c1
                        out.append(0.5 * (a + b))
        self._extrema = out
        return out

    def line_at(self, o, i, W):
        self.lines += 1
        return line_integrals(self.line(o, i), W, self.y_lo, self.y_hi)

    def inner_integral(self, o, W):
        cubics = [self.face_at_outer(f, o) for f in (0, 1)]
        bp = breakpoints(cubics, self.i_lo, self.i_hi, W, 4)
        f = lambda i: self.line_at(o, i, W)  # noqa: E731
        panels = []
        for (a, ka), (b, kb) in zip(bp[:-1], bp[1:]):
            panels += segment_panels(a, b, ka, kb, f)
        L = self.o_hi - self.o_lo
        value, _ = adapt(panels, self.scale / L, 0.1 * self.tol)
        return value

    def integrate(self, W):
        """N, g and Re G of the leaf at W, and the number of lines."""
        self.lines = 0
        edge = [
            self.face_at_inner(f, iv)
            for f in (0, 1)
            for iv in (self.i_lo, self.i_hi)
        ]
        bp = dict(breakpoints(edge, self.o_lo, self.o_hi, W, 2))
        for t in self.stationary_extrema():
            if self.o_lo < t < self.o_hi:
                bp.setdefault(t, 0)
        for t in self.turning_points(W):
            bp[t] = 2
        bp = sorted(bp.items())
        f = lambda o: self.inner_integral(o, W)  # noqa: E731
        panels = []
        for (a, ka), (b, kb) in zip(bp[:-1], bp[1:]):
            if b - a > 1e-14:
                panels += segment_panels(a, b, ka, kb, f)
        value, err = adapt(panels, self.scale, self.tol)
        return value, self.lines
